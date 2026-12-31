"""Model-agnostic translation adapters for Agy Document Translator.

Provides:
- `ModelAdapter`: abstract base class for structured chunk translation.
- `AgyCliAdapter`: invokes `agy -p --output-format json --json-schema <path> --disable-slash-commands`.
- `OpenAICompatibleAdapter`: generic OpenAI-compatible HTTP adapter via `httpx`.
- `BatchHandoffAdapter`: exports chunk prompts to JSON and imports validated
  responses back into SQLite for offline or in-agent workflow orchestration.
"""

from __future__ import annotations

import abc
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class ModelAdapterError(RuntimeError):
    """Raised when a model adapter fails to produce a valid response."""


class ModelAdapter(abc.ABC):
    """Abstract base class for model-agnostic chunk translation."""

    name: str = "base"

    @abc.abstractmethod
    def translate_chunk(
        self,
        prompt: str,
        schema_path: Path,
        *,
        chunk_id: str = "",
    ) -> dict[str, Any]:
        """Translate a single structured chunk prompt and return parsed JSON."""


def _try_parse_json(text: str) -> Optional[Any]:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Try fenced ```json ... ``` blocks
    for match in _JSON_FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # Try extracting the outermost JSON object
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace : last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    return None


def _looks_like_chunk_response(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("translations"), list)


def unwrap_chunk_response(raw_obj: Any, _depth: int = 0) -> dict[str, Any]:
    """Unwrap CLI or HTTP JSON envelopes to locate the translation_chunk_response dict."""
    if _depth > 6:
        raise ModelAdapterError("Exceeded maximum envelope unwrapping depth")

    if isinstance(raw_obj, str):
        parsed = _try_parse_json(raw_obj)
        if parsed is None:
            raise ModelAdapterError(
                f"Model returned non-JSON text: {raw_obj[:300]!r}"
            )
        return unwrap_chunk_response(parsed, _depth + 1)

    if _looks_like_chunk_response(raw_obj):
        return raw_obj

    if isinstance(raw_obj, dict):
        # Priority order of known envelope keys (Agy CLI JSON, OpenAI, generic wrappers)
        envelope_keys = (
            "structured_output",
            "structuredOutput",
            "result",
            "response",
            "output",
            "data",
            "content",
            "text",
            "message",
        )
        for key in envelope_keys:
            if key in raw_obj and raw_obj[key] is not None:
                val = raw_obj[key]
                if _looks_like_chunk_response(val):
                    return val
                if isinstance(val, (dict, str, list)):
                    try:
                        return unwrap_chunk_response(val, _depth + 1)
                    except ModelAdapterError:
                        continue

        # OpenAI chat completion shape: {"choices": [{"message": {"content": "..."}}]}
        choices = raw_obj.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                return unwrap_chunk_response(first, _depth + 1)

    if isinstance(raw_obj, list):
        # Scan list items (e.g., NDJSON event arrays or content blocks) from end to start
        for item in reversed(raw_obj):
            if _looks_like_chunk_response(item):
                return item
            if isinstance(item, (dict, str)):
                try:
                    return unwrap_chunk_response(item, _depth + 1)
                except ModelAdapterError:
                    continue

    preview = str(raw_obj)[:300]
    raise ModelAdapterError(
        f"Could not locate translation_chunk_response payload (missing 'translations' list): {preview}"
    )


def validate_chunk_response(
    payload: Mapping[str, Any],
    expected_block_ids: Optional[Sequence[str]] = None,
) -> tuple[bool, list[str]]:
    """Validate response structure against schemas/translation_chunk_response.json contract."""
    errors: list[str] = []

    if not isinstance(payload, Mapping):
        return False, ["Response payload is not a JSON object"]

    translations = payload.get("translations")
    if not isinstance(translations, list):
        errors.append("Missing or invalid 'translations' array")
        translations = []

    seen_ids: list[str] = []
    for idx, item in enumerate(translations):
        if not isinstance(item, Mapping):
            errors.append(f"translations[{idx}] is not an object")
            continue
        bid = item.get("block_id")
        tr = item.get("translated_text")
        if not isinstance(bid, str) or not bid.strip():
            errors.append(f"translations[{idx}] missing non-empty string 'block_id'")
        else:
            seen_ids.append(bid)
        if not isinstance(tr, str) or not tr.strip():
            errors.append(
                f"translations[{idx}] (block_id={bid!r}) missing non-empty string 'translated_text'"
            )

    if expected_block_ids is not None:
        expected_set = set(expected_block_ids)
        seen_set = set(seen_ids)
        missing = [bid for bid in expected_block_ids if bid not in seen_set]
        extra = [bid for bid in seen_ids if bid not in expected_set]
        if missing:
            errors.append(f"Missing translations for block_ids: {missing}")
        if extra:
            errors.append(f"Unexpected extra block_ids in response: {extra}")
        if len(seen_ids) != len(seen_set):
            errors.append("Duplicate block_id entries found in translations array")

    unresolved = payload.get("unresolved_terms", [])
    if unresolved is not None and not isinstance(unresolved, list):
        errors.append("'unresolved_terms' must be a list")

    warnings = payload.get("warnings", [])
    if warnings is not None and not isinstance(warnings, list):
        errors.append("'warnings' must be a list")

    t_notes = payload.get("translation_notes", [])
    if t_notes is not None:
        if not isinstance(t_notes, list):
            errors.append("'translation_notes' must be a list")
        else:
            for idx, note in enumerate(t_notes):
                if not isinstance(note, Mapping):
                    errors.append(f"translation_notes[{idx}] must be an object")

    return len(errors) == 0, errors


class _BaseSubprocessCliAdapter(ModelAdapter):
    """Shared retry, timeout, and JSON-envelope parsing for subprocess CLI adapters."""

    name = "cli-base"

    def __init__(
        self,
        *,
        executable: str,
        model: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        cwd: Optional[Path] = None,
    ) -> None:
        self.executable = executable
        self.model = model
        self.timeout_seconds = max(10, int(timeout_seconds))
        self.max_retries = max(1, int(max_retries))
        self.retry_base_delay = max(0.5, float(retry_base_delay))
        self.cwd = Path(cwd) if cwd else None

    @abc.abstractmethod
    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        """Build `(argv, stdin_text)` for a single chunk call."""

    def _parse_cli_stdout(self, stdout: str) -> dict[str, Any]:
        stripped = stdout.strip()
        if not stripped:
            raise ModelAdapterError(f"{self.name} CLI returned empty stdout")

        parsed = _try_parse_json(stripped)
        if parsed is not None:
            if isinstance(parsed, dict):
                status = parsed.get("status")
                if status is not None and str(status).upper() != "SUCCESS":
                    err_detail = (
                        parsed.get("error")
                        or parsed.get("response")
                        or parsed.get("result")
                        or str(parsed)
                    )
                    raise ModelAdapterError(
                        f"{self.name} CLI reported status={status!r}: {err_detail}"
                    )
                if parsed.get("is_error") is True:
                    err_msg = parsed.get("result") or parsed.get("error") or str(parsed)
                    raise ModelAdapterError(
                        f"{self.name} CLI reported is_error=true: {err_msg}"
                    )
                structured = parsed.get("structured_output")
                if _looks_like_chunk_response(structured):
                    return structured
            return unwrap_chunk_response(parsed)

        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        parsed_lines: list[Any] = []
        for line in lines:
            obj = _try_parse_json(line)
            if obj is not None:
                parsed_lines.append(obj)
        if parsed_lines:
            return unwrap_chunk_response(parsed_lines)

        raise ModelAdapterError(
            f"Unable to parse JSON from {self.name} stdout: {stripped[:400]!r}"
        )

    def translate_chunk(
        self,
        prompt: str,
        schema_path: Path,
        *,
        chunk_id: str = "",
    ) -> dict[str, Any]:
        resolved_schema = Path(schema_path).resolve()
        if not resolved_schema.exists():
            raise FileNotFoundError(f"Translation response schema not found: {resolved_schema}")

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            cmd, stdin_data = self._build_command(resolved_schema, prompt)
            logger.debug(
                "%s attempt %d/%d for chunk %s (cmd=%s)",
                type(self).__name__,
                attempt,
                self.max_retries,
                chunk_id or "<unnamed>",
                " ".join(cmd[:8]),
            )
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=self.timeout_seconds + 15,
                    cwd=str(self.cwd) if self.cwd else None,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                last_err = ModelAdapterError(
                    f"{self.name} CLI timed out after {self.timeout_seconds}s on chunk {chunk_id}"
                )
                logger.warning("%s (attempt %d/%d): %s", last_err, attempt, self.max_retries, exc)
            except OSError as exc:
                raise ModelAdapterError(
                    f"Failed to execute {self.name} CLI ({cmd[0] if cmd else self.executable}): {exc}"
                ) from exc
            else:
                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or "").strip()[-400:]
                    stdout_tail = (proc.stdout or "").strip()[-400:]
                    last_err = ModelAdapterError(
                        f"{self.name} CLI exited with code {proc.returncode} on chunk {chunk_id}. "
                        f"stderr={stderr_tail!r} stdout={stdout_tail!r}"
                    )
                    logger.warning("%s (attempt %d/%d)", last_err, attempt, self.max_retries)
                else:
                    try:
                        return self._parse_cli_stdout(proc.stdout)
                    except ModelAdapterError as exc:
                        last_err = exc
                        logger.warning(
                            "Failed to parse %s output for chunk %s (attempt %d/%d): %s",
                            self.name,
                            chunk_id,
                            attempt,
                            self.max_retries,
                            exc,
                        )

            if attempt < self.max_retries:
                delay = self.retry_base_delay * (2 ** (attempt - 1))
                time.sleep(delay)

        raise ModelAdapterError(
            f"{type(self).__name__} exhausted {self.max_retries} attempts for chunk {chunk_id}: {last_err}"
        )


class AgyCliAdapter(_BaseSubprocessCliAdapter):
    """Adapter calling the local `agy` CLI in print mode with JSON schema enforcement.

    Per Gate 1B verification:
    - All flags MUST precede `-p <prompt>` because `-p` consumes the next argument as the prompt.
    - Do NOT pass `--effort` unless explicitly requested (some models reject it).
    - Optional `mode` (default `"plan"`) restricts write/edit execution; pair with an isolated
      private empty `cwd` when translating untrusted document text.
    - Output is a JSON envelope containing `status` ("SUCCESS"), `structured_output`
      (already-parsed dict matching `--json-schema`), and `response` (JSON text fallback).
    """

    name = "agy"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        mode: Optional[str] = "plan",
        agy_bin: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        pass_prompt_via_stdin: bool = False,
        cwd: Optional[Path] = None,
    ) -> None:
        resolved_bin = agy_bin or shutil.which("agy") or "agy"
        super().__init__(
            executable=resolved_bin,
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            cwd=cwd,
        )
        self.effort = effort
        self.mode = mode
        self.agy_bin = resolved_bin
        self.pass_prompt_via_stdin = pass_prompt_via_stdin

    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        # CRITICAL (Gate 1B): all flags MUST precede `-p <prompt>`
        cmd = [
            self.agy_bin,
        ]
        if self.mode:
            cmd.extend(["--mode", self.mode])
        cmd.extend([
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--print-timeout",
            f"{self.timeout_seconds}s",
        ])
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])

        if self.pass_prompt_via_stdin:
            cmd.extend(["-p", ""])
            return cmd, prompt
        cmd.extend(["-p", prompt])
        return cmd, None


class ClaudeCliAdapter(_BaseSubprocessCliAdapter):
    """Adapter calling Claude Code CLI (`claude -p --output-format json`) with stdin prompt."""

    name = "claude"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        claude_bin: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        cwd: Optional[Path] = None,
    ) -> None:
        resolved_bin = claude_bin or shutil.which("claude") or "claude"
        super().__init__(
            executable=resolved_bin,
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            cwd=cwd,
        )

    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        cmd = [self.executable, "-p", "--output-format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        return cmd, prompt


class CodexCliAdapter(_BaseSubprocessCliAdapter):
    """Adapter calling OpenAI Codex CLI (`codex exec -`) with stdin prompt."""

    name = "codex"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        codex_bin: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        cwd: Optional[Path] = None,
    ) -> None:
        resolved_bin = codex_bin or shutil.which("codex") or "codex"
        super().__init__(
            executable=resolved_bin,
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            cwd=cwd,
        )

    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        cmd = [self.executable, "exec"]
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.append("-")
        return cmd, prompt


class GeminiCliAdapter(_BaseSubprocessCliAdapter):
    """Adapter calling Gemini CLI (`gemini -p "" --output-format json`) with stdin prompt."""

    name = "gemini"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        gemini_bin: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        cwd: Optional[Path] = None,
    ) -> None:
        resolved_bin = gemini_bin or shutil.which("gemini") or "gemini"
        super().__init__(
            executable=resolved_bin,
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            cwd=cwd,
        )

    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        cmd = [self.executable, "-p", "", "--output-format", "json"]
        if self.model:
            cmd.extend(["-m", self.model])
        return cmd, prompt


class GenericCliAdapter(_BaseSubprocessCliAdapter):
    """Generic subprocess CLI adapter reading a command template from `command` or `MMXLATE_CLI_CMD`.

    Supports `{schema}` and `{model}` placeholders in template tokens, pipes the chunk prompt
    via stdin, and unwraps JSON output from stdout.
    """

    name = "cli"

    def __init__(
        self,
        *,
        command: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        cwd: Optional[Path] = None,
    ) -> None:
        raw_cmd = (command or os.environ.get("MMXLATE_CLI_CMD") or "").strip()
        if not raw_cmd:
            raise ValueError(
                "GenericCliAdapter requires `--cli-cmd` or environment variable MMXLATE_CLI_CMD"
            )
        tokens = shlex.split(raw_cmd, posix=(os.name != "nt"))
        if os.name == "nt":
            cleaned_tokens: list[str] = []
            for tok in tokens:
                if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                    tok = tok[1:-1]
                cleaned_tokens.append(tok)
            tokens = cleaned_tokens
        if not tokens:
            raise ValueError("MMXLATE_CLI_CMD parsed to an empty command")
        super().__init__(
            executable=shutil.which(tokens[0]) or tokens[0],
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            cwd=cwd,
        )
        self._cmd_tokens = [self.executable, *tokens[1:]]

    def _build_command(self, schema_path: Path, prompt: str) -> tuple[list[str], Optional[str]]:
        rendered_cmd: list[str] = []
        for tok in self._cmd_tokens:
            if "{model}" in tok and not self.model:
                tok = tok.replace("{model}", "")
                if not tok.strip():
                    continue
            tok = tok.replace("{schema}", str(schema_path)).replace("{model}", self.model or "")
            rendered_cmd.append(tok)
        return rendered_cmd, prompt


class OpenAICompatibleAdapter(ModelAdapter):
    """Generic OpenAI-compatible HTTP adapter using `httpx` and environment config."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: int = 180,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        temperature: float = 0.2,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("XLATE_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("XLATE_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.model = (
            model
            or os.environ.get("XLATE_OPENAI_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        )
        self.timeout_seconds = max(10, int(timeout_seconds))
        self.max_retries = max(1, int(max_retries))
        self.retry_base_delay = max(0.5, float(retry_base_delay))
        self.temperature = temperature

    def translate_chunk(
        self,
        prompt: str,
        schema_path: Path,
        *,
        chunk_id: str = "",
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ModelAdapterError(
                "OpenAICompatibleAdapter requires XLATE_OPENAI_API_KEY or OPENAI_API_KEY in environment."
            )
        if not self.model:
            raise ModelAdapterError(
                "OpenAICompatibleAdapter requires --model or XLATE_OPENAI_MODEL / OPENAI_MODEL in environment."
            )

        try:
            import httpx
        except ImportError as exc:
            raise ModelAdapterError("httpx is required for OpenAICompatibleAdapter") from exc

        schema_obj = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        def build_body(use_strict_schema: bool) -> dict[str, Any]:
            if use_strict_schema:
                response_format: dict[str, Any] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "translation_chunk_response",
                        "strict": True,
                        "schema": schema_obj,
                    },
                }
            else:
                response_format = {"type": "json_object"}
            return {
                "model": self.model,
                "temperature": self.temperature,
                "response_format": response_format,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise English-to-Burmese document translator. "
                            "Respond ONLY with valid JSON matching the requested schema."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            }

        use_strict = True
        last_err: Optional[Exception] = None
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    resp = client.post(endpoint, headers=headers, json=build_body(use_strict))
                except httpx.HTTPError as exc:
                    last_err = ModelAdapterError(f"HTTP error calling {endpoint}: {exc}")
                else:
                    if resp.status_code == 400 and use_strict:
                        # Fallback to generic json_object for OpenAI-compatible servers without strict json_schema
                        logger.info(
                            "Endpoint rejected strict json_schema (HTTP 400); retrying with json_object"
                        )
                        use_strict = False
                        continue
                    if resp.status_code >= 400:
                        last_err = ModelAdapterError(
                            f"HTTP {resp.status_code} from {endpoint}: {resp.text[:400]}"
                        )
                    else:
                        try:
                            data = resp.json()
                            return unwrap_chunk_response(data)
                        except (ValueError, ModelAdapterError) as exc:
                            last_err = ModelAdapterError(f"Invalid response payload: {exc}")

                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    time.sleep(delay)

        raise ModelAdapterError(
            f"OpenAICompatibleAdapter exhausted {self.max_retries} attempts for chunk {chunk_id}: {last_err}"
        )


class BatchHandoffAdapter(ModelAdapter):
    """Exports chunk prompts to JSON and imports validated chunk responses back.

    Enables direct in-agent or `run_workflow` batch orchestration without nested
    CLI calls while preserving the exact same span protection, glossary,
    validation, and SQLite persistence pipeline.
    """

    name = "batch-handoff"

    def __init__(self, responses_path: Optional[Path] = None) -> None:
        self.responses_path = Path(responses_path) if responses_path else None
        self._responses_by_chunk: dict[str, dict[str, Any]] = {}
        self._flat_translations: dict[str, dict[str, Any]] = {}
        if self.responses_path is not None:
            self.load_responses(self.responses_path)

    @staticmethod
    def export_manifest(
        export_path: Path,
        *,
        doc_id: str,
        style_sha256: str,
        glossary_version: str,
        schema_path: Path,
        chunk_items: Sequence[dict[str, Any]],
    ) -> Path:
        """Write a batch handoff prompt manifest atomically to JSON."""
        out_path = Path(export_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "agy-xlate-batch-export-v1",
            "doc_id": doc_id,
            "style_sha256": style_sha256,
            "glossary_version": glossary_version,
            "schema_path": str(schema_path),
            "chunk_count": len(chunk_items),
            "chunks": list(chunk_items),
        }
        tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, out_path)
        return out_path

    def load_responses(self, responses_path: Path) -> None:
        """Load batch responses from JSON into chunk-indexed lookup tables."""
        resolved = Path(responses_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Batch responses file not found: {resolved}")
        data = json.loads(resolved.read_text(encoding="utf-8"))

        self._responses_by_chunk.clear()
        self._flat_translations.clear()

        if _looks_like_chunk_response(data):
            self._responses_by_chunk["__default__"] = data
            for item in data.get("translations", []):
                if isinstance(item, dict) and item.get("block_id"):
                    self._flat_translations[str(item["block_id"])] = item
            return

        if isinstance(data, dict):
            chunks_field = data.get("chunks") or data.get("responses")
            if isinstance(chunks_field, dict):
                for cid, resp in chunks_field.items():
                    unwrapped = unwrap_chunk_response(resp)
                    self._responses_by_chunk[str(cid)] = unwrapped
                    for item in unwrapped.get("translations", []):
                        if isinstance(item, dict) and item.get("block_id"):
                            self._flat_translations[str(item["block_id"])] = item
                return
            if isinstance(chunks_field, list):
                for entry in chunks_field:
                    if not isinstance(entry, dict):
                        continue
                    cid = str(entry.get("chunk_id") or "")
                    resp = entry.get("response") if "response" in entry else entry
                    unwrapped = unwrap_chunk_response(resp)
                    if cid:
                        self._responses_by_chunk[cid] = unwrapped
                    for item in unwrapped.get("translations", []):
                        if isinstance(item, dict) and item.get("block_id"):
                            self._flat_translations[str(item["block_id"])] = item
                return

        if isinstance(data, list):
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                cid = str(entry.get("chunk_id") or "")
                resp = entry.get("response") if "response" in entry else entry
                unwrapped = unwrap_chunk_response(resp)
                if cid:
                    self._responses_by_chunk[cid] = unwrapped
                for item in unwrapped.get("translations", []):
                    if isinstance(item, dict) and item.get("block_id"):
                        self._flat_translations[str(item["block_id"])] = item
            return

        raise ModelAdapterError(f"Unrecognized batch responses JSON structure in {resolved}")

    def has_chunk(self, chunk_id: str, block_ids: Optional[Sequence[str]] = None) -> bool:
        if chunk_id in self._responses_by_chunk or "__default__" in self._responses_by_chunk:
            return True
        if block_ids and all(bid in self._flat_translations for bid in block_ids):
            return True
        return False

    def get_chunk_response(
        self,
        chunk_id: str,
        block_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        if chunk_id in self._responses_by_chunk:
            return self._responses_by_chunk[chunk_id]
        if "__default__" in self._responses_by_chunk and not block_ids:
            return self._responses_by_chunk["__default__"]
        if block_ids and all(bid in self._flat_translations for bid in block_ids):
            return {
                "translations": [self._flat_translations[bid] for bid in block_ids],
                "unresolved_terms": [],
                "warnings": [],
            }
        raise ModelAdapterError(
            f"No batch response found for chunk_id={chunk_id!r} in {self.responses_path}"
        )

    def translate_chunk(
        self,
        prompt: str,
        schema_path: Path,
        *,
        chunk_id: str = "",
    ) -> dict[str, Any]:
        return self.get_chunk_response(chunk_id)

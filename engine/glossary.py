"""Project glossary loader, chunk term matcher, and unresolved term tracker.

Enforces STYLE.md Section 3 & Section 11:
- Maintain a project-wide glossary of approved terminology.
- Reuse previously approved translations consistently across chapters.
- Record unresolved terminology decisions for later review.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY_PATH = REPO_ROOT / "config" / "glossary.json"
DEFAULT_FICTION_GLOSSARY_PATH = REPO_ROOT / "config" / "glossary_fiction.json"
_MAX_EXCLUDE_PATTERN_LEN = 256
_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*?][^)]*\)[+*?{]")


def check_glossary_domain_alignment(
    glossary_path: Optional[Path | str],
    doc_type: Optional[str],
) -> Optional[dict[str, Any]]:
    """Warn/suggest `config/glossary_fiction.json` when doc_type is `fiction_narrative`."""
    dt = (doc_type or "").strip().lower()
    if dt != "fiction_narrative":
        return None
    selected_p = Path(glossary_path).expanduser().resolve() if glossary_path else None
    fiction_p = DEFAULT_FICTION_GLOSSARY_PATH.resolve()
    if selected_p is not None and (
        selected_p == fiction_p or selected_p.name.lower() == "glossary_fiction.json"
    ):
        return None
    return {
        "code": "fiction_glossary_recommended",
        "severity": "warning",
        "doc_type": "fiction_narrative",
        "selected_glossary": str(selected_p) if selected_p else None,
        "recommended_glossary": str(DEFAULT_FICTION_GLOSSARY_PATH),
        "message": (
            "Detected document type 'fiction_narrative', but 'config/glossary_fiction.json' is not selected "
            f"(current: {selected_p or 'none'}). Technical glossary entries may distort literary prose; "
            "consider passing `--glossary config/glossary_fiction.json`."
        ),
    }


@dataclass(frozen=True)
class GlossaryEntry:
    """A single approved terminology mapping."""

    source_term: str
    target_term: str
    notes: str = ""
    domain: str = ""
    keep_english: bool = False
    case_sensitive: bool = False
    aliases: tuple[str, ...] = field(default_factory=tuple)
    context_scope: str = "any"  # "any" | "heading_only"
    exclude_patterns: tuple[str, ...] = field(default_factory=tuple)

    def all_patterns(self) -> list[str]:
        seen: set[str] = set()
        patterns: list[str] = []
        for candidate in (self.source_term, *self.aliases):
            cleaned = candidate.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                patterns.append(cleaned)
        return patterns

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "source_term": self.source_term,
            "target_term": self.target_term,
            "notes": self.notes,
            "domain": self.domain,
            "keep_english": self.keep_english,
            "case_sensitive": self.case_sensitive,
            "aliases": list(self.aliases),
        }
        if self.context_scope and self.context_scope != "any":
            d["context_scope"] = self.context_scope
        if self.exclude_patterns:
            d["exclude_patterns"] = list(self.exclude_patterns)
        return d


def _parse_entry(raw: Any) -> Optional[GlossaryEntry]:
    if not isinstance(raw, dict):
        return None
    source = (
        raw.get("source_term")
        or raw.get("source")
        or raw.get("term")
        or raw.get("en")
        or ""
    )
    target = (
        raw.get("target_term")
        or raw.get("target")
        or raw.get("translation")
        or raw.get("preferred")
        or raw.get("burmese")
        or raw.get("my")
        or ""
    )
    source = str(source).strip()
    target = str(target).strip()
    if not source:
        return None
    keep_english = bool(raw.get("keep_english", False))
    if not target:
        if keep_english:
            target = source
        else:
            return None

    raw_aliases = raw.get("aliases") or []
    if isinstance(raw_aliases, str):
        raw_aliases = [raw_aliases]
    aliases = tuple(str(a).strip() for a in raw_aliases if str(a).strip())

    raw_excludes = raw.get("exclude_patterns") or []
    if isinstance(raw_excludes, str):
        raw_excludes = [raw_excludes]
    exclude_patterns = tuple(str(p).strip() for p in raw_excludes if str(p).strip())

    context_scope = str(raw.get("context_scope") or "any").strip().lower()
    if context_scope not in {"any", "heading_only"}:
        logger.warning(
            "Unknown glossary context_scope %r for term %r; defaulting to 'any'",
            context_scope,
            source,
        )
        context_scope = "any"

    return GlossaryEntry(
        source_term=source,
        target_term=target,
        notes=str(raw.get("notes") or raw.get("context") or "").strip(),
        domain=str(raw.get("domain") or raw.get("category") or "").strip(),
        keep_english=keep_english,
        case_sensitive=bool(raw.get("case_sensitive", False)),
        aliases=aliases,
        context_scope=context_scope,
        exclude_patterns=exclude_patterns,
    )


def _load_glossary_file(path: Path) -> tuple[str, list[GlossaryEntry]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = "1.0"
    raw_entries: list[Any] = []

    if isinstance(data, dict):
        version = str(data.get("version") or "1.0")
        if isinstance(data.get("entries"), list):
            raw_entries = data["entries"]
        elif isinstance(data.get("terms"), list):
            raw_entries = data["terms"]
        elif isinstance(data.get("glossary"), dict):
            raw_entries = [
                {"source_term": k, "target_term": v}
                for k, v in data["glossary"].items()
            ]
        else:
            # Support flat dict mapping {"API": "API"} when no wrapper list exists
            meta_keys = {"version", "description", "updated_at", "language", "source_language", "target_language", "notes"}
            candidate_items = [
                {"source_term": k, "target_term": v}
                for k, v in data.items()
                if k not in meta_keys and isinstance(v, str)
            ]
            raw_entries = candidate_items
    elif isinstance(data, list):
        raw_entries = data

    entries: list[GlossaryEntry] = []
    for item in raw_entries:
        parsed = _parse_entry(item)
        if parsed is not None:
            entries.append(parsed)
    return version, entries


def _build_term_regex(term: str, case_sensitive: bool) -> re.Pattern[str]:
    escaped = re.escape(term)
    starts_word = bool(term) and (term[0].isalnum() or term[0] == "_")
    ends_word = bool(term) and (term[-1].isalnum() or term[-1] == "_")
    prefix = r"(?<![A-Za-z0-9_])" if starts_word else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_word else ""
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(f"{prefix}{escaped}{suffix}", flags)


def _compile_safe_exclude_pattern(
    pattern: str,
    *,
    source_term: str,
    source_path: str = "",
) -> re.Pattern[str]:
    """Validate and compile a glossary exclude_pattern safely against crashes and ReDoS."""
    loc = f" in {source_path}" if source_path else ""
    if len(pattern) > _MAX_EXCLUDE_PATTERN_LEN:
        raise ValueError(
            f"Glossary exclude_pattern exceeds {_MAX_EXCLUDE_PATTERN_LEN} chars for term {source_term!r}{loc}"
        )
    if _NESTED_QUANTIFIER_RE.search(pattern):
        raise ValueError(
            f"Potentially catastrophic nested quantifier in exclude_pattern {pattern!r} for term {source_term!r}{loc}"
        )
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(
            f"Invalid glossary exclude_pattern {pattern!r} for term {source_term!r}{loc}: {exc}"
        ) from exc


class GlossaryManager:
    """Loads, merges, and filters approved terminology entries for chunks."""

    def __init__(
        self,
        entries: Sequence[GlossaryEntry],
        *,
        version: str = "1.0",
        sources: Optional[Sequence[Path]] = None,
        warnings: Optional[Sequence[dict[str, Any]]] = None,
    ) -> None:
        self.version = version
        self.sources: list[Path] = list(sources or [])
        self.entries: list[GlossaryEntry] = list(entries)
        self.warnings: list[dict[str, Any]] = list(warnings or [])
        src_desc = ", ".join(str(s) for s in self.sources)
        self._compiled: list[tuple[GlossaryEntry, list[re.Pattern[str]], list[re.Pattern[str]]]] = [
            (
                entry,
                [_build_term_regex(pat, entry.case_sensitive) for pat in entry.all_patterns()],
                [
                    _compile_safe_exclude_pattern(ep, source_term=entry.source_term, source_path=src_desc)
                    for ep in entry.exclude_patterns
                ],
            )
            for entry in self.entries
        ]
        canonical = json.dumps(
            self.get_entries_as_dicts(),
            ensure_ascii=False,
            sort_keys=True,
        )
        self.glossary_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.glossary_hash = self.glossary_sha256

    def get_entries_as_dicts(self) -> list[dict[str, Any]]:
        """Return canonical, deterministically sorted glossary entries as plain dicts."""
        return [
            e.to_dict()
            for e in sorted(self.entries, key=lambda x: (x.source_term.lower(), x.source_term))
        ]

    @classmethod
    def load(
        cls,
        base_path: Optional[Path] = None,
        override_path: Optional[Path] = None,
        *,
        doc_type: Optional[str] = None,
    ) -> "GlossaryManager":
        """Load base glossary and optionally merge a project override glossary."""
        merged: dict[str, GlossaryEntry] = {}
        versions: list[str] = []
        loaded_sources: list[Path] = []
        warnings: list[dict[str, Any]] = []

        for kind, path in (("base", base_path), ("override", override_path)):
            if path is None:
                continue
            resolved = Path(path).expanduser()
            if not resolved.exists() or not resolved.is_file():
                if kind == "override":
                    raise FileNotFoundError(f"Override glossary not found: {resolved}")
                raise FileNotFoundError(f"Glossary not found: {resolved}")
            ver, entries = _load_glossary_file(resolved)
            versions.append(ver)
            loaded_sources.append(resolved)
            for entry in entries:
                key = entry.source_term if entry.case_sensitive else entry.source_term.lower()
                merged[key] = entry

        if doc_type:
            warn = check_glossary_domain_alignment(base_path, doc_type)
            if warn is not None:
                warnings.append(warn)
                logger.warning("%s", warn["message"])

        combined_version = "+".join(versions) if versions else "0.0"
        ordered_entries = sorted(merged.values(), key=lambda e: (-len(e.source_term), e.source_term.lower()))
        return cls(
            ordered_entries,
            version=combined_version,
            sources=loaded_sources,
            warnings=warnings,
        )

    def match_text(self, text: str, *, block_type: Optional[str] = None) -> list[GlossaryEntry]:
        """Return all glossary entries whose source term or alias appears in `text`.

        Respects per-entry `context_scope` (`"heading_only"` vs `"any"`) and
        `exclude_patterns` (masking excluded idioms like "an integral part"
        before checking whether the term still occurs).
        """
        if not text or not self._compiled:
            return []
        btype = (block_type or "").strip().lower() if block_type is not None else None
        matched: list[GlossaryEntry] = []
        for entry, patterns, exclude_res in self._compiled:
            if entry.context_scope == "heading_only" and btype is not None and btype != "heading":
                continue
            effective_text = text
            if exclude_res:
                for ex_re in exclude_res:
                    effective_text = ex_re.sub(" ", effective_text)
            if any(pat.search(effective_text) for pat in patterns):
                matched.append(entry)
        return matched

    def match_blocks(self, blocks: Iterable[Any]) -> list[GlossaryEntry]:
        """Return all glossary entries relevant to an iterable of ContentBlocks."""
        seen: set[str] = set()
        matched: list[GlossaryEntry] = []
        for b in blocks:
            txt = getattr(b, "source_text", "") or ""
            btype = getattr(b, "block_type", None)
            for entry in self.match_text(txt, block_type=btype):
                key = entry.source_term if entry.case_sensitive else entry.source_term.lower()
                if key not in seen:
                    seen.add(key)
                    matched.append(entry)
        return matched

    @staticmethod
    def format_for_prompt(entries: Sequence[GlossaryEntry], *, compact: bool = False) -> str:
        """Format matched glossary entries cleanly for inclusion in translation prompts."""
        if not entries:
            if compact:
                return "(No matched glossary entries.)"
            return "(No pre-registered glossary terms matched this chunk. Follow STYLE.md Section 3 & 11 and log any ambiguous domain terms in `unresolved_terms`.)"
        lines: list[str] = []
        for entry in entries:
            line = f"- `{entry.source_term}` -> `{entry.target_term}`"
            if compact:
                if entry.keep_english:
                    line += " [keep English]"
                lines.append(line)
                continue
            details: list[str] = []
            if entry.keep_english:
                details.append("keep in English")
            if entry.domain:
                details.append(f"domain: {entry.domain}")
            if entry.notes:
                details.append(entry.notes)
            if details:
                line += f" ({'; '.join(details)})"
            lines.append(line)
        return "\n".join(lines)


class UnresolvedTermsTracker:
    """Persists unresolved terminology decisions per document in JSON format."""

    def __init__(self, report_path: Path, doc_id: str) -> None:
        self.report_path = Path(report_path)
        self.doc_id = doc_id
        self._terms: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.report_path.exists():
            return
        try:
            payload = json.loads(self.report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for item in payload.get("unresolved_terms", []):
            term = str(item.get("source_term") or "").strip()
            if term:
                self._terms[term.lower()] = item

    def record(
        self,
        terms: Sequence[Mapping[str, Any]],
        *,
        chunk_id: str,
        chapter_id: Optional[str] = None,
        block_ids: Optional[Sequence[str]] = None,
    ) -> int:
        """Record unresolved terms reported for a chunk and flush atomically."""
        added = 0
        for raw in terms:
            if not isinstance(raw, Mapping):
                continue
            source_term = str(raw.get("source_term") or "").strip()
            if not source_term:
                continue
            suggested = str(raw.get("suggested_translation") or "").strip()
            reason = str(raw.get("reason") or "").strip()
            key = source_term.lower()

            entry = self._terms.get(key)
            if entry is None:
                entry = {
                    "source_term": source_term,
                    "suggested_translations": [],
                    "reasons": [],
                    "occurrences": [],
                }
                self._terms[key] = entry
                added += 1

            if suggested and suggested not in entry["suggested_translations"]:
                entry["suggested_translations"].append(suggested)
            if reason and reason not in entry["reasons"]:
                entry["reasons"].append(reason)

            occ = {
                "chunk_id": chunk_id,
                "chapter_id": chapter_id,
                "block_ids": list(block_ids or []),
            }
            if occ not in entry["occurrences"]:
                entry["occurrences"].append(occ)

        if terms:
            self.save()
        return added

    def save(self) -> Path:
        """Write unresolved terms report atomically to disk."""
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_id": self.doc_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(self._terms),
            "unresolved_terms": sorted(
                self._terms.values(), key=lambda x: x["source_term"].lower()
            ),
        }
        tmp_path = self.report_path.with_name(f".{self.report_path.name}.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.report_path)
        return self.report_path

    @property
    def count(self) -> int:
        return len(self._terms)

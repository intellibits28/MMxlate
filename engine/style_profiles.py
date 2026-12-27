"""Adapted Burmese style profile loader and prompt formatter (OD-S1..OD-S4).

Loads concise Burmese linguistic craft and genre tone overlays from
`config/style_profiles/` with:
- Strict token budgets (`<= 400` core, `<= 200` tone overlay under a conservative
  Myanmar-aware estimator)
- Mandatory attribution verification (Saturngod Sagar skill definitions; zero code copied)
- Precedence guarantees (`STYLE.md`, placeholder protection, fail-closed math,
  post-translation glossary QA, Western STEM digits, immutable `.db` state)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STYLE_PROFILES_DIR = REPO_ROOT / "config" / "style_profiles"

CORE_MAX_TOKENS = 400
TONE_MAX_TOKENS = 200

_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_ATTRIBUTION_RE = re.compile(r"<!--[\s\S]*?Attribution:\s*Adapted from Saturngod[\s\S]*?-->", re.IGNORECASE)


def has_attribution_header(text: str) -> bool:
    """Return True when the profile markdown begins with the required Saturngod attribution comment."""
    return bool(_ATTRIBUTION_RE.search((text or "")[:600]))


def strip_attribution_comments(text: str) -> str:
    """Strip HTML attribution/meta comments before prompt injection and token counting."""
    stripped = _HTML_COMMENT_RE.sub("", text or "")
    return stripped.strip()


def estimate_tokens(text: str) -> int:
    """Conservative Myanmar-aware token estimator.

    Myanmar Unicode syllables/graphemes typically tokenize denser per character than
    ASCII English subwords (~1.3-2.0 chars per token). Counting `myanmar_chars * 0.75`
    plus `ascii_non_space / 4.0` plus `other_non_space / 2.0`, bounded below by
    whitespace word count, ensures prompts stay safely within compact API budgets.
    """
    clean = strip_attribution_comments(text)
    if not clean:
        return 0

    ascii_non_space = 0
    myanmar_chars = 0
    other_non_space = 0
    for ch in clean:
        if ch.isspace():
            continue
        code = ord(ch)
        if 0x1000 <= code <= 0x109F or 0xAA60 <= code <= 0xAA7F or 0xA9E0 <= code <= 0xA9FF:
            myanmar_chars += 1
        elif code < 0x80:
            ascii_non_space += 1
        else:
            other_non_space += 1

    weighted = math.ceil((ascii_non_space / 4.0) + (myanmar_chars * 0.75) + (other_non_space / 2.0))
    words = len(clean.split())
    return max(weighted, words)


@dataclass(frozen=True)
class LoadedStyleProfile:
    """A single validated style profile markdown document."""

    profile_id: str
    path: Path
    raw_text: str
    body_text: str
    sha256: str
    estimated_tokens: int


@dataclass(frozen=True)
class StyleProfileBundle:
    """Resolved core + optional genre tone style profile bundle for prompt assembly."""

    core: LoadedStyleProfile
    tone_preset_id: Optional[str]
    tone_overlay_id: Optional[str]
    tone_overlay: Optional[LoadedStyleProfile]
    manifest_sha256: str

    @property
    def total_tokens(self) -> int:
        return self.core.estimated_tokens + (self.tone_overlay.estimated_tokens if self.tone_overlay else 0)

    def format_for_prompt(self, *, compact: bool = False) -> str:
        """Render the bundle for injection under STYLE.md / core rules."""
        core_body = _compact_markdown(self.core.body_text) if compact else self.core.body_text
        parts = [core_body]
        if self.tone_overlay is not None:
            tone_body = _compact_markdown(self.tone_overlay.body_text) if compact else self.tone_overlay.body_text
            parts.append(tone_body)
        return "\n".join(parts).strip()


def _compact_markdown(body: str) -> str:
    """Collapse blank lines and extra spaces for `--compact-prompt` without dropping rules."""
    lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lines.append(line)
    return "\n".join(lines)


def _load_validated_profile(
    profile_id: str,
    path: Path,
    *,
    max_tokens: int,
) -> LoadedStyleProfile:
    if not path.is_file():
        raise FileNotFoundError(f"Style profile file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    if not has_attribution_header(raw_text):
        raise ValueError(f"Style profile {path} is missing mandatory Saturngod attribution header")
    body_text = strip_attribution_comments(raw_text)
    if not body_text:
        raise ValueError(f"Style profile {path} is empty after stripping attribution header")
    toks = estimate_tokens(body_text)
    if toks > max_tokens:
        raise ValueError(
            f"Style profile '{profile_id}' exceeds token budget ({toks} > {max_tokens}) at {path}"
        )
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    return LoadedStyleProfile(
        profile_id=profile_id,
        path=path,
        raw_text=raw_text,
        body_text=body_text,
        sha256=digest,
        estimated_tokens=toks,
    )


def load_style_profiles(
    tone_preset_id: Optional[str] = None,
    *,
    profiles_dir: Path = DEFAULT_STYLE_PROFILES_DIR,
    core_max_tokens: int = CORE_MAX_TOKENS,
    tone_max_tokens: int = TONE_MAX_TOKENS,
) -> Optional[StyleProfileBundle]:
    """Load and validate Core + mapped tone overlay from `profiles_dir`.

    Returns `None` only when `profiles_dir / 'manifest.json'` does not exist
    (e.g., an isolated test fixture directory with style profiles absent).
    Raises `ValueError` or `FileNotFoundError` if manifest or any configured profile is invalid.
    """
    resolved_dir = Path(profiles_dir)
    manifest_path = resolved_dir / "manifest.json"
    if not manifest_path.is_file():
        return None

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()
    manifest: dict[str, Any] = json.loads(manifest_raw)

    core_cfg = manifest.get("core_profile") or {}
    core_id = str(core_cfg.get("id") or "burmese_craft_core")
    core_rel = str(core_cfg.get("file") or "").strip()
    if not core_rel:
        raise ValueError("manifest.json missing core_profile.file")

    core_prof = _load_validated_profile(
        core_id,
        resolved_dir / core_rel,
        max_tokens=int(core_max_tokens),
    )

    canonical_tone = (tone_preset_id or "default").strip().lower() or "default"
    tone_mappings: dict[str, Optional[str]] = dict(manifest.get("tone_mappings") or {})
    tone_overlay_id = tone_mappings.get(canonical_tone)
    tone_overlay: Optional[LoadedStyleProfile] = None

    if tone_overlay_id:
        tone_profiles_cfg = manifest.get("tone_profiles") or {}
        if tone_overlay_id not in tone_profiles_cfg:
            raise ValueError(f"Unknown tone_overlay_id '{tone_overlay_id}' in manifest.json")
        tone_rel = str((tone_profiles_cfg[tone_overlay_id] or {}).get("file") or "").strip()
        if not tone_rel:
            raise ValueError(f"manifest.json missing file for tone profile '{tone_overlay_id}'")
        tone_overlay = _load_validated_profile(
            tone_overlay_id,
            resolved_dir / tone_rel,
            max_tokens=int(tone_max_tokens),
        )

    return StyleProfileBundle(
        core=core_prof,
        tone_preset_id=canonical_tone,
        tone_overlay_id=tone_overlay_id,
        tone_overlay=tone_overlay,
        manifest_sha256=manifest_sha,
    )

"""Context manager: STYLE.md enforcement, inline math/code protection, and prompt builder.

Responsibilities:
1. Read STYLE.md before every translation run and compute its SHA-256 hash.
2. Deterministically protect inline math, code, and URL spans using placeholders
   ([[MATH_001]], [[CODE_001]], etc.) before sending text to the LLM, and
   restore + verify every placeholder identically after translation.
3. Assemble rich, structured prompts with STYLE.md rules, section/chapter
   context, preceding context, filtered glossary entries, and strict Unicode
   Burmese + JSON schema instructions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from engine.glossary import GlossaryEntry, GlossaryManager
from engine.style_profiles import (
    DEFAULT_STYLE_PROFILES_DIR,
    StyleProfileBundle,
    load_style_profiles,
)
from processors.chunking import TranslationChunk

DEFAULT_STYLE_PATH = Path(__file__).resolve().parent.parent / "STYLE.md"

# Placeholder pattern used to detect dropped, mutated, or stray placeholders
_PLACEHOLDER_TOKEN_RE = re.compile(r"\[\[(?:I?MATH|CODE)_\d{3,}\]\]")
# Pre-existing inline math tokens emitted by EPUB/DOCX parsers (e.g. [[IMATH_001]])
_IMATH_TOKEN_RE = re.compile(r"\[\[IMATH_\d{3,}\]\]")

# Regex patterns for deterministic span protection (applied in priority order)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_DISPLAY_DOLLAR_MATH_RE = re.compile(r"\$\$[\s\S]+?\$\$")
_DISPLAY_BRACKET_MATH_RE = re.compile(r"\\\[[\s\S]+?\\\]")
_INLINE_PAREN_MATH_RE = re.compile(r"\\\([\s\S]+?\\\)")
# Inline $...$: avoid currency like $50 or $1,200.50 (require non-space edges and not purely money)
_INLINE_DOLLAR_MATH_RE = re.compile(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)")
_CURRENCY_ONLY_RE = re.compile(r"^\s*\d[\d,]*(?:\.\d+)?\s*$")
# Explicit LaTeX math commands with braces outside $...$
_LATEX_CMD_RE = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|sum|prod|int|iint|iiint|oint|lim|log|ln|exp|sin|cos|tan|"
    r"alpha|beta|gamma|delta|epsilon|varepsilon|theta|lambda|mu|pi|sigma|omega|phi|psi|"
    r"infty|partial|nabla|cdot|times|pm|mp|leq|geq|neq|approx|equiv|in|notin|subset|"
    r"subseteq|cup|cap|rightarrow|leftarrow|Rightarrow|Leftarrow|forall|exists|mathbb|mathbf|mathrm|mathcal)"
    r"(?:[_^](?:\{[^{}]*\}|[A-Za-z0-9]))*(?:\{[^{}]*\})*"
)
# URLs (http/https)
_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+")

# Inline Unicode math symbol set (Greek, mathematical operators, arrows, double-struck, math alnum)
_MATH_SYMBOL_RE = re.compile(
    r"[\u2200-\u22FF\u2A00-\u2AFF\u27C0-\u27EF\u2190-\u21FF"
    r"\u0391-\u03A9\u03B1-\u03C9"
    r"\u2102\u210D\u2115\u2119\u211A\u211D\u2124"
    r"\u00B1\u00D7\u00F7\U0001D400-\U0001D7FF]"
)
_KNOWN_MATH_FUNCS: frozenset[str] = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "max", "min",
        "argmax", "argmin", "sup", "inf", "det", "dim", "mod", "var", "cov",
        "grad", "div", "curl", "sgn", "rank", "tr", "dx", "dy", "dz", "dt",
    }
)
_MATH_OP_TOKENS: frozenset[str] = frozenset(
    {"+", "-", "*", "/", "=", "<", ">", "<=", ">=", "!=", "->", "<-", "^", "_", "|", ":"}
)
_FORMULA_TOKEN_RE = re.compile(
    r"\s+"
    r"|<=|>=|!=|->|<-"
    r"|[A-Za-z]+(?:[_^](?:\{[^{}]*\}|[A-Za-z0-9]+)|[\u2070-\u209F\u00B2\u00B3\u00B9])+"
    r"|[_^](?:\{[^{}]*\}|[A-Za-z0-9]+)"
    r"|\d+(?:\.\d+)?"
    r"|[A-Za-z]+"
    r"|[\u2200-\u22FF\u2A00-\u2AFF\u27C0-\u27EF\u2190-\u21FF"
    r"\u0391-\u03A9\u03B1-\u03C9"
    r"\u2102\u210D\u2115\u2119\u211A\u211D\u2124"
    r"\u00B1\u00D7\u00F7\U0001D400-\U0001D7FF"
    r"\u2070-\u209F\u00B2\u00B3\u00B9]+"
    r"|."
)

# Zawgyi detection regexes for instant guard during translation.
# IMPORTANT: In standard Unicode Burmese, U+1031 (ေ) and U+103B (ျ) legitimately
# follow a consonant (and may precede the next syllable's consonant, e.g. ချက်, မေတ္တာ).
# They indicate Zawgyi ONLY when they appear in visual prefix order (NOT preceded by a consonant/medial).
_ZAWGYI_SUSPECT_RE = re.compile(
    r"[\u105A\u1060-\u1097]"  # Zawgyi-repurposed codepoints not used in standard Burmese prose
    r"|(?<![\u1000-\u1021\u103B-\u103E\u103F])\u1031[\u1000-\u1021]"  # Visual-order e-vowel before consonant
    r"|(?<![\u1000-\u1021])\u103B[\u1000-\u1021]"  # Visual-order ya-yit before consonant
    r"|[\u107E-\u1084][\u1000-\u1021]"  # Zawgyi ya-yit variants
)

# Garbled Myanmar Unicode combining cluster patterns (invalid orphan or doubled marks)
_GARBLED_MYANMAR_RE = re.compile(
    r"(?:^|\s)[\u102B-\u103E\u1056-\u1059]"  # Orphan dependent vowel/medial/asat/virama after space or start
    r"|\u1039(?![\u1000-\u1021])"  # Virama not followed by a Myanmar consonant
    r"|\u1039[\u102B-\u103E]"  # Virama followed directly by combining mark
    r"|([\u102D\u102E\u102F\u1030\u1031\u1032\u1036\u1037\u1038\u1039\u103A\u103B\u103C\u103D\u103E])\1"  # Doubled mark
)

# Common English prose function words used to distinguish real untranslated English sentences
# from technical identifiers, proper nouns, or bibliographic author/title references
_ENG_PROSE_FUNC_WORDS: frozenset[str] = frozenset(
    {
        "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "in", "that",
        "for", "with", "we", "it", "this", "these", "those", "can", "will", "would", "should",
        "have", "has", "had", "not", "from", "by", "on", "as", "if", "when", "where", "which",
        "what", "how", "why", "let's", "lets", "try", "see", "happens", "because", "so", "but",
        "or", "an", "you", "your", "they", "their", "our", "does", "do", "did", "then", "than",
        "into", "over", "about", "after", "before", "between", "through", "anyway", "just",
        "also", "only", "very", "more", "most", "some", "each", "every", "such", "here", "there",
    }
)
_ENG_WORD_RUN_RE = re.compile(r"\b[A-Za-z][A-Za-z'\-]{0,24}(?:\s+[A-Za-z][A-Za-z'\-]{0,24}){6,}\b")


@dataclass(frozen=True)
class ProtectedSpan:
    """A protected inline math or code span replaced by a deterministic placeholder."""

    placeholder: str
    original: str
    kind: str  # "MATH" or "CODE"

    def to_dict(self) -> dict[str, str]:
        return {
            "placeholder": self.placeholder,
            "original": self.original,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProtectedSpan":
        return cls(
            placeholder=str(data["placeholder"]),
            original=str(data["original"]),
            kind=str(data.get("kind", "MATH")),
        )


@dataclass
class ProtectedBlock:
    """Block text after placeholder substitution, ready for LLM prompting."""

    block_id: str
    block_type: str
    source_page: int
    original_text: str
    protected_text: str
    references: list[str] = field(default_factory=list)
    formatting: dict[str, Any] = field(default_factory=dict)
    spans: list[ProtectedSpan] = field(default_factory=list)


def load_style_guide(style_path: Path = DEFAULT_STYLE_PATH) -> tuple[str, str]:
    """Read STYLE.md (never modifying it) and return `(content, sha256_hex)`."""
    resolved = Path(style_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Mandatory STYLE.md not found at {resolved}. Translation cannot proceed without STYLE.md."
        )
    raw_bytes = resolved.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"Mandatory STYLE.md at {resolved} is empty.")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return raw_bytes.decode("utf-8"), sha256


def _is_math_anchor(tok: str) -> bool:
    return bool(_MATH_SYMBOL_RE.search(tok))


def _is_math_operand(tok: str) -> bool:
    if not tok or tok.isspace():
        return False
    if _is_math_anchor(tok):
        return True
    if tok[0] in "_^" and len(tok) > 1:
        return True
    if tok[0].isdigit():
        return True
    if re.fullmatch(r"[A-Za-z](?:[_^](?:\{[^{}]*\}|[A-Za-z0-9]+)|[\u2070-\u209F\u00B2\u00B3\u00B9])*", tok):
        return True
    if tok.lower() in _KNOWN_MATH_FUNCS:
        return True
    return False


def _is_math_token(tok: str) -> bool:
    return _is_math_operand(tok) or tok in _MATH_OP_TOKENS or tok in {"(", ")", "[", "]", "{", "}", ",", "'"}


def _find_unicode_math_spans(text: str) -> list[tuple[int, int]]:
    """Find inline Unicode mathematical expressions without swallowing English prose."""
    if not _MATH_SYMBOL_RE.search(text):
        return []

    tokens = [(m.start(), m.end(), m.group(0)) for m in _FORMULA_TOKEN_RE.finditer(text)]
    n = len(tokens)
    anchor_indices = [i for i, (_, _, tok) in enumerate(tokens) if _is_math_anchor(tok)]
    if not anchor_indices:
        return []

    def can_step(cur_idx: int, next_idx: int, direction: int) -> bool:
        tok = tokens[next_idx][2]
        if tok.isspace():
            peek = next_idx + direction
            if not (0 <= peek < n):
                return False
            ptok = tokens[peek][2]
            prev_tok = tokens[cur_idx][2]
            if not _is_math_token(ptok):
                return False
            # Don't swallow standalone English 'a' or 'I' unless joined by an operator/math-relation
            if ptok in {"a", "I"} and prev_tok not in _MATH_OP_TOKENS and not _is_math_anchor(prev_tok):
                return False
            # Cross whitespace only if connecting via operator, math symbol, or valid operand
            if prev_tok in _MATH_OP_TOKENS or ptok in _MATH_OP_TOKENS:
                return True
            if _is_math_anchor(prev_tok) or _is_math_anchor(ptok):
                return True
            if prev_tok in {",", "(", "["} or ptok in {")", "]"}:
                return True
            return False
        return _is_math_token(tok)

    raw_ranges: list[tuple[int, int]] = []
    for idx in anchor_indices:
        left = idx
        while left > 0 and can_step(left, left - 1, -1):
            left -= 1
        right = idx
        while right < n - 1 and can_step(right, right + 1, 1):
            right += 1

        # Trim trailing/leading whitespace, commas, or unbalanced punctuation
        while left < right and (tokens[left][2].isspace() or tokens[left][2] in {",", ")", "]", "}", ":"}):
            left += 1
        while right > left and (tokens[right][2].isspace() or tokens[right][2] in {",", "(", "[", "{", ":"}):
            right -= 1

        start_pos = tokens[left][0]
        end_pos = tokens[right][1]
        if start_pos < end_pos:
            raw_ranges.append((start_pos, end_pos))

    # Merge overlapping or adjacent ranges
    raw_ranges.sort()
    merged: list[tuple[int, int]] = []
    for s, e in raw_ranges:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def protect_spans(text: str) -> tuple[str, list[ProtectedSpan]]:
    """Replace inline code, URLs, and mathematical expressions with deterministic placeholders.

    Pre-existing inline math tokens (`[[IMATH_001]]`) from EPUB/DOCX parsers are preserved
    identically and tracked in `spans` so `restore_spans()` verifies they were never dropped
    or mutated. Other protected spans use `[[CODE_001]]` and `[[MATH_001]]` numbering per block.
    Returns `(protected_text, spans)`.
    """
    if not text:
        return text, []

    occupied: list[tuple[int, int]] = []
    accepted: list[tuple[int, int, str, str]] = []  # (start, end, kind, original)

    def overlaps(start: int, end: int) -> bool:
        for s, e in occupied:
            if start < e and end > s:
                return True
        return False

    # 0. Highest priority: preserve pre-existing [[IMATH_NNN]] tokens verbatim
    for match in _IMATH_TOKEN_RE.finditer(text):
        start, end = match.start(), match.end()
        if start < end and not overlaps(start, end):
            occupied.append((start, end))
            accepted.append((start, end, "IMATH", match.group(0)))

    # Collect candidate non-overlapping matches in priority order
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("CODE", _FENCED_CODE_RE),
        ("CODE", _INLINE_CODE_RE),
        ("MATH", _DISPLAY_DOLLAR_MATH_RE),
        ("MATH", _DISPLAY_BRACKET_MATH_RE),
        ("MATH", _INLINE_PAREN_MATH_RE),
        ("MATH", _INLINE_DOLLAR_MATH_RE),
        ("MATH", _LATEX_CMD_RE),
        ("CODE", _URL_RE),
    ]

    for kind, regex in patterns:
        for match in regex.finditer(text):
            start, end = match.start(), match.end()
            raw = match.group(0)

            # Skip pure currency expressions like $50 or $1,200.00
            if regex is _INLINE_DOLLAR_MATH_RE:
                inner = match.group(1)
                if _CURRENCY_ONLY_RE.match(inner):
                    continue

            # Trim trailing sentence punctuation accidentally attached to URLs
            if regex is _URL_RE:
                while raw and raw[-1] in ".,;:!?":
                    raw = raw[:-1]
                    end -= 1

            if start >= end or overlaps(start, end):
                continue

            occupied.append((start, end))
            accepted.append((start, end, kind, raw))

    # Token-based Unicode math expression pass
    for start, end in _find_unicode_math_spans(text):
        if start < end and not overlaps(start, end):
            occupied.append((start, end))
            accepted.append((start, end, "MATH", text[start:end]))

    if not accepted:
        return text, []

    # Sort left-to-right for deterministic numbering
    accepted.sort(key=lambda item: item[0])

    counters = {"MATH": 0, "CODE": 0}
    spans: list[ProtectedSpan] = []
    parts: list[str] = []
    cursor = 0

    for start, end, kind, original in accepted:
        if kind == "IMATH":
            placeholder = original
        else:
            counters[kind] += 1
            placeholder = f"[[{kind}_{counters[kind]:03d}]]"
        spans.append(ProtectedSpan(placeholder=placeholder, original=original, kind=kind))
        parts.append(text[cursor:start])
        parts.append(placeholder)
        cursor = end

    parts.append(text[cursor:])
    return "".join(parts), spans


def restore_spans(
    translated_text: str,
    spans: Sequence[ProtectedSpan],
) -> tuple[str, list[str]]:
    """Restore deterministic placeholders and verify zero drops or mutations.

    For `kind == "IMATH"`, verifies each `[[IMATH_NNN]]` token appears with exact
    expected multiplicity and remains verbatim in the returned text for Typst export.
    Returns `(restored_text, errors)`.
    """
    errors: list[str] = []
    result = translated_text

    expected_counts: dict[str, int] = {}
    for span in spans:
        expected_counts[span.placeholder] = expected_counts.get(span.placeholder, 0) + 1

    expected_tokens = set(expected_counts.keys())
    found_tokens = _PLACEHOLDER_TOKEN_RE.findall(translated_text)

    checked: set[str] = set()
    for span in spans:
        if span.placeholder in checked:
            continue
        checked.add(span.placeholder)
        expected_n = expected_counts[span.placeholder]
        count = result.count(span.placeholder)
        if count < expected_n:
            errors.append(
                f"Missing protected placeholder {span.placeholder} "
                f"(expected {expected_n}, found {count}; original: {span.original!r})"
            )
        elif count > expected_n:
            errors.append(
                f"Duplicated protected placeholder {span.placeholder} "
                f"(expected {expected_n}, found {count})"
            )

    for token in found_tokens:
        if token not in expected_tokens:
            errors.append(f"Unexpected or mutated placeholder token in output: {token}")

    # Restore exact originals for MATH/CODE spans (IMATH tokens intentionally remain verbatim)
    for span in spans:
        if span.kind != "IMATH" and span.placeholder in result:
            result = result.replace(span.placeholder, span.original)

    # Check if any unreplaced MATH/CODE placeholder artifacts remain
    allowed_remaining = {s.original for s in spans}
    stray = _PLACEHOLDER_TOKEN_RE.findall(result)
    for token in stray:
        if token not in allowed_remaining:
            errors.append(f"Unresolved placeholder token remained after restoration: {token}")

    return result, errors


def detect_zawgyi(text: str) -> Optional[str]:
    """Quick Zawgyi contamination check. Returns description if suspected, else None."""
    if not text:
        return None
    match = _ZAWGYI_SUSPECT_RE.search(text)
    if match:
        snippet = text[max(0, match.start() - 8) : min(len(text), match.end() + 8)]
        return f"Suspected Zawgyi encoding sequence near {snippet!r}"
    return None


def detect_garbled_myanmar(text: str) -> Optional[str]:
    """Detect malformed/orphan Myanmar Unicode combining clusters in translated text."""
    if not text:
        return None
    try:
        from qa.completeness import detect_garbled_myanmar_sequences

        findings = [
            f for f in detect_garbled_myanmar_sequences(text)
            if f.get("severity") == "error"
        ]
        if findings:
            samples = findings[0].get("samples") or []
            snippet = samples[0].get("snippet", "") if samples else ""
            return f"Garbled/malformed Myanmar Unicode sequence ({findings[0].get('rule')}) near {snippet!r}"
        return None
    except ImportError:
        match = _GARBLED_MYANMAR_RE.search(text)
        if match:
            snippet = text[max(0, match.start() - 8) : min(len(text), match.end() + 8)]
            return f"Garbled/malformed Myanmar Unicode sequence near {snippet!r}"
        return None


def detect_untranslated_english_segment(
    translated_text: str,
    *,
    block_type: str = "paragraph",
) -> Optional[str]:
    """Detect embedded untranslated English prose sentences (>= 7 consecutive English words).

    Delegates to qa.completeness.detect_untranslated_english_segments so translator
    retry guards and QA completeness validation share exact logic and exemptions.
    """
    if not translated_text or (block_type or "").lower() in {"code", "equation", "citation", "image", "figure", "header", "footer"}:
        return None
    try:
        from qa.completeness import detect_untranslated_english_segments

        segments = detect_untranslated_english_segments(translated_text)
        if segments:
            seg = segments[0]
            return (
                f"Untranslated English prose segment ({seg.get('word_count', '?')} words) found inside "
                f"translated block: {seg.get('snippet', '')!r}"
            )
        return None
    except ImportError:
        cleaned = _FENCED_CODE_RE.sub(" ", translated_text)
        cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
        cleaned = _URL_RE.sub(" ", cleaned)
        cleaned = _PLACEHOLDER_TOKEN_RE.sub(" ", cleaned)
        cleaned = _DISPLAY_DOLLAR_MATH_RE.sub(" ", cleaned)
        cleaned = _INLINE_DOLLAR_MATH_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\([A-Za-z0-9\s,\-/'\.]{1,48}\)", " ", cleaned)

        for match in _ENG_WORD_RUN_RE.finditer(cleaned):
            run = match.group(0).strip()
            words = [w.strip("'-").lower() for w in run.split() if w.strip("'-")]
            if len(words) < 7:
                continue
            func_hits = sum(1 for w in words if w in _ENG_PROSE_FUNC_WORDS)
            if func_hits >= 2:
                snippet = run[:100] + ("..." if len(run) > 100 else "")
                return (
                    f"Untranslated English prose segment ({len(words)} words) found inside "
                    f"translated block: {snippet!r}"
                )
        return None


class ContextManager:
    """Manages STYLE.md loading, span protection, and structured prompt construction."""

    def __init__(
        self,
        style_path: Path = DEFAULT_STYLE_PATH,
        *,
        document_title: str = "",
        register: str = "Clear, informative, natural Burmese",
        document_metadata: Optional[dict[str, Any]] = None,
        tone_profile: Any = None,
        compact_prompt: bool = False,
        emit_translation_notes: bool = True,
        style_profiles_dir: Optional[Path] = DEFAULT_STYLE_PROFILES_DIR,
        enable_style_profiles: bool = True,
    ) -> None:
        self.style_path = Path(style_path)
        self.style_text, self.style_sha256 = load_style_guide(self.style_path)
        self.document_title = document_title
        self.register = (getattr(tone_profile, "register", None) or register) if tone_profile else register
        self.document_metadata = dict(document_metadata or {})
        self.tone_profile = tone_profile
        self.compact_prompt = bool(compact_prompt)
        self.emit_translation_notes = bool(emit_translation_notes)
        preset_id = getattr(tone_profile, "preset_id", None) if tone_profile is not None else "default"
        self.style_profile_bundle: Optional[StyleProfileBundle] = (
            load_style_profiles(preset_id, profiles_dir=style_profiles_dir)
            if (enable_style_profiles and style_profiles_dir is not None)
            else None
        )

    def protect_chunk(self, chunk: TranslationChunk) -> list[ProtectedBlock]:
        """Protect inline math/code/URL spans for every block in `chunk`."""
        protected_blocks: list[ProtectedBlock] = []
        for blk in chunk.blocks:
            orig = blk.source_text or ""
            protected_text, spans = protect_spans(orig)
            protected_blocks.append(
                ProtectedBlock(
                    block_id=blk.block_id,
                    block_type=blk.block_type,
                    source_page=int(getattr(blk, "source_page", 0) or 0),
                    original_text=orig,
                    protected_text=protected_text,
                    references=list(getattr(blk, "references", None) or []),
                    formatting=dict(getattr(blk, "formatting", None) or {}),
                    spans=spans,
                )
            )
        return protected_blocks

    def _tone_instructions(self) -> str:
        if self.tone_profile is not None:
            tp = self.tone_profile
            extra = ""
            if getattr(tp, "mixed_register", False):
                extra = (
                    " Mixed-register rule: use accessible, clear explanations for `body_accessible` blocks, "
                    "and strict formal/mathematical precision for `formal_technical` blocks."
                )
            return f"Tone preset `{tp.preset_id}` ({tp.register}): {tp.prompt_instructions}{extra}"
        return f"Target register: {self.register}."

    def build_chunk_prompt(
        self,
        chunk: TranslationChunk,
        protected_blocks: Sequence[ProtectedBlock],
        glossary_entries: Sequence[GlossaryEntry],
        *,
        chapter_title: Optional[str] = None,
        extra_feedback: Optional[str] = None,
    ) -> str:
        """Build the structured prompt payload for a translation chunk."""
        from engine.tone import classify_block_sub_register

        sections: list[str] = []
        notes_rule = (
            "   - `translation_notes`: optional array (max 3/chunk) for suspected source errors "
            "(`possible_source_error`) or context-sensitive terms (`terminology_ambiguity`) with "
            "`{block_id, category, severity, source_excerpt, note_burmese, suggested_term?}`. "
            "STRICT NON-MUTATION RULE: NEVER alter, fix, or rewrite suspected errors inside `translated_text`; "
            "translate literally as written and emit a `translation_notes` entry with exact `source_excerpt`.\n"
            if self.emit_translation_notes
            else ""
        )

        if self.compact_prompt:
            # Token-efficient core prompt (~350-450 tokens) retaining STYLE.md sha256 provenance
            sections.append(
                f"You are an English-to-Burmese translator (STYLE.md sha256: `{self.style_sha256[:16]}`).\n"
                "NO TOOLS/FILES/COMMANDS. Return ONLY a single JSON object matching `schemas/translation_chunk_response.json`.\n\n"
                "## CORE RULES\n"
                f"1. **Tone & Unicode Burmese**: Output standard Myanmar Unicode (U+1000–U+109F, NEVER Zawgyi). {self._tone_instructions()}\n"
                "2. **Complete & Natural Fidelity**: Translate EVERY English sentence completely into clear, direct active Burmese without stiff bookish endings (`ဖြစ်သည်`, `ဖြစ်ကြောင်း`, `စေရန် ဖြစ်သည်`), stiff pronouns (`ယင်း`, `၎င်း`), or calque padding (`ပြုလုပ်ခြင်းဖြစ်သည်`). Keep repeated heading labels consistent (e.g., `Pattern 1/2/3` -> `ပုံစံ 1/2/3`). "
                "Never summarize, omit, add commentary, or silently 'fix' source typos/formulas.\n"
                "3. **Placeholders, Math & Terms**: Copy EVERY `[[IMATH_NNN]]`, `[[MATH_NNN]]`, `[[CODE_NNN]]` token verbatim "
                "(exact digits & brackets). Keep bold vectors vs italic scalars, operators (`⊗` vs `⊘`, `∂`, `η`, `∇`), "
                "numbers, units, citations, and English technical/math terms consistent.\n"
                "4. **Formatting**: Preserve table pipes/newlines, list numbering, and heading numbers.\n"
                "5. **JSON Keys**: `translations` (`[{block_id, translated_text, notes?}]` for all input IDs in order), "
                "`unresolved_terms` (`[{source_term, suggested_translation, reason}]`), `warnings` (`[]`),\n"
                + notes_rule
            )
            if self.style_profile_bundle is not None:
                sections.append(
                    "## BURMESE CRAFT & TONE PROFILE\n"
                    + self.style_profile_bundle.format_for_prompt(compact=True)
                )
        else:
            # 1. Role & Hard Constraints
            sections.append(
                "You are an expert English-to-Burmese document translator operating inside "
                "the Agy Document Translator pipeline.\n"
                "CRITICAL EXECUTION RULE: DO NOT CALL ANY TOOLS, DO NOT READ ANY FILES, AND DO NOT "
                "RUN ANY SHELL COMMANDS. `STYLE.md`, glossary entries, and source blocks are already "
                "embedded in full below. Respond IMMEDIATELY in a SINGLE turn with ONLY the structured JSON.\n\n"
                "## MANDATORY TRANSLATION CONSTRAINTS\n"
                "1. **Standard Unicode Burmese ONLY**: Output natural, idiomatic modern Burmese "
                "in standard Unicode (Myanmar block U+1000–U+109F). NEVER produce Zawgyi encoding.\n"
                "2. **Complete & Faithful (NO Untranslated English Sentences)**: Translate EVERY "
                "block and EVERY English prose sentence inside `BLOCKS TO TRANSLATE` completely "
                "and accurately into Burmese. NEVER leave an English prose sentence untranslated "
                "inside a Burmese paragraph, NEVER omit sentences, NEVER summarize, NEVER add "
                "unsolicited commentary, and NEVER silently alter suspected source typos or equations.\n"
                f"   - {self._tone_instructions()}\n"
                "3. **Protected Placeholders & Math Notation**: Keep every placeholder token matching "
                "`[[IMATH_NNN]]`, `[[MATH_NNN]]`, or `[[CODE_NNN]]` EXACTLY as written — "
                "identical spelling, digits, casing, and double brackets. Do NOT translate, "
                "delete, merge, or alter them. Preserve bold vector notation vs italic scalar "
                "notation and mathematical operators (`⊗` vs `⊘`, `∂`, `η`, `∇`) verbatim.\n"
                "4. **Terminology, Numbers, Units, References & Structure**: Follow all approved "
                "glossary pairings consistently across chapters. Preserve all numbers, dates, units, "
                "citations, equation numbers, and cross-references (e.g., Figure 1, Table 2, Eq. (3)). "
                "For `table` blocks, preserve column/row structure and pipe (`|`) or newline delimiters. "
                "For `list` blocks, preserve bullet/numbering structure. For `heading` blocks, keep "
                "concise heading style and preserve any leading section numbering (e.g., `2.1`).\n"
                "5. **Exact JSON Schema Output**: Return ONLY a single valid JSON object matching "
                "`schemas/translation_chunk_response.json` with keys:\n"
                "   - `translations`: array containing EXACTLY one object per input block_id in "
                "the exact same order: `{\"block_id\": \"...\", \"translated_text\": \"...\", \"notes\": \"...\"}`.\n"
                "   - `unresolved_terms`: array of `{\"source_term\": \"...\", \"suggested_translation\": \"...\", \"reason\": \"...\"}` "
                "(empty array `[]` if none).\n"
                "   - `warnings`: array of strings flagging OCR garbling, broken text, or ambiguity "
                "(empty array `[]` if none).\n"
                + notes_rule
            )

            # 2. Full STYLE.md
            sections.append(
                f"## STYLE GUIDE (`STYLE.md`, sha256: `{self.style_sha256}`)\n"
                f"Target register: {self.register}\n\n"
                f"{self.style_text.strip()}"
            )
            if self.style_profile_bundle is not None:
                sections.append(
                    "## BURMESE CRAFT & TONE PROFILE\n"
                    + self.style_profile_bundle.format_for_prompt(compact=False)
                )

        # 3. Document & Section Context
        ctx_lines = [
            f"- Document title: {self.document_title or '(untitled)'}",
            f"- Chunk ID: {chunk.chunk_id}",
            f"- Chapter ID: {chunk.chapter_id or '(none)'}",
        ]
        if chapter_title:
            ctx_lines.append(f"- Chapter title: {chapter_title}")
        if chunk.section_id and not self.compact_prompt:
            ctx_lines.append(f"- Section ID: {chunk.section_id}")
        if chunk.section_heading:
            ctx_lines.append(f"- Section heading: {chunk.section_heading}")
        if chunk.page_range != (0, 0):
            ctx_lines.append(f"- Pages: {chunk.page_range[0]}–{chunk.page_range[1]}")
        sections.append("## CONTEXT\n" + "\n".join(ctx_lines))

        # 4. Preceding Context
        if chunk.preceding_context:
            prev_lines: list[str] = [
                "Continuity reference ONLY (DO NOT include in `translations`):"
                if self.compact_prompt
                else "Use the following preceding blocks strictly for discourse continuity, pronouns, and terminology consistency. **DO NOT include them in `translations`.**"
            ]
            for idx, snippet in enumerate(chunk.preceding_context, start=1):
                if self.compact_prompt:
                    preview = snippet.translated_text or snippet.source_text
                    prev_lines.append(f"- {snippet.block_id} ({snippet.block_type}): {preview[:250]}")
                else:
                    prev_lines.append(
                        f"\n### Preceding Block {idx} (`{snippet.block_id}`, type: `{snippet.block_type}`)"
                    )
                    prev_lines.append(f"Source: {snippet.source_text}")
                    if snippet.translated_text:
                        prev_lines.append(f"Burmese: {snippet.translated_text}")
            sections.append("## PRECEDING CONTEXT\n" + "\n".join(prev_lines))
        elif not self.compact_prompt:
            sections.append(
                "## PRECEDING CONTEXT (REFERENCE ONLY)\n"
                "(Start of chapter/document — no preceding blocks.)"
            )

        # 5. Approved Glossary Entries (word-boundary scoped to this chunk)
        sections.append(
            "## GLOSSARY\n"
            + GlossaryManager.format_for_prompt(glossary_entries, compact=self.compact_prompt)
        )

        # 6. Blocks to Translate
        has_ocr_blocks = any(bool(pb.formatting.get("is_ocr")) for pb in protected_blocks)
        if has_ocr_blocks:
            sections.append(
                "## OCR GUIDANCE\n"
                "One or more blocks came from scanned OCR: repair obvious line-wrap hyphens only when unambiguous; "
                "mark unreadable fragments `[unreadable: <fragment>]` rather than guessing."
            )

        payload_blocks: list[dict[str, Any]] = []
        blk_by_id = {b.block_id: b for b in chunk.blocks}
        for pb in protected_blocks:
            item: dict[str, Any] = {
                "block_id": pb.block_id,
                "block_type": pb.block_type,
                "source_page": pb.source_page,
                "text": pb.protected_text,
            }
            sub_reg = classify_block_sub_register(blk_by_id.get(pb.block_id, pb), self.tone_profile)
            if sub_reg:
                item["register_hint"] = sub_reg
            if pb.references:
                item["references"] = pb.references
            hints = {
                k: v
                for k, v in pb.formatting.items()
                if k in {
                    "heading_level",
                    "list_type",
                    "is_bold",
                    "table_rows",
                    "table_cols",
                    "math_mode",
                    "is_ocr",
                    "ocr_confidence",
                    "manual_review_required",
                }
            }
            if hints:
                item["formatting_hints"] = hints
            if pb.spans:
                item["required_placeholders"] = [s.placeholder for s in pb.spans]
            payload_blocks.append(item)

        json_dump = (
            json.dumps(payload_blocks, ensure_ascii=False)
            if self.compact_prompt
            else json.dumps(payload_blocks, ensure_ascii=False, indent=2)
        )
        sections.append(
            "## BLOCKS TO TRANSLATE\n"
            "Return exact matching `block_id` values in order.\n\n"
            "```json\n"
            + json_dump
            + "\n```"
        )

        # 7. Optional Retry Correction Feedback
        if extra_feedback:
            sections.append(
                "## CORRECTION REQUIRED FROM PREVIOUS ATTEMPT\n"
                "Fix ALL of the following validation errors in this response:\n"
                + extra_feedback
            )

        return "\n\n".join(sections)

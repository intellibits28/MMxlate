"""Completeness, script integrity (Unicode vs Zawgyi), chapter ordering, and numeric/math QA checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from engine.ir import MATH_STATUSES, MathStatus, get_math_status, has_explicit_raster_fallback
from engine.notes import NOTE_CATEGORIES_MVP

# Block types that are legitimately non-translatable or verbatim-preserved
VALID_EXCLUSION_BLOCK_TYPES = frozenset(
    {"image", "figure", "equation", "code", "header", "footer"}
)

# Block types expected to contain translated Burmese prose when source has prose
TRANSLATABLE_PROSE_TYPES = frozenset(
    {"paragraph", "heading", "list", "caption", "table", "footnote", "citation"}
)

# Core Myanmar Unicode block + Myanmar Extended-A/B
_MYANMAR_RE = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Strip inline technical/math/code/URL spans before checking prose language ratio
_STRIP_NON_PROSE_RE = re.compile(
    r"(?:"
    r"https?://\S+"
    r"|`[^`]+`"
    r"|\$\$[\s\S]+?\$\$"
    r"|\$[^$\n]+\$"
    r"|\\[A-Za-z]+(?:\{[^}]*\})?"
    r"|\[\[(?:IMATH|MATH|CODE|EQ)_[A-Za-z0-9_]+\]\]"
    r")"
)

# Leaked ephemeral translation-engine protection placeholders (must NOT remain in IR)
_LEAKED_PLACEHOLDER_RE = re.compile(r"\[\[(?:MATH|CODE|EQ|INLINE)_[A-Za-z0-9_]+\]\]")

# Persistent inline-math tokens (EPUB MathML / DOCX OMML) that MUST survive verbatim in IR
_IMATH_TOKEN_RE = re.compile(r"\[\[IMATH_\d+\]\]")

# Explicit unreadable OCR marker per STYLE.md Section 5
_UNREADABLE_MARKER_RE = re.compile(r"\[unreadable:[^\]]*\]", re.IGNORECASE)

# Zawgyi-specific detection patterns (designed for zero false positives on valid Unicode Burmese)
_ZAWGYI_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "zawgyi_codepoints_1060_1097",
        re.compile(r"[\u1060-\u1097]"),
    ),
    (
        "zawgyi_codepoint_105A_1033_1034",
        re.compile(r"[\u105A\u1033\u1034]"),
    ),
    (
        "zawgyi_visual_order_e_vowel",
        # In Unicode, U+1031 (ေ) must follow a Myanmar consonant or medial, never start a cluster
        re.compile(r"(?:^|[^\u1000-\u1021\u103B-\u103E\u103F])\u1031"),
    ),
    (
        "zawgyi_e_before_medial",
        # In Unicode, medials (U+103B-U+103E) always precede U+1031 (ေ)
        re.compile(r"\u1031[\u103B-\u103E]"),
    ),
    (
        "zawgyi_visual_order_medial",
        # In Unicode, medials U+103B-U+103E must follow a consonant or earlier medial
        # EXCEPT canonical Burmese spelling ယောက်ျား (U+101A U+1031 U+102C U+1000 U+103A U+103B).
        re.compile(r"(?:^|[^\u1000-\u1021\u103B-\u103E\u103F])(?:[\u103C-\u103E]|(?<!\u101A\u1031\u102C\u1000\u103A)\u103B)"),
    ),
    (
        "zawgyi_virama_1039_as_asat",
        # In Unicode, U+1039 (VIRAMA) must always be followed by a consonant (U+1000-U+1021)
        re.compile(r"\u1039(?![\u1000-\u1021])"),
    ),
    (
        "zawgyi_asat_103A_before_vowel_or_medial",
        # In Zawgyi, U+103A is medial-ya so it appears before vowels/medials; never in Unicode
        # EXCEPT canonical Burmese contraction ကျွန်ုပ် (U+1014 U+103A U+102F U+1015 U+103A)
        # and canonical spelling ယောက်ျား (U+101A U+1031 U+102C U+1000 U+103A U+103B).
        re.compile(r"\u103A(?:[\u102B-\u102E\u1030-\u1032\u1036\u103C-\u103E]|(?<!\u1014\u103A)\u102F|(?<!\u101A\u1031\u102C\u1000\u103A)\u103B)"),
    ),
]

# Numbers & math tokens for integrity checks
_MYANMAR_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![A-Za-z0-9_])"
)
_MATH_SYMBOL_RE = re.compile(r"[\u0391-\u03C9\u2200-\u22FF\u2190-\u21FF\u2A00-\u2AFF]")
_LATEX_INLINE_RE = re.compile(r"\$\$[\s\S]+?\$\$|\$[^$\n]+\$")
_REF_TOKEN_RE = re.compile(
    r"\b(?:Figure|Fig\.|Table|Eq\.|Equation|Section|Theorem|Lemma|Corollary)\s*\(?\d+(?:\.\d+)*\)?",
    re.IGNORECASE,
)

# Sentence-level untranslated English prose detector helpers
_URL_STRIP_RE = re.compile(r"https?://\S+|www\.\S+")
_FENCED_CODE_STRIP_RE = re.compile(r"```[\s\S]*?```")
_BACKTICK_STRIP_RE = re.compile(r"`[^`]+`")
_TOKEN_STRIP_RE = re.compile(r"\[\[(?:I?MATH|CODE)_\d+\]\]")
_CITATION_STRIP_RE = re.compile(
    r"\([A-Z][A-Za-z\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]+|\s+et\s+al\.?)?,?\s*\d{4}[a-z]?(?:;\s*[A-Z][^)]{0,60})?\)"
)
_SHORT_PAREN_STRIP_RE = re.compile(r"\([^()\u1000-\u109F]{1,64}\)")
_MYANMAR_SPLIT_RE = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F]+")
_CHUNK_DELIM_SPLIT_RE = re.compile(r"[\n;]+")
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_TITLE_CASE_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "of", "in", "on", "to",
    "with", "by", "from", "at", "as", "into", "over", "via", "vs",
})
_LOWERCASE_CLAUSE_EXCLUDE_WORDS = frozenset({
    "we", "you", "they", "it", "is", "are", "was", "were", "have", "has",
    "had", "can", "could", "will", "would", "should", "do", "does", "did",
    "let", "let's", "lets", "try", "see", "this", "that", "these", "those",
    "there", "here", "not", "be", "been", "being",
})

_EN_PROSE_FUNCTION_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "will",
    "would", "should", "may", "might", "must", "we", "you", "they", "it",
    "this", "that", "these", "those", "there", "here", "let", "let's",
    "lets", "see", "what", "how", "why", "when", "where", "which", "who",
    "if", "then", "else", "because", "since", "while", "although",
    "however", "therefore", "thus", "so", "but", "not", "no", "also",
    "just", "anyway", "happens", "try", "notice", "note", "recall",
    "consider", "suppose", "assume", "given", "find", "get", "make",
    "take", "use", "using", "shows", "shown", "gives", "means", "follows",
    "to", "of", "in", "on", "for", "with", "from", "by", "as", "into",
    "about", "between", "through", "over", "under", "after", "before",
})
_EN_FINITE_CLAUSE_WORDS = frozenset({
    "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "can", "could", "will", "would", "should",
    "may", "might", "must", "we", "you", "they", "it", "this", "that",
    "these", "those", "there", "let", "let's", "lets", "see", "what",
    "how", "why", "when", "where", "if", "then", "because", "however",
    "therefore", "thus", "but", "not", "anyway", "happens", "try",
    "consider", "suppose", "assume", "recall", "notice", "shows",
    "gives", "means", "doesn't", "don't", "can't", "won't", "isn't",
    "aren't", "it's", "that's", "we'll", "we're", "you'll", "you're",
})

# Garbled Myanmar Unicode cluster rules (distinct from Zawgyi conversion)
_GARBLED_MYANMAR_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "orphan_myanmar_combining_mark",
        "error",
        # Combining vowel/medial/asat/tone/virama floating at start or after non-Myanmar char
        re.compile(r"(?:^|[^\u1000-\u103F\u1050-\u1059])[\u102B-\u103E\u1056-\u1059]"),
    ),
    (
        "duplicate_myanmar_combining_mark",
        "error",
        # Identical Myanmar combining mark repeated consecutively (e.g. ််, ာာ, ိိ, ုု, ့့, းး)
        re.compile(r"([\u102B-\u103E])\1"),
    ),
    (
        "zwsp_before_combining_mark",
        "error",
        # Zero-width space detaching a combining mark from its base consonant
        re.compile(r"[\u1000-\u102A]\u200B[\u102B-\u103E]"),
    ),
    (
        "visarga_followed_by_combining_mark",
        "warning",
        # Visarga (U+1038 း) always terminates a syllable; cannot precede vowel/medial/virama/asat
        re.compile(r"\u1038[\u102B-\u1037\u1039-\u103E]"),
    ),
    (
        "invalid_aa_vowel_stack",
        "warning",
        # U+102B/U+102C (ါ/ာ) cannot be followed by i/ii/u/uu/e/ai dependent vowels
        re.compile(r"[\u102B\u102C][\u102D-\u1032]"),
    ),
]


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    block_id: str | None = None
    source_page: int | None = None
    chapter_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompletenessReport:
    status: str  # "passed" | "warning" | "failed"
    scope_chapter_id: str | None
    total_blocks: int
    translated_blocks: int
    skipped_blocks: int
    failed_blocks: int
    pending_blocks: int
    in_progress_blocks: int
    needs_review_blocks: int
    completed_blocks: int
    total_chapters: int
    completed_chapters: int
    full_completion: bool
    myanmar_unicode_blocks: int
    zawgyi_contaminated_blocks: int
    missing_translation_blocks: list[str]
    duplicate_translation_groups: list[list[str]]
    untranslated_prose_blocks: list[str]
    ordering_issues: list[str]
    chapter_ordering_issues: list[str]
    chapter_results: dict[str, dict[str, Any]]
    inline_math_tokens_checked: int
    inline_math_mismatches: list[dict[str, Any]]
    typst_equation_blocks: int
    ocr_dependent_pages: list[int]
    ocr_pages_processed: list[int]
    ocr_pages_unprocessed: list[int]
    ocr_confidence_summary: dict[str, Any]
    manual_review_items: list[dict[str, Any]]
    numeric_math_mismatches: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    math_status_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def has_myanmar_unicode(text: str) -> bool:
    """Return True if text contains at least one Myanmar Unicode character."""
    return bool(text and _MYANMAR_RE.search(text))


def detect_zawgyi(text: str) -> list[dict[str, Any]]:
    """Detect Zawgyi-specific codepoint sequences in text.

    Returns a list of finding dicts (empty if text is clean Unicode).
    """
    if not text:
        return []
    findings: list[dict[str, Any]] = []
    for rule_name, pattern in _ZAWGYI_RULES:
        matches = list(pattern.finditer(text))
        if matches:
            samples = []
            for m in matches[:3]:
                start = max(0, m.start() - 4)
                end = min(len(text), m.end() + 4)
                snippet = text[start:end]
                codepoints = " ".join(f"U+{ord(ch):04X}" for ch in m.group(0))
                samples.append({"snippet": snippet, "codepoints": codepoints})
            findings.append(
                {
                    "rule": rule_name,
                    "count": len(matches),
                    "samples": samples,
                }
            )
    return findings


def detect_untranslated_english_segments(text: str) -> list[dict[str, Any]]:
    """Detect embedded untranslated English prose sentences (>=7 English prose words)
    inside a translated block while ignoring fenced/inline code, LaTeX math, URLs,
    protected placeholder tokens, citations, short parentheticals, and Title-Case
    bibliographic titles."""
    if not text:
        return []
    cleaned = _URL_STRIP_RE.sub(" ", text)
    cleaned = _FENCED_CODE_STRIP_RE.sub(" ", cleaned)
    cleaned = _LATEX_INLINE_RE.sub(" ", cleaned)
    cleaned = _BACKTICK_STRIP_RE.sub(" ", cleaned)
    cleaned = _TOKEN_STRIP_RE.sub(" ", cleaned)
    cleaned = _CITATION_STRIP_RE.sub(" ", cleaned)
    cleaned = _SHORT_PAREN_STRIP_RE.sub(" ", cleaned)

    segments: list[dict[str, Any]] = []
    for raw_chunk in _MYANMAR_SPLIT_RE.split(cleaned):
        for sub_chunk in _CHUNK_DELIM_SPLIT_RE.split(raw_chunk):
            chunk = sub_chunk.strip()
            if not chunk:
                continue
            words = [
                w for w in _EN_WORD_RE.findall(chunk)
                if len(w) >= 2 or w.lower() in ("a", "i")
            ]
            if len(words) < 7:
                continue

            # Exempt Title-Case bibliographic titles / section headings unless they contain
            # lowercase finite clause words/pronouns.
            non_stop = [
                w for w in words
                if w.lower().replace("’", "'") not in _TITLE_CASE_STOPWORDS
            ]
            if non_stop:
                title_case_ratio = sum(1 for w in non_stop if w[:1].isupper()) / len(non_stop)
                has_lower_clause = any(
                    w.islower() and w.replace("’", "'") in _LOWERCASE_CLAUSE_EXCLUDE_WORDS
                    for w in words
                )
                if title_case_ratio >= 0.70 and not has_lower_clause:
                    continue

            lower_words = [w.lower().replace("’", "'") for w in words]
            func_hits = [w for w in lower_words if w in _EN_PROSE_FUNCTION_WORDS]
            clause_hits = [w for w in lower_words if w in _EN_FINITE_CLAUSE_WORDS]
            if len(func_hits) >= 2 and len(clause_hits) >= 1:
                segments.append(
                    {
                        "word_count": len(words),
                        "clause_indicators": sorted(set(clause_hits))[:6],
                        "snippet": re.sub(r"\s+", " ", chunk)[:140],
                    }
                )
    return segments


def detect_garbled_myanmar_sequences(text: str) -> list[dict[str, Any]]:
    """Detect malformed/garbled Myanmar Unicode combining clusters (orphan combining marks,
    duplicated combining marks, ZWSP-split marks, invalid vowel/visarga stacks)."""
    if not text or not has_myanmar_unicode(text):
        return []
    findings: list[dict[str, Any]] = []
    for rule_name, severity, pattern in _GARBLED_MYANMAR_RULES:
        matches = list(pattern.finditer(text))
        if matches:
            samples = []
            for m in matches[:3]:
                start = max(0, m.start() - 4)
                end = min(len(text), m.end() + 4)
                snippet = text[start:end]
                codepoints = " ".join(f"U+{ord(ch):04X}" for ch in m.group(0))
                samples.append({"snippet": snippet, "codepoints": codepoints})
            findings.append(
                {
                    "rule": rule_name,
                    "severity": severity,
                    "count": len(matches),
                    "samples": samples,
                }
            )
    return findings


_PROTECTED_SPAN_SPLIT_RE = re.compile(
    r"(\[\[(?:I?MATH|CODE|EQ|INLINE)_[A-Za-z0-9_]+\]\]|```[\s\S]*?```|`[^`\n]+`)"
)
_ZWSP_COMBINING_FIX_RE = re.compile(r"([\u1000-\u102A])\u200B([\u102B-\u103E])")
_CANONICAL_MYANMAR_CLUSTER_RE = re.compile(
    r"([\u1000-\u1021\u103F])([\u102B-\u1038\u103A-\u103E]+)"
)
_ZAWGYI_E_BEFORE_MEDIAL_RE = re.compile(r"\u1031[\u103B-\u103E]")
_ZAWGYI_ASAT_BEFORE_VM_RE = re.compile(r"\u103A[\u102B-\u102E\u102F-\u1032\u1036\u103B-\u103E]")

# Unicode UTN #11 Myanmar canonical combining order within a consonant cluster
_MYANMAR_MARK_ORDER: dict[str, int] = {
    "\u103B": 10,  # MEDIAL YA
    "\u103C": 11,  # MEDIAL RA
    "\u103D": 12,  # MEDIAL WA
    "\u103E": 13,  # MEDIAL HA
    "\u1031": 20,  # VOWEL SIGN E
    "\u102D": 30,  # VOWEL SIGN I
    "\u102E": 30,  # VOWEL SIGN II
    "\u1032": 30,  # VOWEL SIGN AI
    "\u102F": 40,  # VOWEL SIGN U
    "\u1030": 40,  # VOWEL SIGN UU
    "\u102B": 50,  # VOWEL SIGN TALL AA
    "\u102C": 50,  # VOWEL SIGN AA
    "\u1036": 60,  # SIGN ANUSVARA
    "\u1037": 70,  # SIGN DOT BELOW (Unicode ccc=7, precedes Asat ccc=9 in NFC)
    "\u103A": 80,  # SIGN ASAT (Unicode ccc=9)
    "\u1038": 90,  # SIGN VISARGA
}


def normalize_myanmar_unicode_canonical(
    text: str,
    *,
    block_type: str = "paragraph",
) -> str:
    """Apply deterministic Myanmar Unicode canonical ordering without altering code/math/Zawgyi.

    Preserves `[[IMATH_NNN]]`, `[[CODE_NNN]]`, fenced/backtick code, `code`/`equation` blocks,
    contraction `ကျွန်ုပ်`, and genuine Zawgyi patterns (so `detect_zawgyi()` still flags them).
    """
    if not text or not has_myanmar_unicode(text):
        return text
    if (block_type or "").lower() in {"code", "equation"}:
        return text

    def _reorder_cluster(match: re.Match[str]) -> str:
        base = match.group(1)
        marks = match.group(2)
        if len(marks) <= 1:
            return match.group(0)
        # Preserve Zawgyi-specific codepoints/orders so detect_zawgyi() catches them cleanly
        if "\u1033" in marks or "\u1034" in marks:
            return match.group(0)
        if base == "\u1014" and marks.startswith("\u103A\u102F"):
            return match.group(0)
        if base == "\u1000" and marks.startswith("\u103A\u103B"):
            return match.group(0)
        if _ZAWGYI_E_BEFORE_MEDIAL_RE.search(marks) or _ZAWGYI_ASAT_BEFORE_VM_RE.search(marks):
            return match.group(0)

        ordered = sorted(marks, key=lambda ch: _MYANMAR_MARK_ORDER.get(ch, 99))
        deduped: list[str] = []
        for ch in ordered:
            if not deduped or deduped[-1] != ch:
                deduped.append(ch)
        return base + "".join(deduped)

    parts = _PROTECTED_SPAN_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if not seg or not has_myanmar_unicode(seg):
            continue
        seg = unicodedata.normalize("NFC", seg)
        seg = _ZWSP_COMBINING_FIX_RE.sub(r"\1\2", seg)
        seg = _CANONICAL_MYANMAR_CLUSTER_RE.sub(_reorder_cluster, seg)
        seg = unicodedata.normalize("NFC", seg)
        parts[idx] = seg
    return "".join(parts)


_CURRENCY_PROSE_DOLLAR_RE = re.compile(
    r"^\s*\d[\d,]*(?:\.\d+)?\s*(?:/\s*$|(?:per|instead|of|vs\.?|to|for|million|billion|tokens?|costs?|price)\b)",
    re.IGNORECASE,
)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


_LATEX_THOUSANDS_SPACE_RE = re.compile(r"(?<=\d),\s+(?=\d{3}(?!\d))")


def _extract_numbers(text: str) -> Counter[str]:
    normalized = (text or "").translate(_MYANMAR_DIGIT_TRANS)
    normalized = _LATEX_THOUSANDS_SPACE_RE.sub(",", normalized)
    tokens = []
    for match in _NUMBER_TOKEN_RE.findall(normalized):
        cleaned = match.replace(",", "")
        tokens.append(cleaned)
    return Counter(tokens)


def _extract_significant_numbers(text: str) -> Counter[str]:
    """Extract numbers that should reliably survive translation (decimals, %, multi-digit, >= 10)."""
    counts = _extract_numbers(text)
    significant: Counter[str] = Counter()
    for token, count in counts.items():
        bare = token.rstrip("%")
        if "." in bare or token.endswith("%") or len(bare) >= 2:
            significant[token] = count
    return significant


def _extract_math_tokens(text: str) -> Counter[str]:
    if not text:
        return Counter()
    tokens: list[str] = []
    tokens.extend(_MATH_SYMBOL_RE.findall(text))
    for expr in _LATEX_INLINE_RE.findall(text):
        if not expr.startswith("$$"):
            inner = expr[1:-1].strip()
            if _CURRENCY_PROSE_DOLLAR_RE.match(inner):
                continue
        tokens.append(_normalize_whitespace(expr))
    return Counter(tokens)


def _check_untranslated_prose(block: Any) -> tuple[str | None, dict[str, Any]]:
    """Return ('error'|'warning'|None, stats) if a translatable block appears untranslated."""
    block_type = getattr(block, "block_type", "")
    if block_type not in TRANSLATABLE_PROSE_TYPES:
        return None, {}

    source = (getattr(block, "source_text", "") or "").strip()
    translated = (getattr(block, "translated_text", "") or "").strip()
    if not source or not translated:
        return None, {}

    cleaned_source = _STRIP_NON_PROSE_RE.sub(" ", source)
    cleaned_trans = _STRIP_NON_PROSE_RE.sub(" ", translated)

    src_ascii = len(_ASCII_LETTER_RE.findall(cleaned_source))
    src_words = _WORD_RE.findall(cleaned_source)
    trans_ascii = len(_ASCII_LETTER_RE.findall(cleaned_trans))
    trans_myanmar = len(_MYANMAR_RE.findall(cleaned_trans))
    total_letters = trans_ascii + trans_myanmar
    ascii_ratio = (trans_ascii / total_letters) if total_letters > 0 else 0.0

    stats = {
        "source_ascii_letters": src_ascii,
        "source_english_words": len(src_words),
        "translated_ascii_letters": trans_ascii,
        "translated_myanmar_chars": trans_myanmar,
        "translated_ascii_ratio": round(ascii_ratio, 3),
    }

    if src_ascii < 25 or len(src_words) < 5:
        return None, stats

    same_as_source = _normalize_whitespace(source).lower() == _normalize_whitespace(translated).lower()

    if block_type == "paragraph":
        if trans_myanmar == 0 and (src_ascii >= 30 or len(src_words) >= 6):
            return "error", stats
        if same_as_source and len(src_words) >= 6:
            return "error", stats
        if ascii_ratio > 0.85 and src_ascii >= 60 and trans_myanmar < 10:
            return "error", stats
    elif block_type in ("list", "caption", "footnote"):
        if trans_myanmar == 0 and src_ascii >= 50 and len(src_words) >= 8:
            return "error", stats
        if same_as_source and len(src_words) >= 8:
            return "error", stats
        if trans_myanmar == 0 and src_ascii >= 30:
            return "warning", stats
    elif block_type in ("heading", "table"):
        if trans_myanmar == 0 and src_ascii >= 50 and len(src_words) >= 8:
            return "warning", stats
    elif block_type == "citation":
        return None, stats

    return None, stats


def check_completeness(doc: Any, *, chapter_id: str | None = None) -> CompletenessReport:
    """Run all completeness, script, chapter-ordering, and numeric/math QA checks on DocumentIR.

    When `chapter_id` is specified, scopes validation to blocks and metadata for that chapter.
    """
    issues: list[Issue] = []
    all_blocks = list(getattr(doc, "blocks", []) or [])
    all_chapters = list(getattr(doc, "chapters", []) or [])

    if chapter_id is not None:
        chapters = [ch for ch in all_chapters if getattr(ch, "chapter_id", None) == chapter_id]
        blocks = [b for b in all_blocks if getattr(b, "chapter_id", None) == chapter_id]
    else:
        chapters = all_chapters
        blocks = all_blocks

    status_counts: Counter[str] = Counter()
    missing_translation_blocks: list[str] = []
    untranslated_prose_blocks: list[str] = []
    ordering_issues: list[str] = []
    chapter_ordering_issues: list[str] = []
    inline_math_tokens_checked = 0
    inline_math_mismatches: list[dict[str, Any]] = []
    typst_equation_blocks = 0
    numeric_math_mismatches: list[dict[str, Any]] = []
    ocr_conf_values: list[float] = []
    ocr_low_conf_blocks: list[dict[str, Any]] = []
    ocr_block_count = 0
    ocr_pages_from_blocks: set[int] = set()
    manual_review_map: dict[str, dict[str, Any]] = {}
    myanmar_unicode_blocks = 0
    zawgyi_contaminated_blocks = 0
    math_status_counts: dict[str, int] = {
        **{status_name: 0 for status_name in sorted(MATH_STATUSES)},
        "unspecified": 0,
    }
    math_requires_verification_count = 0
    math_fallback_events: list[dict[str, Any]] = []

    def _add_manual_review(
        bid: str,
        page: int | None,
        btype: str,
        ocr_conf: float | None,
        reason: str,
    ) -> None:
        existing = manual_review_map.get(bid)
        if existing is None:
            manual_review_map[bid] = {
                "block_id": bid,
                "source_page": page,
                "block_type": btype,
                "ocr_confidence": ocr_conf,
                "reason": reason,
            }
        else:
            if reason and reason not in existing["reason"]:
                existing["reason"] = f"{existing['reason']}; {reason}" if existing["reason"] else reason
            if existing["ocr_confidence"] is None and ocr_conf is not None:
                existing["ocr_confidence"] = ocr_conf

    # Extract OCR page tracking metadata (ocr_summary / ocr_dependent_pages)
    doc_meta = getattr(doc, "metadata", None) or {}
    ocr_summary = doc_meta.get("ocr_summary") if isinstance(doc_meta, dict) else None
    if not isinstance(ocr_summary, dict):
        ocr_summary = {}

    raw_ocr_dep = ocr_summary.get("ocr_dependent_pages")
    if not isinstance(raw_ocr_dep, list) and isinstance(doc_meta, dict):
        for key in ("ocr_dependent_pages", "ocr_pages", "scanned_pages"):
            val = doc_meta.get(key)
            if isinstance(val, list):
                raw_ocr_dep = val
                break
    ocr_dependent_pages = sorted({int(p) for p in (raw_ocr_dep or []) if isinstance(p, (int, str)) and str(p).isdigit()})
    ocr_pages_processed = sorted({int(p) for p in (ocr_summary.get("ocr_pages_processed") or []) if isinstance(p, (int, str)) and str(p).isdigit()})
    raw_unprocessed = ocr_summary.get("ocr_pages_unprocessed")
    ocr_pages_unprocessed_meta = (
        sorted({int(p) for p in raw_unprocessed if isinstance(p, (int, str)) and str(p).isdigit()})
        if isinstance(raw_unprocessed, list)
        else []
    )

    seen_block_ids: set[str] = set()
    seen_order_indices: dict[int, str] = {}
    prev_order: int | None = None
    prev_page: int | None = None

    chapter_ids = {getattr(ch, "chapter_id", None) for ch in chapters}
    chapter_rank = {getattr(ch, "chapter_id", None): i for i, ch in enumerate(chapters)}

    # Check chapter ordering metadata in full-document mode
    if chapter_id is None and chapters:
        seen_ch_ids: set[str] = set()
        prev_ch_order: int | None = None
        prev_ch_start: int | None = None
        for ch in chapters:
            cid = getattr(ch, "chapter_id", "")
            ch_order = getattr(ch, "order_index", 0)
            ch_start = getattr(ch, "start_page", None)
            ch_end = getattr(ch, "end_page", None)
            if cid in seen_ch_ids:
                msg = f"Duplicate chapter_id '{cid}' in DocumentIR."
                chapter_ordering_issues.append(msg)
                issues.append(Issue(severity="error", code="duplicate_chapter_id", message=msg, chapter_id=cid))
            seen_ch_ids.add(cid)

            if prev_ch_order is not None and ch_order < prev_ch_order:
                msg = f"Chapter '{cid}' order_index {ch_order} < previous {prev_ch_order}."
                chapter_ordering_issues.append(msg)
                issues.append(Issue(severity="error", code="chapter_order_regression", message=msg, chapter_id=cid))
            prev_ch_order = ch_order

            if ch_start is not None and ch_end is not None and ch_end < ch_start:
                msg = f"Chapter '{cid}' end_page ({ch_end}) < start_page ({ch_start})."
                chapter_ordering_issues.append(msg)
                issues.append(Issue(severity="error", code="chapter_page_range_invalid", message=msg, chapter_id=cid))

            if prev_ch_start is not None and ch_start is not None and ch_start < prev_ch_start:
                msg = f"Chapter '{cid}' start_page {ch_start} < previous chapter start_page {prev_ch_start}."
                chapter_ordering_issues.append(msg)
                issues.append(Issue(severity="error", code="chapter_page_order_regression", message=msg, chapter_id=cid))
            if ch_start is not None:
                prev_ch_start = ch_start

    # Chapter boundary alignment: a chapter must START at its own heading block.
    # Content blocks that precede the chapter's heading belong to the previous chapter
    # (page-granular TOC splitting bug), and would corrupt Chapter Mode output.
    for ch in chapters:
        cid = getattr(ch, "chapter_id", "")
        ch_meta = getattr(ch, "metadata", None) or {}
        if cid == "ch_000" or (isinstance(ch_meta, dict) and ch_meta.get("is_frontmatter")):
            continue
        ch_title_norm = _normalize_whitespace(getattr(ch, "title", "") or "").lower()
        if not ch_title_norm:
            continue
        ch_blocks_ordered = [
            b
            for b in all_blocks
            if getattr(b, "chapter_id", None) == cid
            and getattr(b, "block_type", "") not in ("header", "footer")
        ]
        title_idx = None
        for i, b in enumerate(ch_blocks_ordered):
            if getattr(b, "block_type", "") != "heading":
                continue
            h_norm = _normalize_whitespace(getattr(b, "source_text", "") or "").lower()
            if h_norm and (h_norm == ch_title_norm or ch_title_norm.startswith(h_norm) or h_norm.startswith(ch_title_norm)):
                title_idx = i
                break
        if title_idx is not None and title_idx > 0:
            preceding = ch_blocks_ordered[:title_idx]
            msg = (
                f"Chapter '{cid}' ({getattr(ch, 'title', '')!r}) has {len(preceding)} block(s) "
                f"before its own heading block '{getattr(ch_blocks_ordered[title_idx], 'block_id', '?')}' "
                f"(first: '{getattr(preceding[0], 'block_id', '?')}', "
                f"{getattr(preceding[0], 'block_type', '?')}): chapter boundary misaligned "
                f"(content of the previous chapter or title fragments assigned to this chapter)."
            )
            chapter_ordering_issues.append(msg)
            issues.append(
                Issue(
                    severity="error",
                    code="chapter_boundary_misaligned",
                    message=msg,
                    block_id=getattr(preceding[0], "block_id", None),
                    chapter_id=cid,
                    details={
                        "heading_block_id": getattr(ch_blocks_ordered[title_idx], "block_id", None),
                        "preceding_block_ids": [getattr(p, "block_id", None) for p in preceding],
                    },
                )
            )

    # Map normalized translated text -> list of blocks for duplicate detection
    trans_text_groups: dict[str, list[Any]] = {}
    max_chapter_rank_seen = -1

    if not blocks:
        scope_label = f"chapter '{chapter_id}'" if chapter_id else "DocumentIR"
        issues.append(
            Issue(
                severity="error",
                code="empty_document",
                message=f"{scope_label} contains zero content blocks.",
                chapter_id=chapter_id,
            )
        )

    for idx, block in enumerate(blocks):
        block_id = getattr(block, "block_id", f"<idx:{idx}>")
        order_index = getattr(block, "order_index", idx)
        block_type = getattr(block, "block_type", "paragraph")
        blk_chapter_id = getattr(block, "chapter_id", None)
        source_page = getattr(block, "source_page", None)
        source_text = getattr(block, "source_text", "") or ""
        translated_text = getattr(block, "translated_text", None)
        t_status = getattr(block, "translation_status", "pending")
        notes = (getattr(block, "notes", None) or "").strip()
        formatting = getattr(block, "formatting", None) or {}
        asset_path = getattr(block, "asset_path", None)

        status_counts[t_status] += 1

        # Phase 4 OCR metadata & manual-review tracking
        is_ocr_block = isinstance(formatting, dict) and bool(formatting.get("is_ocr"))
        blk_ocr_conf: float | None = None
        if is_ocr_block:
            ocr_block_count += 1
            if source_page is not None:
                ocr_pages_from_blocks.add(int(source_page))
            raw_conf = formatting.get("ocr_confidence")
            if isinstance(raw_conf, (int, float)):
                blk_ocr_conf = round(float(raw_conf), 2)
                ocr_conf_values.append(blk_ocr_conf)
            if formatting.get("manual_review_required"):
                reason = str(formatting.get("manual_review_reason") or notes or "ocr_manual_review_required")
                _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, reason)
                if blk_ocr_conf is not None and "low_ocr_confidence" in reason.lower():
                    ocr_low_conf_blocks.append(
                        {
                            "block_id": block_id,
                            "source_page": source_page,
                            "block_type": block_type,
                            "ocr_confidence": blk_ocr_conf,
                            "reason": reason,
                        }
                    )
            elif block_type == "equation" and formatting.get("math_mode") == "image_fallback":
                _add_manual_review(
                    block_id,
                    source_page,
                    block_type,
                    blk_ocr_conf,
                    "scanned_equation_preserved_as_image",
                )
            elif blk_ocr_conf is not None and blk_ocr_conf < 70.0:
                reason = f"low_ocr_confidence ({blk_ocr_conf:.1f}%)"
                _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, reason)
                ocr_low_conf_blocks.append(
                    {
                        "block_id": block_id,
                        "source_page": source_page,
                        "block_type": block_type,
                        "ocr_confidence": blk_ocr_conf,
                        "reason": reason,
                    }
                )

        if _UNREADABLE_MARKER_RE.search(translated_text or "") or _UNREADABLE_MARKER_RE.search(source_text):
            _add_manual_review(
                block_id,
                source_page,
                block_type,
                blk_ocr_conf,
                "unreadable_marker_present",
            )

        if t_status == "needs_review":
            _add_manual_review(
                block_id,
                source_page,
                block_type,
                blk_ocr_conf,
                notes or "status_needs_review",
            )

        # 1. ID & Ordering checks
        if block_id in seen_block_ids:
            msg = f"Duplicate block_id '{block_id}' at position {idx}."
            ordering_issues.append(msg)
            issues.append(
                Issue(
                    severity="error",
                    code="duplicate_block_id",
                    message=msg,
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
        seen_block_ids.add(block_id)

        if order_index in seen_order_indices:
            msg = (
                f"Duplicate order_index {order_index} shared by "
                f"'{seen_order_indices[order_index]}' and '{block_id}'."
            )
            ordering_issues.append(msg)
            issues.append(
                Issue(
                    severity="error",
                    code="duplicate_order_index",
                    message=msg,
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
        else:
            seen_order_indices[order_index] = block_id

        if prev_order is not None and order_index < prev_order:
            msg = f"Block '{block_id}' has order_index {order_index} < previous {prev_order}."
            ordering_issues.append(msg)
            issues.append(
                Issue(
                    severity="error",
                    code="order_index_regression",
                    message=msg,
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
        prev_order = order_index

        if prev_page is not None and source_page is not None and source_page < prev_page:
            msg = f"Block '{block_id}' has source_page {source_page} < previous {prev_page}."
            ordering_issues.append(msg)
            issues.append(
                Issue(
                    severity="warning",
                    code="source_page_regression",
                    message=msg,
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
        if source_page is not None:
            prev_page = source_page

        if chapters and blk_chapter_id is not None:
            if blk_chapter_id not in chapter_ids:
                issues.append(
                    Issue(
                        severity="warning",
                        code="unknown_chapter_id",
                        message=f"Block '{block_id}' references unknown chapter_id '{blk_chapter_id}'.",
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                    )
                )
            elif chapter_id is None:
                rank = chapter_rank[blk_chapter_id]
                if rank < max_chapter_rank_seen:
                    msg = f"Block '{block_id}' jumps back to earlier chapter '{blk_chapter_id}'."
                    chapter_ordering_issues.append(msg)
                    issues.append(
                        Issue(
                            severity="error",
                            code="block_chapter_order_regression",
                            message=msg,
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                        )
                    )
                else:
                    max_chapter_rank_seen = rank

        # 2. Coverage & Status checks
        if t_status in ("pending", "in_progress", "failed"):
            missing_translation_blocks.append(block_id)
            issues.append(
                Issue(
                    severity="error",
                    code=f"block_{t_status}",
                    message=(
                        f"Block '{block_id}' ({block_type}, p.{source_page}) "
                        f"has unprocessed status '{t_status}'."
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                    details={"block_type": block_type, "notes": notes},
                )
            )
            continue

        is_digital_pdf = (
            getattr(doc, "source_format", "") == "pdf"
            and getattr(doc, "pdf_classification", "") == "digital"
        )
        blk_math_status = get_math_status(formatting) if isinstance(formatting, dict) else None
        if block_type == "equation":
            math_status_counts[blk_math_status or "unspecified"] += 1
            if isinstance(formatting, dict) and formatting.get("math_requires_verification") is True:
                math_requires_verification_count += 1
            if blk_math_status == MathStatus.RECONSTRUCTION_FAILED.value:
                fail_reason = str(formatting.get("math_fallback_reason") or "math_reconstruction_failed")
                math_fallback_events.append(
                    {
                        "block_id": block_id,
                        "source_page": source_page,
                        "scope": "display",
                        "math_status": blk_math_status,
                        "math_fallback_reason": fail_reason,
                        "math_requires_verification": True,
                    }
                )
                issues.append(
                    Issue(
                        severity="warning",
                        code="math_reconstruction_failed",
                        message=(
                            f"Equation block '{block_id}' could not be natively reconstructed "
                            f"({fail_reason}); raw source preserved for verification."
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details={
                            "math_status": blk_math_status,
                            "math_fallback_reason": fail_reason,
                            "math_requires_verification": True,
                        },
                    )
                )
                _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, fail_reason)
                if not source_text.strip():
                    issues.append(
                        Issue(
                            severity="error",
                            code="empty_failed_equation",
                            message=f"Equation block '{block_id}' is marked reconstruction_failed with empty source_text.",
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                        )
                    )

        inline_math_items = (
            [im for im in (formatting.get("inline_math") or []) if isinstance(im, dict)]
            if isinstance(formatting, dict)
            else []
        )
        unexplained_inline_crops: list[dict[str, Any]] = []
        for im in inline_math_items:
            im_status = get_math_status(im)
            math_status_counts[im_status or "unspecified"] += 1
            if im.get("math_requires_verification") is True:
                math_requires_verification_count += 1
            tok_label = str(im.get("token") or "<inline_math>")
            if im_status == MathStatus.RECONSTRUCTION_FAILED.value:
                im_reason = str(im.get("math_fallback_reason") or "inline_math_reconstruction_failed")
                math_fallback_events.append(
                    {
                        "block_id": block_id,
                        "source_page": source_page,
                        "token": tok_label,
                        "scope": "inline",
                        "math_status": im_status,
                        "math_fallback_reason": im_reason,
                        "math_requires_verification": True,
                    }
                )
                issues.append(
                    Issue(
                        severity="warning",
                        code="inline_math_reconstruction_failed",
                        message=(
                            f"Inline math {tok_label} in block '{block_id}' failed reconstruction "
                            f"({im_reason}); verification required."
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details={
                            "token": tok_label,
                            "math_status": im_status,
                            "math_fallback_reason": im_reason,
                            "math_requires_verification": True,
                        },
                    )
                )
                _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, im_reason)
            elif im.get("use_image"):
                if is_digital_pdf:
                    if has_explicit_raster_fallback(im, source_page=source_page):
                        im_reason = str(im.get("math_fallback_reason") or "inline_math_raster_crop_fallback")
                        math_fallback_events.append(
                            {
                                "block_id": block_id,
                                "source_page": source_page,
                                "token": tok_label,
                                "scope": "inline",
                                "math_status": MathStatus.RASTER_FALLBACK.value,
                                "math_fallback_reason": im_reason,
                                "math_requires_verification": True,
                            }
                        )
                        issues.append(
                            Issue(
                                severity="warning",
                                code="explicit_inline_math_raster_fallback",
                                message=(
                                    f"Digital PDF block '{block_id}' inline math {tok_label} uses explicit "
                                    f"source-preserving raster fallback ({im_reason})."
                                ),
                                block_id=block_id,
                                source_page=source_page,
                                chapter_id=blk_chapter_id,
                                details={
                                    "token": tok_label,
                                    "math_status": MathStatus.RASTER_FALLBACK.value,
                                    "math_fallback_reason": im_reason,
                                    "math_requires_verification": True,
                                },
                            )
                        )
                        _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, im_reason)
                    else:
                        unexplained_inline_crops.append(im)
                elif im_status == MathStatus.RASTER_FALLBACK.value:
                    im_reason = str(im.get("math_fallback_reason") or "inline_math_raster_crop_fallback")
                    math_fallback_events.append(
                        {
                            "block_id": block_id,
                            "source_page": source_page,
                            "token": tok_label,
                            "scope": "inline",
                            "math_status": im_status,
                            "math_fallback_reason": im_reason,
                            "math_requires_verification": True,
                        }
                    )

        if is_digital_pdf and isinstance(formatting, dict):
            math_mode_pre = formatting.get("math_mode")
            if block_type == "equation" and math_mode_pre == "image_fallback" and not formatting.get("is_ocr"):
                if has_explicit_raster_fallback(formatting, source_page=source_page):
                    fb_reason = str(formatting.get("math_fallback_reason") or "explicit_math_raster_fallback")
                    math_fallback_events.append(
                        {
                            "block_id": block_id,
                            "source_page": source_page,
                            "scope": "display",
                            "math_status": MathStatus.RASTER_FALLBACK.value,
                            "math_fallback_reason": fb_reason,
                            "math_requires_verification": True,
                        }
                    )
                    issues.append(
                        Issue(
                            severity="warning",
                            code="explicit_math_raster_fallback",
                            message=(
                                f"Digital PDF equation block '{block_id}' uses explicit source-preserving "
                                f"raster fallback ({fb_reason}); verification required."
                            ),
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                            details={
                                "math_status": MathStatus.RASTER_FALLBACK.value,
                                "math_fallback_reason": fb_reason,
                                "math_requires_verification": True,
                            },
                        )
                    )
                    _add_manual_review(block_id, source_page, block_type, blk_ocr_conf, fb_reason)
                else:
                    issues.append(
                        Issue(
                            severity="error",
                            code="cropped_equation_image_on_digital_pdf",
                            message=f"Digital PDF equation block '{block_id}' fell back to cropped raster image.",
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                        )
                    )
            elif unexplained_inline_crops:
                issues.append(
                    Issue(
                        severity="error",
                        code="cropped_equation_image_on_digital_pdf",
                        message=f"Digital PDF block '{block_id}' uses cropped inline equation image(s).",
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                    )
                )
        elif (
            block_type == "equation"
            and isinstance(formatting, dict)
            and blk_math_status == MathStatus.RASTER_FALLBACK.value
        ):
            fb_reason = str(formatting.get("math_fallback_reason") or "raster_fallback")
            math_fallback_events.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "scope": "display",
                    "math_status": blk_math_status,
                    "math_fallback_reason": fb_reason,
                    "math_requires_verification": bool(formatting.get("math_requires_verification", True)),
                }
            )

        if t_status == "skipped":
            src_stripped = source_text.strip()
            if block_type == "equation" and isinstance(formatting, dict):
                math_mode_sk = formatting.get("math_mode")
                if math_mode_sk == "typst":
                    typst_equation_blocks += 1
                    if not (formatting.get("math_typst") or src_stripped):
                        issues.append(
                            Issue(
                                severity="error",
                                code="typst_equation_empty",
                                message=f"Equation block '{block_id}' has math_mode='typst' but empty math_typst and source_text.",
                                block_id=block_id,
                                source_page=source_page,
                                chapter_id=blk_chapter_id,
                            )
                        )
                    if (
                        formatting.get("math_fallback_reason")
                        and blk_math_status != MathStatus.RECONSTRUCTION_FAILED.value
                    ):
                        issues.append(
                            Issue(
                                severity="warning",
                                code="equation_math_fallback",
                                message=(
                                    f"Equation block '{block_id}' reported lossy/fallback conversion: "
                                    f"{formatting.get('math_fallback_reason')}"
                                ),
                                block_id=block_id,
                                source_page=source_page,
                                chapter_id=blk_chapter_id,
                            )
                        )
            if block_type in VALID_EXCLUSION_BLOCK_TYPES:
                if not notes:
                    issues.append(
                        Issue(
                            severity="warning",
                            code="skipped_missing_reason",
                            message=(
                                f"Skipped {block_type} block '{block_id}' has no explicit "
                                f"exclusion reason in notes."
                            ),
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                        )
                    )
            else:
                alpha_count = len(_ASCII_LETTER_RE.findall(src_stripped))
                if alpha_count >= 15 and not notes:
                    missing_translation_blocks.append(block_id)
                    issues.append(
                        Issue(
                            severity="error",
                            code="invalid_skip_translatable",
                            message=(
                                f"Translatable {block_type} block '{block_id}' was skipped "
                                f"without a valid exclusion reason."
                            ),
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                            details={"source_preview": src_stripped[:120]},
                        )
                    )
                elif alpha_count >= 25:
                    missing_translation_blocks.append(block_id)
                    issues.append(
                        Issue(
                            severity="error",
                            code="invalid_skip_prose",
                            message=(
                                f"Substantive prose {block_type} block '{block_id}' "
                                f"cannot be skipped (notes: {notes!r})."
                            ),
                            block_id=block_id,
                            source_page=source_page,
                            chapter_id=blk_chapter_id,
                            details={"source_preview": src_stripped[:120], "notes": notes},
                        )
                    )
            continue

        if t_status == "needs_review":
            if source_text.strip() and not (translated_text or "").strip():
                missing_translation_blocks.append(block_id)
                issues.append(
                    Issue(
                        severity="error",
                        code="needs_review_empty",
                        message=(
                            f"Block '{block_id}' is marked 'needs_review' with empty translated_text."
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details={"notes": notes},
                    )
                )
            else:
                issues.append(
                    Issue(
                        severity="warning",
                        code="needs_review",
                        message=(
                            f"Block '{block_id}' ({block_type}, p.{source_page}) "
                            f"requires manual review: {notes or 'no reason specified'}"
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details={"notes": notes},
                    )
                )

        if t_status not in ("translated", "needs_review"):
            missing_translation_blocks.append(block_id)
            issues.append(
                Issue(
                    severity="error",
                    code="unknown_translation_status",
                    message=f"Block '{block_id}' has unknown translation_status '{t_status}'.",
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
            continue

        # 3. Translated text presence check
        trans_stripped = (translated_text or "").strip()
        src_stripped = source_text.strip()
        if src_stripped and not trans_stripped and block_type not in ("image", "figure"):
            missing_translation_blocks.append(block_id)
            issues.append(
                Issue(
                    severity="error",
                    code="empty_translation",
                    message=(
                        f"Block '{block_id}' ({block_type}, p.{source_page}) "
                        f"is marked '{t_status}' but translated_text is empty."
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                )
            )
            continue

        if not trans_stripped:
            continue

        # 4. Leaked ephemeral protection placeholder check + persistent [[IMATH_NNN]] preservation check
        leaked = _LEAKED_PLACEHOLDER_RE.findall(trans_stripped)
        if leaked:
            issues.append(
                Issue(
                    severity="error",
                    code="leaked_placeholder",
                    message=(
                        f"Block '{block_id}' contains unrestored protection placeholder(s): "
                        f"{', '.join(leaked)}"
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                    details={"placeholders": leaked},
                )
            )

        src_imath = Counter(_IMATH_TOKEN_RE.findall(src_stripped))
        if isinstance(formatting, dict) and isinstance(formatting.get("inline_math"), list):
            for entry in formatting["inline_math"]:
                if isinstance(entry, dict) and entry.get("token"):
                    tok = str(entry["token"])
                    if tok not in src_imath and tok in src_stripped:
                        src_imath[tok] += 1
        if src_imath:
            inline_math_tokens_checked += sum(src_imath.values())
            trans_imath = Counter(_IMATH_TOKEN_RE.findall(trans_stripped))
            missing_imath = list((src_imath - trans_imath).elements())
            extra_imath = list((trans_imath - src_imath).elements())
            if missing_imath or extra_imath:
                mismatch_info = {
                    "block_id": block_id,
                    "source_page": source_page,
                    "chapter_id": blk_chapter_id,
                    "missing_tokens": missing_imath,
                    "extra_tokens": extra_imath,
                }
                inline_math_mismatches.append(mismatch_info)
                issues.append(
                    Issue(
                        severity="error",
                        code="inline_math_token_mismatch",
                        message=(
                            f"Block '{block_id}' inline math token(s) altered during translation: "
                            f"missing={missing_imath}, extra={extra_imath}"
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details=mismatch_info,
                    )
                )

        # Table grid / merged cell span bounds sanity check (EPUB/DOCX tables)
        if block_type == "table" and isinstance(formatting, dict):
            t_cells = formatting.get("table_cells")
            t_spans = formatting.get("table_spans")
            if isinstance(t_cells, list) and isinstance(t_spans, list):
                n_rows = len(t_cells)
                n_cols = max((len(r) for r in t_cells if isinstance(r, list)), default=0)
                for sp in t_spans:
                    if not isinstance(sp, dict):
                        continue
                    r0 = int(sp.get("row", 0))
                    c0 = int(sp.get("col", 0))
                    rs = int(sp.get("rowspan", 1))
                    cs = int(sp.get("colspan", 1))
                    if r0 < 0 or c0 < 0 or rs < 1 or cs < 1 or r0 + rs > n_rows or c0 + cs > n_cols:
                        issues.append(
                            Issue(
                                severity="warning",
                                code="table_span_out_of_bounds",
                                message=(
                                    f"Table block '{block_id}' has span ({r0},{c0},rs={rs},cs={cs}) "
                                    f"outside grid {n_rows}x{n_cols}."
                                ),
                                block_id=block_id,
                                source_page=source_page,
                                chapter_id=blk_chapter_id,
                            )
                        )

        # 5. Myanmar Unicode presence & Zawgyi contamination check
        if has_myanmar_unicode(trans_stripped):
            myanmar_unicode_blocks += 1

        zawgyi_findings = detect_zawgyi(trans_stripped)
        if zawgyi_findings:
            zawgyi_contaminated_blocks += 1
            issues.append(
                Issue(
                    severity="error",
                    code="zawgyi_contamination",
                    message=(
                        f"Zawgyi encoding sequence detected in block '{block_id}' (p.{source_page}): "
                        f"{', '.join(f['rule'] for f in zawgyi_findings)}"
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                    details={"findings": zawgyi_findings},
                )
            )

        # 5b. Garbled Myanmar Unicode cluster check (orphan/duplicate/malformed combining marks)
        garbled_findings = detect_garbled_myanmar_sequences(trans_stripped)
        if garbled_findings:
            garbled_sev = (
                "error"
                if any(f["severity"] == "error" for f in garbled_findings) or len(garbled_findings) >= 2
                else "warning"
            )
            issues.append(
                Issue(
                    severity=garbled_sev,
                    code="garbled_myanmar_sequence",
                    message=(
                        f"Malformed Myanmar Unicode cluster(s) detected in block '{block_id}' "
                        f"(p.{source_page}): {', '.join(f['rule'] for f in garbled_findings)}"
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                    details={"findings": garbled_findings},
                )
            )

        # 6. Untranslated English prose check (whole-block + embedded sentence-level segments)
        untrans_severity, untrans_stats = _check_untranslated_prose(block)
        if untrans_severity:
            untranslated_prose_blocks.append(block_id)
            issues.append(
                Issue(
                    severity=untrans_severity,
                    code="untranslated_prose",
                    message=(
                        f"Block '{block_id}' ({block_type}, p.{source_page}) appears untranslated "
                        f"(Myanmar chars: {untrans_stats['translated_myanmar_chars']}, "
                        f"ASCII ratio: {untrans_stats['translated_ascii_ratio']})."
                    ),
                    block_id=block_id,
                    source_page=source_page,
                    chapter_id=blk_chapter_id,
                    details=untrans_stats,
                )
            )
        elif block_type not in ("code", "equation", "citation", "image", "figure", "header", "footer"):
            untrans_segments = detect_untranslated_english_segments(trans_stripped)
            if untrans_segments:
                seg_severity = "warning" if block_type in ("heading", "table") else "error"
                untranslated_prose_blocks.append(block_id)
                issues.append(
                    Issue(
                        severity=seg_severity,
                        code="untranslated_english_segment",
                        message=(
                            f"Block '{block_id}' ({block_type}, p.{source_page}) contains "
                            f"{len(untrans_segments)} untranslated English prose segment(s): "
                            f"{untrans_segments[0]['snippet']!r}"
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details={"segments": untrans_segments},
                    )
                )

        # 7. Collect for duplicate translation check
        norm_trans = _normalize_whitespace(trans_stripped)
        if len(norm_trans) >= 30 and block_type not in ("header", "footer"):
            trans_text_groups.setdefault(norm_trans, []).append(block)

        # 8. Numeric & equation/math token integrity check
        math_mode = formatting.get("math_mode") if isinstance(formatting, dict) else None
        if block_type == "table" and trans_stripped:
            def _count_pipe_rows_cols(md: str) -> tuple[int, int]:
                rows_p: list[list[str]] = []
                for rl in (md or "").splitlines():
                    ln = rl.strip()
                    if not (ln.startswith("|") and ln.endswith("|")):
                        continue
                    cells = [c.strip() for c in ln.strip("|").split("|")]
                    if cells and all(re.match(r"^:?-{2,}:?$", c or "---") for c in cells) and any("-" in c for c in cells):
                        continue
                    rows_p.append(cells)
                return (len(rows_p), max(len(r) for r in rows_p)) if rows_p else (0, 0)

            s_rows = int((formatting or {}).get("source_row_count") or 0) if isinstance(formatting, dict) else 0
            s_cols = int((formatting or {}).get("source_col_count") or 0) if isinstance(formatting, dict) else 0
            if s_rows <= 0 or s_cols <= 0:
                fb_r, fb_c = _count_pipe_rows_cols(src_stripped)
                s_rows = s_rows or fb_r
                s_cols = s_cols or fb_c
            t_rows, t_cols = _count_pipe_rows_cols(trans_stripped)
            if (s_rows >= 2 and t_rows <= 1) or (s_rows > 0 and t_rows < s_rows) or (s_cols >= 2 and t_cols < s_cols):
                issues.append(
                    Issue(
                        severity="error",
                        code="table_rows_missing",
                        message=(
                            f"Table block '{block_id}' translated shape ({t_rows}x{t_cols}) is missing rows or columns "
                            f"compared to source table ({s_rows}x{s_cols})."
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                    )
                )

        if block_type == "equation" and math_mode == "image_fallback":
            if not asset_path:
                issues.append(
                    Issue(
                        severity="error",
                        code="equation_image_missing_asset",
                        message=f"Equation block '{block_id}' has math_mode='image_fallback' but no asset_path.",
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                    )
                )
        elif src_stripped:
            src_nums = _extract_significant_numbers(src_stripped)
            trans_nums = _extract_significant_numbers(trans_stripped)
            missing_nums = list((src_nums - trans_nums).elements())

            src_math = _extract_math_tokens(src_stripped)
            trans_math = _extract_math_tokens(trans_stripped)
            missing_math = list((src_math - trans_math).elements())

            src_refs = _REF_TOKEN_RE.findall(src_stripped)
            missing_ref_nums: list[str] = []
            trans_ascii_digits = trans_stripped.translate(_MYANMAR_DIGIT_TRANS)
            for ref in src_refs:
                ref_num_match = re.search(r"\d+(?:\.\d+)*", ref)
                if ref_num_match and ref_num_match.group(0) not in trans_ascii_digits:
                    missing_ref_nums.append(ref)

            if missing_nums or missing_math or missing_ref_nums:
                mismatch = {
                    "block_id": block_id,
                    "source_page": source_page,
                    "chapter_id": blk_chapter_id,
                    "block_type": block_type,
                    "missing_numbers": missing_nums,
                    "missing_math_tokens": missing_math,
                    "missing_reference_numbers": missing_ref_nums,
                }
                numeric_math_mismatches.append(mismatch)
                issues.append(
                    Issue(
                        severity="warning",
                        code="numeric_math_mismatch",
                        message=(
                            f"Potential numeric/math mismatch in block '{block_id}' (p.{source_page}): "
                            f"missing_numbers={missing_nums}, missing_math={missing_math}, "
                            f"missing_refs={missing_ref_nums}"
                        ),
                        block_id=block_id,
                        source_page=source_page,
                        chapter_id=blk_chapter_id,
                        details=mismatch,
                    )
                )

    # Check duplicate translations across distinct source blocks
    duplicate_translation_groups: list[list[str]] = []
    for norm_trans, group in trans_text_groups.items():
        if len(group) < 2:
            continue
        distinct_sources = {
            _normalize_whitespace(getattr(b, "source_text", "") or "").lower()
            for b in group
        }
        if len(distinct_sources) > 1:
            ids = [getattr(b, "block_id", "?") for b in group]
            duplicate_translation_groups.append(ids)
            issues.append(
                Issue(
                    severity="error",
                    code="duplicate_translation",
                    message=(
                        f"Identical translated_text duplicated across distinct source blocks: "
                        f"{', '.join(ids)}"
                    ),
                    block_id=ids[0],
                    chapter_id=getattr(group[0], "chapter_id", None),
                    details={"block_ids": ids, "translation_preview": norm_trans[:120]},
                )
            )

    # Check overall Myanmar Unicode presence when scope has translatable prose
    prose_blocks = [
        b
        for b in blocks
        if getattr(b, "block_type", "") in TRANSLATABLE_PROSE_TYPES
        and len(_ASCII_LETTER_RE.findall(getattr(b, "source_text", "") or "")) >= 25
    ]
    if prose_blocks and myanmar_unicode_blocks == 0:
        issues.append(
            Issue(
                severity="error",
                code="no_myanmar_unicode_output",
                message=(
                    f"Scope has {len(prose_blocks)} translatable prose block(s) "
                    f"but zero blocks contain Myanmar Unicode (U+1000-U+109F)."
                ),
                chapter_id=chapter_id,
            )
        )

    # Check translated_title for Zawgyi (full-doc mode)
    if chapter_id is None:
        translated_title = getattr(doc, "translated_title", None)
        if translated_title:
            title_zawgyi = detect_zawgyi(translated_title)
            if title_zawgyi:
                zawgyi_contaminated_blocks += 1
                issues.append(
                    Issue(
                        severity="error",
                        code="zawgyi_contamination_title",
                        message="Zawgyi encoding detected in document translated_title.",
                        details={"findings": title_zawgyi},
                    )
                )

    # Compute per-chapter completion & validation summary
    total_chapters = len(chapters)
    completed_chapters = 0
    chapter_results: dict[str, dict[str, Any]] = {}
    if chapters:
        blocks_by_chapter: dict[str, list[Any]] = {}
        for b in blocks:
            cid = getattr(b, "chapter_id", None)
            if cid is not None:
                blocks_by_chapter.setdefault(cid, []).append(b)
        issues_by_chapter: dict[str, list[Issue]] = {}
        for iss in issues:
            if iss.chapter_id is not None:
                issues_by_chapter.setdefault(iss.chapter_id, []).append(iss)

        for ch in chapters:
            cid = getattr(ch, "chapter_id", "")
            ch_blocks = blocks_by_chapter.get(cid, [])
            ch_issues = issues_by_chapter.get(cid, [])
            ch_errors = [i for i in ch_issues if i.severity == "error"]
            ch_warnings = [i for i in ch_issues if i.severity == "warning"]
            ch_counts = Counter(getattr(b, "translation_status", "pending") for b in ch_blocks)
            unprocessed = ch_counts["pending"] + ch_counts["in_progress"] + ch_counts["failed"]
            all_blocks_done = len(ch_blocks) > 0 and unprocessed == 0

            if all_blocks_done and not ch_errors:
                completed_chapters += 1
            elif not ch_blocks and getattr(ch, "status", "pending") in ("translated", "skipped"):
                completed_chapters += 1

            if ch_errors or unprocessed > 0:
                ch_val_status = "failed"
            elif ch_warnings:
                ch_val_status = "warning"
            else:
                ch_val_status = "passed"

            chapter_results[cid] = {
                "chapter_id": cid,
                "title": getattr(ch, "title", ""),
                "translated_title": getattr(ch, "translated_title", None),
                "total_blocks": len(ch_blocks),
                "translated_blocks": ch_counts["translated"],
                "skipped_blocks": ch_counts["skipped"],
                "failed_blocks": ch_counts["failed"],
                "pending_blocks": ch_counts["pending"] + ch_counts["in_progress"],
                "needs_review_blocks": ch_counts["needs_review"],
                "errors": len(ch_errors),
                "warnings": len(ch_warnings),
                "completeness_status": ch_val_status,
            }

    translated_count = status_counts["translated"]
    skipped_count = status_counts["skipped"]
    failed_count = status_counts["failed"]
    pending_count = status_counts["pending"]
    in_progress_count = status_counts["in_progress"]
    needs_review_count = status_counts["needs_review"]
    completed_blocks = translated_count + skipped_count

    # Finalize OCR page coverage & enforce unprocessed OCR safety invariant
    ocr_pages_processed = sorted(set(ocr_pages_processed) | ocr_pages_from_blocks)
    if chapter_id is not None and chapters:
        ch_starts = [getattr(c, "start_page", None) for c in chapters if getattr(c, "start_page", None) is not None]
        ch_ends = [getattr(c, "end_page", None) for c in chapters if getattr(c, "end_page", None) is not None]
        if ch_starts and ch_ends:
            lo, hi = min(ch_starts), max(ch_ends)
            ocr_dependent_pages = [p for p in ocr_dependent_pages if lo <= p <= hi]
            ocr_pages_processed = [p for p in ocr_pages_processed if lo <= p <= hi]
            ocr_pages_unprocessed_meta = [p for p in ocr_pages_unprocessed_meta if lo <= p <= hi]

    ocr_pages_unprocessed = sorted(
        set(ocr_pages_unprocessed_meta) | (set(ocr_dependent_pages) - set(ocr_pages_processed))
    )
    if ocr_pages_unprocessed:
        issues.append(
            Issue(
                severity="error",
                code="unprocessed_ocr_pages",
                message=(
                    f"{len(ocr_pages_unprocessed)} OCR-dependent page(s) were NOT processed: "
                    f"{ocr_pages_unprocessed}. Full completion cannot be claimed."
                ),
                chapter_id=chapter_id,
                details={"ocr_pages_unprocessed": ocr_pages_unprocessed},
            )
        )

    ocr_confidence_summary: dict[str, Any] = {
        "ocr_block_count": ocr_block_count,
        "mean": round(sum(ocr_conf_values) / len(ocr_conf_values), 2) if ocr_conf_values else None,
        "min": round(min(ocr_conf_values), 2) if ocr_conf_values else None,
        "low_confidence_blocks": ocr_low_conf_blocks,
    }
    manual_review_items = sorted(
        manual_review_map.values(),
        key=lambda item: (item["source_page"] or 0, item["block_id"]),
    )

    errors = [i.to_dict() for i in issues if i.severity == "error"]
    warnings = [i.to_dict() for i in issues if i.severity == "warning"]

    if errors:
        status = "failed"
    elif warnings:
        status = "warning"
    else:
        status = "passed"

    full_completion = (
        len(blocks) > 0
        and pending_count == 0
        and in_progress_count == 0
        and failed_count == 0
        and len(missing_translation_blocks) == 0
        and len(ocr_pages_unprocessed) == 0
        and status != "failed"
    )

    return CompletenessReport(
        status=status,
        scope_chapter_id=chapter_id,
        total_blocks=len(blocks),
        translated_blocks=translated_count,
        skipped_blocks=skipped_count,
        failed_blocks=failed_count,
        pending_blocks=pending_count,
        in_progress_blocks=in_progress_count,
        needs_review_blocks=needs_review_count,
        completed_blocks=completed_blocks,
        total_chapters=total_chapters,
        completed_chapters=completed_chapters,
        full_completion=full_completion,
        myanmar_unicode_blocks=myanmar_unicode_blocks,
        zawgyi_contaminated_blocks=zawgyi_contaminated_blocks,
        missing_translation_blocks=missing_translation_blocks,
        duplicate_translation_groups=duplicate_translation_groups,
        untranslated_prose_blocks=untranslated_prose_blocks,
        ordering_issues=ordering_issues,
        chapter_ordering_issues=chapter_ordering_issues,
        chapter_results=chapter_results,
        inline_math_tokens_checked=inline_math_tokens_checked,
        inline_math_mismatches=inline_math_mismatches,
        typst_equation_blocks=typst_equation_blocks,
        ocr_dependent_pages=ocr_dependent_pages,
        ocr_pages_processed=ocr_pages_processed,
        ocr_pages_unprocessed=ocr_pages_unprocessed,
        ocr_confidence_summary=ocr_confidence_summary,
        manual_review_items=manual_review_items,
        numeric_math_mismatches=numeric_math_mismatches,
        errors=errors,
        warnings=warnings,
        math_status_summary={
            "counts": math_status_counts,
            "requires_verification_count": math_requires_verification_count,
            "fallback_events": math_fallback_events,
            "semantic_verification_performed": False,
        },
    )


def validate_translation_notes(
    notes: Sequence[Mapping[str, Any]],
    blocks: Sequence[Any],
) -> dict[str, Any]:
    """Validate structured Translation Notes against scoped DocumentIR blocks and Unicode rules."""
    block_ids = {str(getattr(b, "block_id", "") or "") for b in blocks}
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    active_notes = 0

    for raw in notes:
        item = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw)
        nid = str(item.get("note_id") or "")
        bid = str(item.get("block_id") or "")
        cat = str(item.get("category") or "")
        status = str(item.get("status") or "open").strip().lower()
        origin = str(item.get("origin") or "")
        note_mm = str(item.get("note_burmese") or "").strip()
        src_ex = str(item.get("source_excerpt") or "").strip()

        if status != "dismissed":
            active_notes += 1

        if not bid or bid not in block_ids:
            errors.append(
                {
                    "severity": "error",
                    "code": "invalid_note_block_ref",
                    "note_id": nid,
                    "block_id": bid,
                    "message": f"Translation note {nid or '<unknown>'} references missing block_id {bid!r}.",
                }
            )
        if cat not in NOTE_CATEGORIES_MVP:
            errors.append(
                {
                    "severity": "error",
                    "code": "invalid_note_category",
                    "note_id": nid,
                    "block_id": bid,
                    "message": f"Translation note {nid} has unsupported MVP category {cat!r}.",
                }
            )
        if status != "dismissed" and not note_mm:
            errors.append(
                {
                    "severity": "error",
                    "code": "empty_note_burmese",
                    "note_id": nid,
                    "block_id": bid,
                    "message": f"Translation note {nid} (block {bid}) has empty note_burmese.",
                }
            )
        elif note_mm and detect_zawgyi(note_mm):
            errors.append(
                {
                    "severity": "error",
                    "code": "note_zawgyi_contaminated",
                    "note_id": nid,
                    "block_id": bid,
                    "message": f"Translation note {nid} (block {bid}) contains Zawgyi encoding.",
                }
            )
        if status != "dismissed" and origin == "model_suspected" and not src_ex:
            errors.append(
                {
                    "severity": "error",
                    "code": "missing_model_note_excerpt",
                    "note_id": nid,
                    "block_id": bid,
                    "message": f"Unconfirmed model note {nid} (block {bid}) is missing source_excerpt.",
                }
            )

    status_out = "failed" if errors else ("warning" if warnings else "passed")
    return {
        "status": status_out,
        "total_notes": len(notes),
        "active_notes": active_notes,
        "errors": errors,
        "warnings": warnings,
    }

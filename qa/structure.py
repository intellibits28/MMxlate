"""Technical, numeric, equation, unit, citation, table, reference, and heading QA."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from engine.ir import MATH_STATUSES, DocumentIR, MathStatus, get_math_status

_MYANMAR_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

_NON_PROSE_TYPES: frozenset[str] = frozenset({"image", "figure", "code", "equation", "header", "footer"})
_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+")
_IMATH_TOKEN_RE = re.compile(r"\[\[IMATH_\d{3,}\]\]")

# Significant numbers: decimals, percentages, years, multi-digit integers, scientific notation
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d{2,}(?:\.\d+)?|\d+%)"
    r"(?![A-Za-z0-9_])"
)
# General normalized number extractor (including single digits) for matching target text
_ALL_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])"
)

# Mathematical & Greek Unicode symbols to check for preservation in translated prose
_MATH_SYMBOL_RE = re.compile(
    r"[±×÷≤≥≠≈≡∞∑∏∫∂∇√∈∉⊂⊃∪∩→←↔⇒⇔∀∃αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ]"
)

# Scientific/engineering units attached to a numeric value
_UNIT_RE = re.compile(
    r"(?<![A-Za-z])\d+(?:\.\d+)?\s*"
    r"(kHz|MHz|GHz|Hz|m/s²|m/s\^2|m/s|km/h|km|cm|mm|kg|mg|ms|µs|μs|ns|dB|°C|°F|mV|kV|mA|kW|MW|GB|MB|KB|TB|DPI|dpi|fps|%)"
    r"(?![A-Za-z0-9/])"
)
# Single-letter case-sensitive SI units (V, A, W, K) strictly when followed by whitespace/punctuation
_SINGLE_CHAR_UNIT_RE = re.compile(
    r"(?<![A-Za-z])\d+(?:\.\d+)?\s*(V|A|W|K)(?=[\s.,;:!?)\]]|$)"
)

# Unit equivalent regexes acceptable in Burmese translations
_UNIT_EQUIV_RE: dict[str, re.Pattern[str]] = {
    "%": re.compile(r"%|ရာခိုင်နှုန်း"),
    "°c": re.compile(r"°\s*C|ဒီဂရီ\s*စင်တီဂရိတ်|စင်တီဂရိတ်", re.IGNORECASE),
    "°f": re.compile(r"°\s*F|ဖာရင်ဟိုက်", re.IGNORECASE),
    "km": re.compile(r"\bkm\b|ကီလိုမီတာ", re.IGNORECASE),
    "kg": re.compile(r"\bkg\b|ကီလိုဂရမ်", re.IGNORECASE),
    "cm": re.compile(r"\bcm\b|စင်တီမီတာ", re.IGNORECASE),
    "mm": re.compile(r"\bmm\b|မီလီမီတာ", re.IGNORECASE),
    "ms": re.compile(r"\bms\b|မီလီစက္ကန့်", re.IGNORECASE),
    "hz": re.compile(r"\bHz\b|ဟတ်ဇ်", re.IGNORECASE),
    "khz": re.compile(r"\bkHz\b|ကီလိုဟတ်ဇ်", re.IGNORECASE),
    "mhz": re.compile(r"\bMHz\b|မီဂါဟတ်ဇ်", re.IGNORECASE),
    "ghz": re.compile(r"\bGHz\b|ဂီဂါဟတ်ဇ်", re.IGNORECASE),
    "m/s": re.compile(r"m/s|မီတာ/စက္ကန့်", re.IGNORECASE),
    "m/s²": re.compile(r"m/s[²2]|m/s\^2", re.IGNORECASE),
    "m/s^2": re.compile(r"m/s[²2]|m/s\^2", re.IGNORECASE),
}

# Citations: [1], [1, 2], [1-3], (Author, 2020), (Author et al., 2021)
_BRACKET_CITE_RE = re.compile(r"\[\s*(\d+(?:\s*[,–\-]\s*\d+)*)\s*\]")
_AUTHOR_YEAR_CITE_RE = re.compile(
    r"\(([A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\-]+))?),\s*((?:19|20)\d{2}[a-z]?)\)"
)

# Cross-references: Figure N, Table N, Eq. (N)
_FIG_REF_RE = re.compile(r"\b(?:Figures?|Figs?\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_TBL_REF_RE = re.compile(r"\b(?:Tables?|Tabs?\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_EQ_REF_RE = re.compile(r"\b(?:Equations?|Eqs?\.)\s*\(?\s*(\d+(?:\.\d+)?[a-z]?)\s*\)?", re.IGNORECASE)

# General equation & symbol corruption detectors (PDF / EPUB / DOCX)
_CMEX_LEAK_RE = re.compile(r"(?<![A-Za-z])[PQ]n\s*(?:i\b|\()|(?<![A-Za-z])[PQ]n\b(?=\s*[a-zA-Z0-9_(])")
_GARBLED_PARTIAL_RE = re.compile(
    r"(?<![A-Za-z])d[xyz][xyz]{2}\b"  # e.g. dyxy, dzxy
    r"|(?<![A-Za-z])du\d+\s*\([^)]{1,20}\)\s*[∂d][a-z]\s*="  # e.g. du2(x,u1) ∂x=0
    r"|∂(?=\s*(?:$|[=+\-*/),.;]))"  # dangling partial symbol without numerator/variable
)
_SRC_PARTIAL_FRAC_RE = re.compile(
    r"(?:\\frac\s*\{\s*\\partial\s*([A-Za-z0-9_]+)\s*\}\s*\{\s*\\partial\s*([A-Za-z0-9_]+)\s*\}"
    r"|∂\s*([A-Za-z0-9_]+)\s*/\s*∂\s*([A-Za-z0-9_]+))"
)
_DUP_MATH_ARTIFACT_RE = re.compile(
    r"\]\s*,\s*1\]"  # duplicated augmented-vector tail `, 1]`
    r"|max\s*\(\s*0\s*,\s*max\s*\(\s*0\s*,"  # duplicated nested max(0, max(0,
    r"|\b([a-zA-Z])\s+\1\b(?!\s*\^\s*(?:T|\\top|⊤))(?=\s*(?:[=+\-*/^]|သည်|ကို))"  # doubled math var e.g. `w.x+b b သည်`
)
_TYPST_MAT_RE = re.compile(r"\bmat\s*\(")


def _split_top_level_typst(text: str, sep: str) -> list[str]:
    """Split a Typst math expression on `sep` at bracket depth 0, ignoring quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_str:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf or parts:
        parts.append("".join(buf).strip())
    return parts


def _check_typst_matrix_structure(math_typst: str) -> list[str]:
    """Validate Typst `mat(...)` expressions have balanced parens and uniform row column counts."""
    errs: list[str] = []
    if not math_typst or not _TYPST_MAT_RE.search(math_typst):
        return errs

    for m in _TYPST_MAT_RE.finditer(math_typst):
        start = m.end()
        depth = 1
        in_str = False
        escaped = False
        idx = start
        while idx < len(math_typst) and depth > 0:
            ch = math_typst[idx]
            if escaped:
                escaped = False
            elif in_str:
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            idx += 1
        if depth != 0:
            errs.append("Unbalanced parentheses in Typst mat(...) expression")
            continue
        inner = math_typst[start : idx - 1].strip()
        if not inner:
            errs.append("Empty Typst mat() expression")
            continue
        # Strip optional named params like `delim: "[",` at start
        inner = re.sub(r"^(?:\s*[a-zA-Z_]+\s*:\s*[^\s,;][^,;]*,\s*)+", "", inner)
        rows = _split_top_level_typst(inner, ";")
        row_cols = [len(_split_top_level_typst(r, ",")) for r in rows if r]
        if len(set(row_cols)) > 1:
            errs.append(f"Corrupted matrix/Jacobian row alignment in Typst mat(...): column counts {row_cols}")
    return errs


def _check_typst_math_fidelity(math_typst: str) -> list[tuple[str, str]]:
    """Run structural Typst math checks (paired delimiters, fractions, scripts, matrix rows).

    Note: Structural checks do NOT perform semantic equivalence verification against source PDFs.
    """
    issues_found: list[tuple[str, str]] = []
    if not math_typst or not math_typst.strip():
        return issues_found

    expr = math_typst
    n = len(expr)

    def _next_non_ws(start_idx: int) -> int:
        j = start_idx
        while j < n and expr[j].isspace():
            j += 1
        return j

    def _prev_non_ws(start_idx: int) -> int:
        j = start_idx
        while j >= 0 and expr[j].isspace():
            j -= 1
        return j

    # Track unquoted, unescaped character spans
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    unquoted_indices: set[int] = set()
    in_str = False
    escaped = False
    delim_error_emitted = False

    for idx, ch in enumerate(expr):
        if escaped:
            escaped = False
            continue
        if in_str:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_str = True
            continue

        unquoted_indices.add(idx)
        if ch in ("(", "[", "{"):
            stack.append((ch, idx))
        elif ch in (")", "]", "}"):
            expected_open = pairs[ch]
            if not stack:
                if not delim_error_emitted:
                    issues_found.append(
                        ("unbalanced_math_delimiters", f"Unmatched closing delimiter {ch!r} in Typst math")
                    )
                    delim_error_emitted = True
                continue
            top_ch, top_pos = stack[-1]
            if top_ch == expected_open:
                stack.pop()
            elif (top_ch == "[" and ch == ")") or (top_ch == "(" and ch == "]"):
                # Allow half-open mathematical intervals `[a, b)` or `(a, b]`
                inner = expr[top_pos + 1 : idx]
                if "," in inner:
                    stack.pop()
                elif not delim_error_emitted:
                    issues_found.append(
                        (
                            "unbalanced_math_delimiters",
                            f"Mismatched delimiter {top_ch!r} closed by {ch!r} in Typst math",
                        )
                    )
                    delim_error_emitted = True
                    stack.pop()
            elif not delim_error_emitted:
                issues_found.append(
                    (
                        "unbalanced_math_delimiters",
                        f"Mismatched delimiter {top_ch!r} closed by {ch!r} in Typst math",
                    )
                )
                delim_error_emitted = True
                stack.pop()

    if not delim_error_emitted and (in_str or stack):
        if in_str:
            issues_found.append(("unbalanced_math_delimiters", "Unterminated string literal in Typst math"))
        else:
            unclosed = "".join(c for c, _ in stack)
            issues_found.append(
                ("unbalanced_math_delimiters", f"Unclosed math delimiter(s) {unclosed!r} in Typst math")
            )

    # Check frac(num, den) non-empty numerator & denominator
    for m in re.finditer(r"(?<![A-Za-z0-9_])frac\s*\(", expr):
        if m.start() not in unquoted_indices:
            continue
        open_idx = m.end() - 1
        depth = 1
        idx = open_idx + 1
        frac_in_str = False
        frac_esc = False
        while idx < n and depth > 0:
            c = expr[idx]
            if frac_esc:
                frac_esc = False
            elif frac_in_str:
                if c == "\\":
                    frac_esc = True
                elif c == '"':
                    frac_in_str = False
            elif c == "\\":
                frac_esc = True
            elif c == '"':
                frac_in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            idx += 1
        if depth == 0:
            inner = expr[open_idx + 1 : idx - 1]
            args = _split_top_level_typst(inner, ",")
            if len(args) < 2:
                issues_found.append(("empty_math_fraction", "Typst frac(...) missing numerator or denominator"))
            else:
                num_clean = args[0].strip()
                den_clean = args[1].strip()
                if num_clean in ("", "()") or den_clean in ("", "()"):
                    issues_found.append(
                        ("empty_math_fraction", f"Typst frac({args[0]!r}, {args[1]!r}) has empty numerator or denominator")
                    )

    # Check infix '/' fractions & '^' / '_' scripts on unquoted/unescaped characters
    frac_slash_reported = False
    script_reported = False
    for idx in sorted(unquoted_indices):
        ch = expr[idx]
        if ch == "/" and not frac_slash_reported:
            prev_i = _prev_non_ws(idx - 1)
            next_i = _next_non_ws(idx + 1)
            bad_prev = prev_i < 0 or expr[prev_i] in ("(", "[", "{", ",", ";", "=", "+", "-", "/")
            bad_next = next_i >= n or expr[next_i] in (")", "]", "}", ",", ";", "=", "/")
            if bad_prev or bad_next:
                issues_found.append(("empty_math_fraction", "Infix math fraction '/' missing numerator or denominator"))
                frac_slash_reported = True
        elif ch in ("^", "_") and not script_reported:
            prev_i = _prev_non_ws(idx - 1)
            next_i = _next_non_ws(idx + 1)
            bad_prev = prev_i < 0 or expr[prev_i] in ("(", "[", "{", ",", ";", "=", "+", "-", "/")
            bad_next = next_i >= n or expr[next_i] in (")", "]", "}", ",", ";", "^", "_", "=")
            empty_group = (
                next_i + 1 < n
                and (
                    (expr[next_i] == "(" and expr[_next_non_ws(next_i + 1)] == ")")
                    or (expr[next_i] == '"' and expr[next_i + 1] == '"')
                )
            )
            if bad_prev or bad_next or empty_group:
                issues_found.append(
                    ("incomplete_math_script", f"Incomplete superscript/subscript operator {ch!r} in Typst math")
                )
                script_reported = True

    for merr in _check_typst_matrix_structure(expr):
        issues_found.append(("corrupted_matrix_structure", merr))

    return issues_found


def _check_math_sanity(
    block_id: str,
    source_page: Any,
    source_text: str,
    translated_text: str,
    formatting: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run general math/symbol corruption sanity checks across PDF, EPUB, and DOCX blocks."""
    found: list[dict[str, Any]] = []
    combined_target = translated_text or source_text or ""

    # 1. Raw TeX CMEX summation/product leaks (e.g. `Pn i`, `Qn i`)
    if _CMEX_LEAK_RE.search(combined_target):
        found.append(
            {
                "block_id": block_id,
                "source_page": source_page,
                "code": "cmex_symbol_leak",
                "severity": "warning",
                "message": f"Possible raw TeX CMEX summation/product leak (`Pn`/`Qn`) in block {block_id}",
            }
        )

    # 2. Garbled partial derivative fragments (e.g. `dyxy`, `du2(x,u1) ∂x=0`, dangling `∂`)
    if _GARBLED_PARTIAL_RE.search(combined_target):
        found.append(
            {
                "block_id": block_id,
                "source_page": source_page,
                "code": "garbled_partial_derivative",
                "severity": "warning",
                "message": f"Possible garbled partial derivative fragment in block {block_id}",
            }
        )

    # 3. Missing denominator in derivative/update formulas
    if source_text and translated_text:
        tr_no_tokens = re.sub(r"\[\[(?:I?MATH|CODE)_\d+\]\]", " ", translated_text)
        for m in _SRC_PARTIAL_FRAC_RE.finditer(source_text):
            num = m.group(1) or m.group(3)
            den = m.group(2) or m.group(4)
            if num and den:
                has_num_partial = bool(re.search(rf"∂\s*{re.escape(num)}\b", tr_no_tokens))
                has_den_partial = bool(re.search(rf"(?:/\s*∂\s*{re.escape(den)}|∂\s*{re.escape(den)})\b", tr_no_tokens))
                if has_num_partial and not has_den_partial:
                    found.append(
                        {
                            "block_id": block_id,
                            "source_page": source_page,
                            "code": "missing_derivative_denominator",
                            "severity": "error",
                            "message": (
                                f"Derivative denominator ∂{den} appears missing after ∂{num} in block {block_id}"
                            ),
                        }
                    )

    # 4. Operator mismatch (⊗ vs ⊘, \otimes vs \oslash, times.circle vs slash.circle)
    src_oslash_raw = ("⊘" in source_text) or (r"\oslash" in source_text)
    src_otimes_raw = ("⊗" in source_text) or (r"\otimes" in source_text)
    fmt_math_parts = [str(formatting.get("math_typst") or "")]
    for im in formatting.get("inline_math") or []:
        if isinstance(im, dict):
            fmt_math_parts.append(str(im.get("typst") or ""))
            fmt_math_parts.append(str(im.get("fallback_text") or ""))
    fmt_math_blob = " ".join(fmt_math_parts)
    fmt_has_oslash = any(tok in fmt_math_blob for tok in ("⊘", r"\oslash", "slash.circle", "slash.o"))
    fmt_has_otimes = any(tok in fmt_math_blob for tok in ("⊗", r"\otimes", "times.circle", "times.o"))

    op_mismatch_emitted = False
    if src_oslash_raw and not src_otimes_raw and fmt_has_otimes and not fmt_has_oslash:
        op_mismatch_emitted = True
        found.append(
            {
                "block_id": block_id,
                "source_page": source_page,
                "code": "math_operator_mismatch",
                "severity": "error",
                "message": f"Operator mismatch in block {block_id}: source has ⊘ (\\oslash) but Typst/inline math has ⊗ (\\otimes / times.circle)",
            }
        )
    elif src_otimes_raw and not src_oslash_raw and fmt_has_oslash and not fmt_has_otimes:
        op_mismatch_emitted = True
        found.append(
            {
                "block_id": block_id,
                "source_page": source_page,
                "code": "math_operator_mismatch",
                "severity": "error",
                "message": f"Operator mismatch in block {block_id}: source has ⊗ (\\otimes) but Typst/inline math has ⊘ (\\oslash / slash.circle)",
            }
        )

    if translated_text and not op_mismatch_emitted:
        ref_has_oslash = src_oslash_raw or fmt_has_oslash
        ref_has_otimes = src_otimes_raw or fmt_has_otimes
        tr_has_oslash = any(tok in translated_text for tok in ("⊘", r"\oslash", "slash.circle", "slash.o"))
        tr_has_otimes = any(tok in translated_text for tok in ("⊗", r"\otimes", "times.circle", "times.o"))
        if ref_has_oslash and not ref_has_otimes and tr_has_otimes and not tr_has_oslash:
            found.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "code": "math_operator_mismatch",
                    "severity": "error",
                    "message": f"Operator mismatch in block {block_id}: source has ⊘ (\\oslash) but translation has ⊗ (\\otimes)",
                }
            )
        elif ref_has_otimes and not ref_has_oslash and tr_has_oslash and not tr_has_otimes:
            found.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "code": "math_operator_mismatch",
                    "severity": "error",
                    "message": f"Operator mismatch in block {block_id}: source has ⊗ (\\otimes) but translation has ⊘ (\\oslash)",
                }
            )

    # 5. Duplicated accent/token artifacts (`] , 1]`, `max(0, max(0,`, `b b`)
    if _DUP_MATH_ARTIFACT_RE.search(combined_target):
        found.append(
            {
                "block_id": block_id,
                "source_page": source_page,
                "code": "duplicated_math_token_artifact",
                "severity": "warning",
                "message": f"Duplicated mathematical token/accent artifact detected in block {block_id}",
            }
        )

    # 6. Corrupted matrix/Jacobian structure in Typst math
    math_typst_candidates: list[str] = []
    if formatting.get("math_typst"):
        math_typst_candidates.append(str(formatting["math_typst"]))
    for im in formatting.get("inline_math") or []:
        if isinstance(im, dict) and im.get("typst") and not im.get("use_image"):
            math_typst_candidates.append(str(im["typst"]))
    for mt in math_typst_candidates:
        if "\u20d7" in mt:
            found.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "code": "raw_combining_arrow_in_math",
                    "severity": "warning",
                    "message": f"Raw combining vector arrow U+20D7 remains in Typst math for block {block_id}",
                }
            )
        if re.search(r"cases\([^)]*&\s*(?!quad\b)[A-Za-z0-9\"(]", mt):
            found.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "code": "unspaced_cases_condition",
                    "severity": "warning",
                    "message": f"Piecewise cases(...) lacks spacing after '&' in block {block_id}",
                }
            )
        for code, msg in _check_typst_math_fidelity(mt):
            found.append(
                {
                    "block_id": block_id,
                    "source_page": source_page,
                    "code": code,
                    "severity": "error",
                    "message": f"{msg} in block {block_id}",
                }
            )

    return found


def normalize_digits(text: str) -> str:
    """Normalize Myanmar Unicode digits (၀–၉) to ASCII (0–9)."""
    return (text or "").translate(_MYANMAR_DIGIT_TRANS)


def _strip_urls_and_tokens(text: str) -> str:
    cleaned = _URL_RE.sub(" ", text or "")
    cleaned = _IMATH_TOKEN_RE.sub(" ", cleaned)
    return cleaned


_LATEX_THOUSANDS_SPACE_RE = re.compile(r"(?<=\d),\s+(?=\d{3}(?:,\s*\d{3})*(?!\d))")


def _collapse_thousands_comma_space(text: str) -> str:
    """Collapse LaTeX math-mode comma-space thousands separators (e.g. '128, 000' -> '128,000')."""
    return _LATEX_THOUSANDS_SPACE_RE.sub(",", text or "")


def _norm_num_token(raw: str) -> str:
    s = raw.rstrip("%").replace(",", "").strip()
    if "." in s and "e" not in s.lower():
        try:
            # Keep exact value while normalizing trailing zeros only if pure decimal
            return f"{float(s):g}"
        except ValueError:
            return s
    return s.lstrip("0") or "0" if s.isdigit() else s


def _extract_units(text: str) -> list[str]:
    clean = _strip_urls_and_tokens(text)
    found: list[str] = []
    for m in _UNIT_RE.finditer(clean):
        u = m.group(1)
        if u not in found:
            found.append(u)
    for m in _SINGLE_CHAR_UNIT_RE.finditer(clean):
        u = m.group(1)
        if u not in found:
            found.append(u)
    return found


def _unit_present_in_translation(translated_norm: str, unit: str) -> bool:
    u_low = unit.lower()
    if u_low in _UNIT_EQUIV_RE:
        return bool(_UNIT_EQUIV_RE[u_low].search(translated_norm))
    if len(unit) == 1:
        # Single-letter SI unit like V, A, W, K
        return bool(re.search(rf"(?<![A-Za-z]){re.escape(unit)}(?![A-Za-z])", translated_norm))
    return bool(re.search(re.escape(unit), translated_norm, re.IGNORECASE))


def _check_table_block(block: Any) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    fmt = block.formatting or {}
    table_cells = fmt.get("table_cells")
    table_spans = fmt.get("table_spans") or []
    math_cell_assets = fmt.get("math_cell_assets")

    num_rows = 0
    num_cols = 0

    if table_cells is not None:
        if not isinstance(table_cells, list) or not table_cells:
            issues.append(
                {
                    "block_id": block.block_id,
                    "source_page": block.source_page,
                    "code": "empty_table_cells",
                    "severity": "error",
                    "message": f"Table block {block.block_id} has empty table_cells",
                }
            )
        else:
            row_lens = [len(r) if isinstance(r, list) else -1 for r in table_cells]
            num_rows = len(table_cells)
            num_cols = max(row_lens) if row_lens else 0
            if num_cols <= 0 or any(rl != num_cols for rl in row_lens):
                issues.append(
                    {
                        "block_id": block.block_id,
                        "source_page": block.source_page,
                        "code": "ragged_table_cells",
                        "severity": "warning",
                        "message": f"Table block {block.block_id} has non-rectangular table_cells (row widths={row_lens})",
                    }
                )
    else:
        # Fallback: verify Markdown pipe table text is non-empty
        lines = [ln for ln in (block.source_text or "").splitlines() if "|" in ln]
        if not lines:
            issues.append(
                {
                    "block_id": block.block_id,
                    "source_page": block.source_page,
                    "code": "empty_table_text",
                    "severity": "error",
                    "message": f"Table block {block.block_id} has neither table_cells nor pipe-formatted rows",
                }
            )

    # Validate merged cell spans are in bounds and non-overlapping
    if table_spans and num_rows > 0 and num_cols > 0:
        covered: dict[tuple[int, int], tuple[int, int]] = {}
        for sp in table_spans:
            if not isinstance(sp, dict):
                continue
            r = int(sp.get("row", -1))
            c = int(sp.get("col", -1))
            cs = int(sp.get("colspan", 1))
            rs = int(sp.get("rowspan", 1))
            if r < 0 or c < 0 or cs < 1 or rs < 1 or (r + rs) > num_rows or (c + cs) > num_cols:
                issues.append(
                    {
                        "block_id": block.block_id,
                        "source_page": block.source_page,
                        "code": "invalid_table_span",
                        "severity": "error",
                        "message": (
                            f"Table block {block.block_id} has out-of-bounds span "
                            f"(row={r}, col={c}, colspan={cs}, rowspan={rs}) for {num_rows}x{num_cols} table"
                        ),
                    }
                )
                continue
            overlap_found = False
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    if (rr, cc) in covered:
                        overlap_found = True
                    else:
                        covered[(rr, cc)] = (r, c)
            if overlap_found:
                issues.append(
                    {
                        "block_id": block.block_id,
                        "source_page": block.source_page,
                        "code": "overlapping_table_span",
                        "severity": "error",
                        "message": (
                            f"Table block {block.block_id} has overlapping merged cell span at ({r}, {c})"
                        ),
                    }
                )

    # Validate optional math_cell_assets paths exist on disk
    if math_cell_assets:
        asset_paths: list[str] = []
        if isinstance(math_cell_assets, dict):
            for v in math_cell_assets.values():
                if isinstance(v, str):
                    asset_paths.append(v)
                elif isinstance(v, dict) and isinstance(v.get("asset_path"), str):
                    asset_paths.append(v["asset_path"])
        elif isinstance(math_cell_assets, list):
            for item in math_cell_assets:
                if isinstance(item, str):
                    asset_paths.append(item)
                elif isinstance(item, dict) and isinstance(item.get("asset_path"), str):
                    asset_paths.append(item["asset_path"])

        for ap in asset_paths:
            p = Path(ap)
            if not p.exists() or p.stat().st_size == 0:
                issues.append(
                    {
                        "block_id": block.block_id,
                        "source_page": block.source_page,
                        "code": "missing_table_math_asset",
                        "severity": "error",
                        "message": f"Table block {block.block_id} references missing math_cell_asset: {ap}",
                    }
                )

    return issues


_OUTLINE_SELF_TITLES: frozenset[str] = frozenset(
    {"မာတိကာ", "မာတိကာ (contents)", "contents", "table of contents"}
)
_OUTLINE_NUM_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:\s|$)")


def check_pdf_toc_and_outline(pdf_path: str | Path) -> dict[str, Any]:
    """Verify rendered PDF has a single Typst #outline TOC, accurate outline pagination, and consistent L2-L1 indent."""
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "outline_entries": 0,
        "toc_title_body_pages": [],
        "pagination_mismatches": [],
        "outline_indent_delta_pt": None,
    }
    pdf_file = Path(pdf_path)
    if not pdf_file.exists() or not pdf_file.is_file():
        return {"status": "passed", "issues": issues, "details": details}

    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        return {"status": "passed", "issues": issues, "details": details}

    doc = fitz.open(str(pdf_file))
    try:
        toc = doc.get_toc() or []
        details["outline_entries"] = len(toc)

        # 1. Outline must not list the TOC itself as a heading/chapter entry
        self_entries = [
            title for _lvl, title, _pg in toc
            if re.sub(r"\s+", " ", (title or "")).strip().lower() in _OUTLINE_SELF_TITLES
        ]
        if self_entries:
            issues.append(
                {
                    "severity": "error",
                    "code": "outline_contains_toc_itself",
                    "block_id": None,
                    "message": (
                        f"PDF outline lists TOC title itself {self_entries}; "
                        "printed Contents section must be omitted from Typst body."
                    ),
                }
            )

        # 2. Exactly one TOC body section (Typst #outline title)
        toc_body_pages: list[int] = []
        heading_num_pages: dict[str, int] = {}
        heading_line_pages: list[tuple[int, str]] = []
        for pno in range(1, len(doc) + 1):
            page = doc[pno - 1]
            text = page.get_text("text") or ""
            has_toc_title = bool(re.search(r"(?m)^မာတိကာ(?:\s*\(Contents\))?(?:\s|$)", text))
            if has_toc_title:
                toc_body_pages.append(pno)
            pdict = page.get_text("dict") or {}
            seen_toc_hdr = False
            for blk in pdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    line_txt = "".join(str(sp.get("text", "")) for sp in spans).strip()
                    if not line_txt:
                        continue
                    if has_toc_title and not seen_toc_hdr:
                        if line_txt.startswith("မာတိကာ"):
                            seen_toc_hdr = True
                        # Skip cover-banner title lines above the TOC heading on the TOC page
                        continue
                    first_sp = next((sp for sp in spans if str(sp.get("text", "")).strip()), spans[0])
                    sz = float(first_sp.get("size", 0.0) or 0.0)
                    orig = first_sp.get("origin")
                    x0 = float(orig[0]) if (orig and len(orig) >= 2) else float(first_sp.get("bbox", [0])[0])
                    if sz >= 11.4 and 48.0 <= x0 <= 78.0:
                        heading_line_pages.append((pno, line_txt))
                        for sp in spans:
                            sp_txt = str(sp.get("text", "")).strip()
                            sp_sz = float(sp.get("size", 0.0) or 0.0)
                            sp_orig = sp.get("origin")
                            sp_x0 = float(sp_orig[0]) if (sp_orig and len(sp_orig) >= 2) else float(sp.get("bbox", [0])[0])
                            m_num = _OUTLINE_NUM_PREFIX_RE.match(sp_txt)
                            if m_num and sp_sz >= 11.4 and 48.0 <= sp_x0 <= 78.0:
                                heading_num_pages.setdefault(m_num.group(1), pno)
                                break

        details["toc_title_body_pages"] = toc_body_pages
        if len(toc_body_pages) > 1:
            issues.append(
                {
                    "severity": "error",
                    "code": "duplicate_toc_body",
                    "block_id": None,
                    "message": (
                        f"Duplicate TOC sections detected on pages {toc_body_pages}; "
                        "expected only Typst #outline as single-source TOC."
                    ),
                }
            )

        # 3b. Verify rendered TOC outline lines do not truncate mid-parenthetical
        if len(doc) >= 1:
            p1_txt = doc[0].get_text("text") or ""
            in_toc_section = False
            for raw_ln in p1_txt.splitlines():
                ln_s = raw_ln.strip()
                if not ln_s:
                    continue
                if ln_s.startswith("မာတိကာ"):
                    in_toc_section = True
                    continue
                if in_toc_section:
                    if re.fullmatch(r"\d+\s*/\s*\d+", ln_s):
                        break
                    if ln_s.count("(") != ln_s.count(")"):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "toc_entry_truncated_paren",
                                "block_id": None,
                                "message": f"TOC outline entry line has unmatched parenthesis: {ln_s!r}",
                            }
                        )

        # 3. Outline page numbers must match translated heading pages in PDF
        mismatches: list[dict[str, Any]] = []
        for _lvl, title, outline_pg in toc:
            t_clean = re.sub(r"\s+", " ", (title or "")).strip()
            if not t_clean or t_clean.lower() in _OUTLINE_SELF_TITLES:
                continue
            m_num = _OUTLINE_NUM_PREFIX_RE.match(t_clean)
            matched_pg: int | None = None
            if m_num:
                matched_pg = heading_num_pages.get(m_num.group(1))
            if matched_pg is None:
                prefix = t_clean[:14].lower()
                # Prefer an exact/prefix heading match on the outline target page itself
                if any(
                    h_pg == outline_pg and (h_line.lower().startswith(prefix) or prefix in h_line.lower())
                    for h_pg, h_line in heading_line_pages
                ):
                    matched_pg = outline_pg
                else:
                    for h_pg, h_line in heading_line_pages:
                        if h_line.lower().startswith(prefix) or prefix in h_line.lower():
                            matched_pg = h_pg
                            break
            if matched_pg is not None and matched_pg != outline_pg:
                mismatches.append(
                    {"title": t_clean, "outline_page": outline_pg, "heading_page": matched_pg}
                )
        details["pagination_mismatches"] = mismatches
        if mismatches:
            issues.append(
                {
                    "severity": "error",
                    "code": "outline_pagination_mismatch",
                    "block_id": None,
                    "message": (
                        f"Outline page numbers disagree with translated heading pages for "
                        f"{len(mismatches)} entry/entries: {mismatches[:5]}"
                    ),
                }
            )

        # 4. Consistent L2 - L1 indent delta on outline page
        outline_pg_num = toc_body_pages[0] if toc_body_pages else (1 if len(doc) >= 1 else None)
        if outline_pg_num is not None:
            opage = doc[outline_pg_num - 1]
            l1_x: list[float] = []
            l2_x: list[float] = []
            for blk in (opage.get_text("dict") or {}).get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for sp in line.get("spans", []):
                        st = str(sp.get("text", "")).strip()
                        if not re.fullmatch(r"\d+(?:\.\d+)*", st):
                            continue
                        sz = float(sp.get("size", 0.0) or 0.0)
                        orig = sp.get("origin")
                        x0 = float(orig[0]) if (orig and len(orig) >= 2) else float(sp.get("bbox", [0])[0])
                        if not (8.5 <= sz <= 12.2 and 48.0 <= x0 <= 95.0):
                            continue
                        if "." not in st:
                            l1_x.append(x0)
                        elif st.count(".") == 1:
                            l2_x.append(x0)
            if l1_x and l2_x:
                l1_med = sorted(l1_x)[len(l1_x) // 2]
                l2_med = sorted(l2_x)[len(l2_x) // 2]
                delta = round(l2_med - l1_med, 2)
                l1_spread = max(abs(x - l1_med) for x in l1_x)
                l2_spread = max(abs(x - l2_med) for x in l2_x)
                details["outline_indent_delta_pt"] = delta
                if delta <= 2.0 or l1_spread > 2.0 or l2_spread > 2.0:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "outline_indent_delta",
                            "block_id": None,
                            "message": (
                                f"Inconsistent TOC outline indentation: L2-L1 delta={delta}pt, "
                                f"spreads=({l1_spread:.2f}, {l2_spread:.2f})."
                            ),
                        }
                    )
                elif abs(delta - 12.6) > 2.5:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "outline_indent_delta",
                            "block_id": None,
                            "message": f"Outline L2-L1 indent delta is {delta}pt (expected ~12.6pt).",
                        }
                    )
    finally:
        doc.close()

    status = "failed" if any(i["severity"] == "error" for i in issues) else (
        "warning" if issues else "passed"
    )
    return {"status": status, "issues": issues, "details": details}


def check_structure(
    ir: DocumentIR,
    *,
    chapter_id: str | None = None,
    translation_notes: Sequence[Mapping[str, Any]] | None = None,
    output_pdf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run technical, numeric, equation, unit, citation, table, reference, and heading QA checks.

    Returns
    -------
    dict with keys:
      status, numbers_checked, numeric_mismatches, equations_checked, equation_issues,
      units_checked, unit_mismatches, citations_checked, citation_mismatches,
      tables_checked, table_issues, figure_refs_checked, figure_ref_issues,
      heading_hierarchy_issues, issues
    """
    scoped_blocks = [
        b for b in ir.blocks if (chapter_id is None or b.chapter_id == chapter_id)
    ]
    source_error_block_ids: set[str] = set()
    for raw_note in translation_notes or []:
        n_dict = raw_note.to_dict() if hasattr(raw_note, "to_dict") else dict(raw_note)
        if (str(n_dict.get("status") or "open")).strip().lower() == "dismissed":
            continue
        if n_dict.get("category") == "possible_source_error" and n_dict.get("block_id"):
            source_error_block_ids.add(str(n_dict["block_id"]))

    numbers_checked = 0
    numeric_mismatches: list[dict[str, Any]] = []
    equations_checked = 0
    equation_issues: list[dict[str, Any]] = []
    units_checked = 0
    unit_mismatches: list[dict[str, Any]] = []
    citations_checked = 0
    citation_mismatches: list[dict[str, Any]] = []
    tables_checked = 0
    table_issues: list[dict[str, Any]] = []
    figure_refs_checked = 0
    figure_ref_issues: list[dict[str, Any]] = []
    heading_hierarchy_issues: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    math_status_counts: dict[str, int] = {
        **{status_name: 0 for status_name in sorted(MATH_STATUSES)},
        "unspecified": 0,
    }
    requires_verification_count = 0
    fallback_events: list[dict[str, Any]] = []

    def _add_issue(severity: str, code: str, block_id: str | None, message: str) -> None:
        issues.append(
            {
                "severity": severity,
                "code": code,
                "block_id": block_id,
                "message": message,
            }
        )

    # 1. Chapter order monotonicity check (full-book scope)
    if chapter_id is None and ir.chapters:
        prev_order: int | None = None
        for ch in ir.chapters:
            if prev_order is not None and ch.order_index < prev_order:
                msg = (
                    f"Chapter {ch.chapter_id} has non-monotonic order_index "
                    f"{ch.order_index} < previous {prev_order}"
                )
                entry = {
                    "block_id": None,
                    "source_page": ch.start_page,
                    "code": "non_monotonic_chapter_order",
                    "severity": "error",
                    "message": msg,
                }
                heading_hierarchy_issues.append(entry)
                _add_issue("error", "non_monotonic_chapter_order", None, msg)
            prev_order = ch.order_index

    for blk in scoped_blocks:
        btype = (blk.block_type or "").lower()
        fmt = blk.formatting or {}
        src_text = blk.source_text or ""
        tr_text = blk.translated_text or ""
        is_translated = (blk.translation_status or "").lower() == "translated" and bool(tr_text.strip())

        # 2. Equation block & math status accounting
        for im in fmt.get("inline_math") or []:
            if isinstance(im, dict):
                im_status = get_math_status(im)
                math_status_counts[im_status or "unspecified"] += 1
                if im.get("math_requires_verification") is True:
                    requires_verification_count += 1
                if im_status in (MathStatus.RASTER_FALLBACK.value, MathStatus.RECONSTRUCTION_FAILED.value):
                    fallback_events.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "token": im.get("token"),
                            "scope": "inline",
                            "math_status": im_status,
                            "math_fallback_reason": im.get("math_fallback_reason"),
                            "math_requires_verification": bool(im.get("math_requires_verification", True)),
                        }
                    )

        if btype == "equation":
            equations_checked += 1
            blk_math_status = get_math_status(fmt)
            math_status_counts[blk_math_status or "unspecified"] += 1
            if fmt.get("math_requires_verification") is True:
                requires_verification_count += 1
            if blk_math_status in (MathStatus.RASTER_FALLBACK.value, MathStatus.RECONSTRUCTION_FAILED.value):
                fallback_events.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "scope": "display",
                        "math_status": blk_math_status,
                        "math_fallback_reason": fmt.get("math_fallback_reason"),
                        "math_requires_verification": bool(fmt.get("math_requires_verification", True)),
                    }
                )
            math_mode = str(fmt.get("math_mode") or "display").lower()
            if math_mode == "image_fallback":
                ap = Path(blk.asset_path) if blk.asset_path else None
                if ap is None or not ap.exists() or ap.stat().st_size == 0:
                    msg = f"Equation block {blk.block_id} (image_fallback) missing asset file: {blk.asset_path!r}"
                    equation_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "missing_equation_image",
                            "severity": "error",
                            "message": msg,
                        }
                    )
                    _add_issue("error", "missing_equation_image", blk.block_id, msg)
            elif math_mode == "typst":
                if not str(fmt.get("math_typst") or "").strip() and not src_text.strip():
                    msg = f"Equation block {blk.block_id} (math_mode=typst) has empty math_typst and source_text"
                    equation_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "empty_typst_equation",
                            "severity": "error",
                            "message": msg,
                        }
                    )
                    _add_issue("error", "empty_typst_equation", blk.block_id, msg)
            else:
                if not src_text.strip():
                    msg = f"Equation block {blk.block_id} has empty source_text"
                    equation_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "empty_equation",
                            "severity": "error",
                            "message": msg,
                        }
                    )
                    _add_issue("error", "empty_equation", blk.block_id, msg)

            # Check Typst matrix/Jacobian structure & symbol sanity on non-image_fallback equations
            if math_mode != "image_fallback":
                for mi in _check_math_sanity(blk.block_id, blk.source_page, src_text, "", fmt):
                    equation_issues.append(mi)
                    _add_issue(mi["severity"], mi["code"], mi["block_id"], mi["message"])
            continue

        # 3. Figure / image asset integrity
        if btype in {"figure", "image"}:
            # Skip OLE placeholder blocks explicitly flagged without preview image
            if fmt.get("ole_object") and not blk.asset_path:
                continue
            ap = Path(blk.asset_path) if blk.asset_path else None
            if ap is None or not ap.exists() or ap.stat().st_size == 0:
                msg = f"{btype.title()} block {blk.block_id} missing or empty asset_path: {blk.asset_path!r}"
                figure_ref_issues.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "code": "missing_figure_asset",
                        "severity": "error",
                        "message": msg,
                    }
                )
                _add_issue("error", "missing_figure_asset", blk.block_id, msg)
            continue

        # 4. Table structure integrity
        if btype == "table":
            tables_checked += 1
            t_issues = _check_table_block(blk)
            for ti in t_issues:
                table_issues.append(ti)
                _add_issue(ti["severity"], ti["code"], ti["block_id"], ti["message"])

        # 5. Heading hierarchy check
        if btype == "heading":
            if not src_text.strip():
                msg = f"Heading block {blk.block_id} has empty source_text"
                heading_hierarchy_issues.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "code": "empty_heading",
                        "severity": "error",
                        "message": msg,
                    }
                )
                _add_issue("error", "empty_heading", blk.block_id, msg)
            if "heading_level" in fmt and fmt["heading_level"] is not None:
                try:
                    lvl = int(fmt["heading_level"])
                    if lvl < 1 or lvl > 6:
                        raise ValueError("out of range")
                except (ValueError, TypeError):
                    msg = f"Heading block {blk.block_id} has invalid heading_level: {fmt['heading_level']!r}"
                    heading_hierarchy_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "invalid_heading_level",
                            "severity": "warning",
                            "message": msg,
                        }
                    )
                    _add_issue("warning", "invalid_heading_level", blk.block_id, msg)

        # Inline math raster crop asset integrity for non-skipped blocks
        if (blk.translation_status or "").lower() != "skipped":
            for im in fmt.get("inline_math") or []:
                if isinstance(im, dict) and im.get("use_image"):
                    im_ap_raw = im.get("asset_path")
                    im_ap = Path(im_ap_raw) if im_ap_raw else None
                    if im_ap is None or not im_ap.exists() or im_ap.stat().st_size == 0:
                        tok_label = im.get("token") or "<inline_math>"
                        msg = (
                            f"Inline math crop {tok_label} in block {blk.block_id} "
                            f"has missing or empty asset_path: {im_ap_raw!r}"
                        )
                        equation_issues.append(
                            {
                                "block_id": blk.block_id,
                                "source_page": blk.source_page,
                                "code": "missing_inline_math_asset",
                                "severity": "error",
                                "message": msg,
                            }
                        )
                        _add_issue("error", "missing_inline_math_asset", blk.block_id, msg)

        # Remaining checks apply to translated prose/list/table/caption/footnote/heading blocks
        if btype in _NON_PROSE_TYPES or not is_translated:
            continue

        src_clean = _strip_urls_and_tokens(src_text)
        tr_norm = normalize_digits(_strip_urls_and_tokens(tr_text))

        # 6. Inline [[IMATH_NNN]] token & Unicode math symbol preservation
        src_imath_tokens = _IMATH_TOKEN_RE.findall(src_text)
        if src_imath_tokens:
            equations_checked += len(src_imath_tokens)
            for tok in src_imath_tokens:
                if tr_text.count(tok) != src_text.count(tok):
                    msg = (
                        f"Inline math token {tok} count mismatch in block {blk.block_id} "
                        f"(source={src_text.count(tok)}, translated={tr_text.count(tok)})"
                    )
                    equation_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "missing_inline_math_token",
                            "severity": "error",
                            "message": msg,
                        }
                    )
                    _add_issue("error", "missing_inline_math_token", blk.block_id, msg)

        src_math_syms = set(_MATH_SYMBOL_RE.findall(src_clean))
        if src_math_syms:
            equations_checked += 1
            missing_syms = sorted(sym for sym in src_math_syms if sym not in tr_text)
            if missing_syms:
                msg = f"Math/Greek symbol(s) {missing_syms} missing in translated block {blk.block_id}"
                equation_issues.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "code": "missing_math_symbol",
                        "severity": "warning",
                        "message": msg,
                    }
                )
                _add_issue("warning", "missing_math_symbol", blk.block_id, msg)

        # 6b. General equation & symbol corruption sanity checks on translated blocks
        sanity_issues = _check_math_sanity(blk.block_id, blk.source_page, src_text, tr_text, fmt)
        if not (src_imath_tokens or src_math_syms) and (
            sanity_issues or fmt.get("math_typst") or fmt.get("inline_math")
        ):
            equations_checked += 1
        for mi in sanity_issues:
            equation_issues.append(mi)
            _add_issue(mi["severity"], mi["code"], mi["block_id"], mi["message"])

        # 7. Numeric parity (with Myanmar digit normalization ၀–၉ -> 0–9 & LaTeX thousands comma-space collapse)
        src_num_text = _collapse_thousands_comma_space(src_clean)
        tr_num_text = _collapse_thousands_comma_space(tr_norm)
        src_nums = [_norm_num_token(m.group(1)) for m in _NUMBER_RE.finditer(src_num_text)]
        if src_nums:
            numbers_checked += len(src_nums)
            tr_nums = Counter(_norm_num_token(m.group(1)) for m in _ALL_NUMBER_RE.finditer(tr_num_text))
            src_counter = Counter(src_nums)
            missing_nums: list[str] = []
            for num, cnt in src_counter.items():
                if tr_nums.get(num, 0) < cnt:
                    missing_nums.append(num)
            if missing_nums:
                sev = "error" if len(missing_nums) >= 3 else "warning"
                msg = f"Numeric value(s) {missing_nums} from source missing in translated block {blk.block_id}"
                numeric_mismatches.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "missing_numbers": missing_nums,
                        "extra_numbers": [],
                        "message": msg,
                    }
                )
                _add_issue(sev, "numeric_mismatch", blk.block_id, msg)

        if blk.block_id in source_error_block_ids:
            strict_src_nums = Counter(
                _norm_num_token(m.group(1)) for m in _ALL_NUMBER_RE.finditer(src_num_text)
            )
            strict_tr_nums = Counter(
                _norm_num_token(m.group(1)) for m in _ALL_NUMBER_RE.finditer(tr_num_text)
            )
            mut_missing = [n for n, c in strict_src_nums.items() if strict_tr_nums.get(n, 0) < c]
            mut_extra = [n for n, c in strict_tr_nums.items() if strict_src_nums.get(n, 0) < c]
            if mut_missing or mut_extra:
                msg = (
                    f"Block {blk.block_id} carries a possible_source_error note; "
                    f"suspected error must be translated literally rather than silently altered "
                    f"(missing={mut_missing}, extra={mut_extra})."
                )
                numeric_mismatches.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "missing_numbers": mut_missing,
                        "extra_numbers": mut_extra,
                        "message": msg,
                    }
                )
                _add_issue("error", "possible_silent_mutation", blk.block_id, msg)

        # 8. Scientific/engineering unit parity
        src_units = _extract_units(src_text)
        if src_units:
            units_checked += len(src_units)
            missing_units = [u for u in src_units if not _unit_present_in_translation(tr_norm, u)]
            if missing_units:
                msg = f"Unit(s) {missing_units} missing in translated block {blk.block_id}"
                unit_mismatches.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "missing_units": missing_units,
                        "message": msg,
                    }
                )
                _add_issue("warning", "missing_unit", blk.block_id, msg)

        # 9. Citation marker parity ([1], [1, 2], (Author, 2020))
        missing_cites: list[str] = []
        for m in _BRACKET_CITE_RE.finditer(src_clean):
            # Ignore leading footnote ID `[1]` on footnote blocks where translation may use `1.` or `[၁]`
            if btype == "footnote" and m.start() == 0:
                continue
            citations_checked += 1
            cite_nums = re.findall(r"\d+", m.group(1))
            if not all(re.search(rf"(?<!\d){re.escape(cn)}(?!\d)", tr_norm) for cn in cite_nums):
                missing_cites.append(m.group(0))
        for m in _AUTHOR_YEAR_CITE_RE.finditer(src_clean):
            citations_checked += 1
            year = m.group(2)
            if year not in tr_norm:
                missing_cites.append(m.group(0))
        if missing_cites:
            msg = f"Citation(s) {missing_cites} missing in translated block {blk.block_id}"
            citation_mismatches.append(
                {
                    "block_id": blk.block_id,
                    "source_page": blk.source_page,
                    "missing_citations": missing_cites,
                    "message": msg,
                }
            )
            _add_issue("warning", "missing_citation", blk.block_id, msg)

        # 10. Figure / Table / Equation cross-reference parity
        for ref_kind, ref_re in (
            ("Figure", _FIG_REF_RE),
            ("Table", _TBL_REF_RE),
            ("Equation", _EQ_REF_RE),
        ):
            for m in ref_re.finditer(src_clean):
                figure_refs_checked += 1
                ref_num = m.group(1)
                if not re.search(rf"(?<!\d){re.escape(ref_num)}(?!\d)", tr_norm):
                    msg = (
                        f"Cross-reference {m.group(0)!r} ({ref_kind} {ref_num}) "
                        f"missing number in translated block {blk.block_id}"
                    )
                    figure_ref_issues.append(
                        {
                            "block_id": blk.block_id,
                            "source_page": blk.source_page,
                            "code": "missing_cross_reference",
                            "severity": "warning",
                            "message": msg,
                        }
                    )
                    _add_issue("warning", "missing_cross_reference", blk.block_id, msg)

    toc_outline_check: dict[str, Any] | None = None
    if output_pdf_path is not None and str(output_pdf_path).lower().endswith(".pdf"):
        toc_outline_check = check_pdf_toc_and_outline(output_pdf_path)
        for ti in toc_outline_check.get("issues", []):
            _add_issue(ti["severity"], ti["code"], ti.get("block_id"), ti["message"])

    has_error = any(i["severity"] == "error" for i in issues)
    has_warning = any(i["severity"] == "warning" for i in issues)
    status = "failed" if has_error else ("warning" if has_warning else "passed")
    structural_math_codes = frozenset(
        {
            "unbalanced_math_delimiters",
            "empty_math_fraction",
            "incomplete_math_script",
            "corrupted_matrix_structure",
        }
    )
    structural_math_issue_count = sum(
        1 for ei in equation_issues if ei.get("code") in structural_math_codes
    )

    return {
        "status": status,
        "numbers_checked": numbers_checked,
        "numeric_mismatches": numeric_mismatches,
        "equations_checked": equations_checked,
        "equation_issues": equation_issues,
        "units_checked": units_checked,
        "unit_mismatches": unit_mismatches,
        "citations_checked": citations_checked,
        "citation_mismatches": citation_mismatches,
        "tables_checked": tables_checked,
        "table_issues": table_issues,
        "figure_refs_checked": figure_refs_checked,
        "figure_ref_issues": figure_ref_issues,
        "heading_hierarchy_issues": heading_hierarchy_issues,
        "toc_outline_check": toc_outline_check,
        "math_fidelity_summary": {
            "structural_checks_passed": structural_math_issue_count == 0,
            "structural_issue_count": structural_math_issue_count,
            "semantic_verification_performed": False,
            "verification_note": (
                "Structural math QA checks Typst delimiters, fractions, scripts, and matrix dimensions only; "
                "semantic equivalence to source PDF equations requires explicit verification."
            ),
            "math_status_counts": math_status_counts,
            "requires_verification_count": requires_verification_count,
            "fallback_events": fallback_events,
        },
        "issues": issues,
    }

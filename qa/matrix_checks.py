"""qa/matrix_checks.py — NEW module (v3, 2026-12-03).

Corrected checks for the Matrix Calculus Burmese translation. These checks
exist because the earlier text-only QA (see
``~/workspace/translation-qa/matrix-calculus-qa.md``) was partly wrong, and
the corrections were verified visually against rendered pages:

1. Tables / math are PRESENT in the PDF as raster images — they are not
   lost content. Text-only QA cannot see them. So the completeness checks
   here verify that the v3 PDF contains the §8.2 table and §8.5 formulas as
   REAL TEXT (native Typst ``#table`` / ``#math``), and separately inventory
   the remaining math-image strips instead of claiming content is missing.
2. The "typos" ကဲကဲကုလပ် / ချဲ့ချဲ့ချဲ့ထွင်ခြင်း are bold-heading
   text-extraction artefacts — they do NOT occur in the DB or the generated
   .typ. The terminology checks therefore read SOURCE text (the SQLite DB's
   ``translated_text`` and the glossary), never extracted PDF text.
3. The TOC duplication is real: the printed Contents page (DB blocks
   blk_0010–blk_0020, ch_000) was rendered as body text. The single-TOC
   check verifies the outline has no မာတိကာ entry, the body contains the
   outline title exactly once, outline page numbers match the actual heading
   pages, and the L2 indent delta on the outline page is 12.6pt (±1.0).

All checks are pagination-tolerant: heading pages are found by scanning the
PDF being checked, never by hard-coded v2 page numbers.

Wired into ``scripts/validate_output.py`` as a fifth QA section
(``_run_matrix_qa``), following the same ImportError-fallback pattern as the
other four modules. Every check returns a dict with ``status`` in
``passed`` / ``warning`` / ``failed`` plus ``issues`` / ``details``.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

__all__ = [
    "check_single_toc",
    "check_tables_and_math",
    "check_source_terminology",
    "check_ocr_guardrail",
    "check_qpdf",
    "run_all",
]

# The Burmese full stop (U+104B) renders as "‖" in Noto Serif/Sans Myanmar —
# it is NOT a defect. Do not flag "‖" in extracted text; see the v3 report.
_BURMESE_FULL_STOP = "\u104b"

# Known extraction artefacts (bold-heading doubling) — check ONLY in source
# text (DB / .typ), never in extracted PDF text, where they appear spuriously.
_ARTIFACT_REPEATS = ("ကဲကဲ", "ချဲ့ချဲ့ချဲ့", "ချဲ့ချဲ့")

# Non-canonical variants. Canonical: Summary -> အကျဉ်းချုပ်,
# Notation -> သင်္ကေတများ (see config/glossary.json, v3 entries).
_FORBIDDEN_IN_HEADINGS = ("အနှစ်ချုပ်", "သင်္ကေတအသုံးအနှုန်းများ")

# Headings are rendered as TWO spans: the number alone ("8.2", x0 62.4) and
# the title text (" ဗက်တာများပေါ်", x0 86.3). So a number token may end the
# span — do not require trailing whitespace in the same span.
_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:\s|$)")
_ZERO_WIDTH_RE = re.compile(r"[\u2060\u200b\u200c\u200d\ufeff]")


def _strip_zero_width(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", text or "")


def _find_heading_page_by_text(doc: fitz.Document, prefix: str) -> int | None:
    """First page where `prefix` starts a real heading span.

    Heading spans are >= 11.5pt at x0 ~62.4. This excludes outline entries
    (10.5pt) and body text, so an unnumbered outline entry (e.g. the
    Translation Notes appendix) is matched to its chapter heading, not to
    its listing on the outline page.
    """
    for pno in range(len(doc)):
        page = doc[pno]
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = (span.get("text") or "").strip()
                    if not text or not text.startswith(prefix):
                        continue
                    size = float(span.get("size", 0))
                    x0 = float(span.get("origin", (0, 0))[0])
                    if size >= 11.5 and 58.0 <= x0 <= 68.0:
                        return pno + 1
    return None


def _heading_pages(doc: fitz.Document) -> dict[str, int]:
    """Map section-number token -> page number (1-based) for real headings.

    Burmese headings wrap mid-word, so match by the leading number token,
    a heading font size (>= 11.5pt: L1 16pt, L2 13.5pt, L3 11.5pt) and the
    heading x-position (~62.4pt). Returns the first page each number appears
    on as a heading.
    """
    pages: dict[str, int] = {}
    for pno in range(len(doc)):
        page = doc[pno]
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = (span.get("text") or "").strip()
                    if not text:
                        continue
                    m = _NUMBER_RE.match(text)
                    if not m:
                        continue
                    size = float(span.get("size", 0))
                    x0 = float(span.get("origin", (0, 0))[0])
                    if size >= 11.5 and 58.0 <= x0 <= 68.0:
                        pages.setdefault(m.group(1), pno + 1)
    return pages


def _page_text(doc: fitz.Document, pno: int) -> str:
    return doc[pno - 1].get_text("text") if 1 <= pno <= len(doc) else ""


def _section_text(
    doc: fitz.Document, start_page: int, end_page: int, end_number: str
) -> str:
    """Text of a section: whole pages start..end-1 plus end_page clipped
    above the end heading (content of the section can spill onto the page
    where the next heading starts, e.g. the §8.2 table sits on the same page
    as the §8.3 heading)."""
    parts = [_page_text(doc, p) for p in range(start_page, end_page)]
    page = doc[end_page - 1]
    clip_y = None
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = (span.get("text") or "").strip()
                if text == end_number and float(span.get("size", 0)) >= 11.5:
                    clip_y = float(span.get("origin", (0, 0))[1])
                    break
    if clip_y is not None:
        parts.append(page.get_text("text", clip=fitz.Rect(0, 0, page.rect.width, clip_y)))
    else:
        parts.append(_page_text(doc, end_page))
    return "".join(parts)


def check_single_toc(pdf_path: str | Path) -> dict[str, Any]:
    """One TOC only: the Typst #outline, with correct pagination + indent."""
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    doc = fitz.open(str(pdf_path))
    try:
        toc = doc.get_toc()  # [level, title, page]
        details["outline_entries"] = len(toc)
        details["outline"] = [(lvl, title, pg) for lvl, title, pg in toc]

        # (a) The outline must not list the TOC itself as a chapter.
        toc_self = [t for _, t, _ in toc if t.strip() == "မာတိကာ"]
        if toc_self:
            issues.append({
                "severity": "error",
                "code": "outline_contains_toc_itself",
                "message": "PDF outline lists 'မာတိကာ' as an entry — the printed Contents page is still rendering as a heading.",
            })

        # (b) The outline title must appear exactly once as body text:
        # the #outline title on the first page. A second occurrence is the
        # printed Contents page translated as body text.
        title_pages = []
        for pno in range(1, len(doc) + 1):
            text = _page_text(doc, pno)
            # Count standalone heading occurrences, not outline entries.
            if re.search(r"(?m)^မာတိကာ(\s|\(|$)", text):
                title_pages.append(pno)
        details["toc_title_body_pages"] = title_pages
        if len(title_pages) != 1:
            issues.append({
                "severity": "error",
                "code": "duplicate_toc_body",
                "message": f"Outline title 'မာတိကာ' appears as body text on {len(title_pages)} page(s) {title_pages}; expected exactly 1 (the #outline title).",
            })

        # (c) Outline page numbers must equal the actual heading pages.
        headings = _heading_pages(doc)
        details["heading_pages"] = headings
        mismatches = []
        for _lvl, title, pg in toc:
            m = _NUMBER_RE.match(title.strip())
            if m:
                actual = headings.get(m.group(1))
                if actual is not None and actual != pg:
                    mismatches.append({"title": title, "outline_page": pg, "heading_page": actual})
            else:
                # Unnumbered entry (e.g. Translation Notes appendix): find
                # its heading span (not the outline-page listing of it).
                # The "မာတိကာ" entry itself is skipped here — it is already
                # flagged by the outline_contains_toc_itself error above.
                if title.strip() == "မာတိကာ":
                    continue
                found = _find_heading_page_by_text(doc, title.strip()[:12])
                if found is not None and found != pg:
                    mismatches.append({"title": title, "outline_page": pg, "heading_page": found})
        details["pagination_mismatches"] = mismatches
        if mismatches:
            issues.append({
                "severity": "error",
                "code": "outline_pagination_mismatch",
                "message": f"Outline page numbers disagree with heading pages for {len(mismatches)} entr(ies): {mismatches[:5]}",
            })

        # (d) Indent delta on the outline page: L2 x0 - L1 x0 ~= 12.6pt.
        # Outline entries are 10.5pt spans; the NUMBER is its own span
        # ("4" at x0 62.4, "4.1" at x0 75.0) while the title text starts
        # further right — so measure only bare-number spans, split by
        # dotted (L2/L3) vs plain (L1) numbers.
        outline_page = 1
        l1_x: list[float] = []
        l2_x: list[float] = []
        page = doc[outline_page - 1]
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = (span.get("text") or "").strip()
                    if not re.fullmatch(r"\d+(?:\.\d+)*", text):
                        continue
                    size = float(span.get("size", 0))
                    x0 = float(span.get("origin", (0, 0))[0])
                    if not (9.0 <= size <= 12.0 and 55.0 <= x0 <= 85.0):
                        continue
                    (l2_x if "." in text else l1_x).append(x0)
        if l1_x and l2_x:
            delta = round(sorted(l2_x)[len(l2_x) // 2] - sorted(l1_x)[len(l1_x) // 2], 1)
            details["outline_indent_delta_pt"] = delta
            if abs(delta - 12.6) > 1.0:
                issues.append({
                    "severity": "warning",
                    "code": "outline_indent_delta",
                    "message": f"Outline L2-L1 indent delta is {delta}pt; expected 12.6pt (±1.0).",
                })
        else:
            details["outline_indent_delta_pt"] = None
    finally:
        doc.close()

    status = "failed" if any(i["severity"] == "error" for i in issues) else (
        "warning" if issues else "passed")
    return {"check": "single_toc", "status": status, "issues": issues, "details": details}


def check_tables_and_math(pdf_path: str | Path) -> dict[str, Any]:
    """§8.2 table and §8.5 formulas must be real text, not raster images."""
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    doc = fitz.open(str(pdf_path))
    try:
        headings = _heading_pages(doc)
        details["heading_pages"] = headings

        # §8.2 table: between the 8.2 and 8.3 headings.
        p82 = headings.get("8.2")
        p83 = headings.get("8.3")
        if p82 is None or p83 is None:
            issues.append({
                "severity": "error",
                "code": "section_8_2_not_found",
                "message": "Could not locate §8.2 / §8.3 headings; cannot verify the operator table.",
            })
        else:
            section_text = _section_text(doc, p82, p83, "8.3")
            details["section_8_2_pages"] = [p82, p83]
            # Burmese words split across lines in extraction ("အော်" /
            # "ပရေတာ"), so match the Burmese header on whitespace-stripped
            # text; the operator symbols and diag() match on raw text.
            squashed = re.sub(r"\s+", "", section_text)
            required = {
                "အော်ပရေတာ": "Burmese 'Op' header",
                "⊗": "element-wise multiply row",
                "⊘": "element-wise divide row",
                "diag": "diag(...) cells",
            }
            missing = [k for k in required
                       if k not in section_text and k not in squashed]
            details["section_8_2_tokens_found"] = [k for k in required
                                                   if k in section_text or k in squashed]
            if missing:
                issues.append({
                    "severity": "error",
                    "code": "section_8_2_table_not_text",
                    "message": f"§8.2 operator table not present as real text; missing: {missing} "
                               f"({[required[k] for k in missing]}).",
                })
            if "+" not in section_text and "−" not in section_text:
                issues.append({
                    "severity": "warning",
                    "code": "section_8_2_rows_partial",
                    "message": "§8.2 table found but neither '+' nor '−' row symbol extracted.",
                })

        # §4.2 table: between the 4.2 and 4.3 headings. Same operator table
        # as §8.2 but with the diag(...) expansions (verified overrides for
        # blk_0122/blk_0123, merged into one #table).
        p42 = headings.get("4.2")
        p43 = headings.get("4.3")
        if p42 is None or p43 is None:
            issues.append({
                "severity": "error",
                "code": "section_4_2_not_found",
                "message": "Could not locate §4.2 / §4.3 headings; cannot verify the expanded operator table.",
            })
        else:
            section_text = _section_text(doc, p42, p43, "4.3")
            details["section_4_2_pages"] = [p42, p43]
            squashed = re.sub(r"\s+", "", section_text)
            required42 = {
                "အော်ပရေတာ": "Burmese 'Op' header",
                "⊗": "element-wise multiply row",
                "⊘": "element-wise divide row",
                "diag": "diag(...) expansion cells",
            }
            missing42 = [k for k in required42
                         if k not in section_text and k not in squashed]
            details["section_4_2_tokens_found"] = [k for k in required42
                                                   if k in section_text or k in squashed]
            if missing42:
                issues.append({
                    "severity": "error",
                    "code": "section_4_2_table_not_text",
                    "message": f"§4.2 operator table not present as real text; missing: {missing42}.",
                })

        # §8.5 chain-rule formulas: between the 8.5 heading and §9.
        p85 = headings.get("8.5")
        p9 = headings.get("9")
        if p85 is None or p9 is None:
            issues.append({
                "severity": "error",
                "code": "section_8_5_not_found",
                "message": "Could not locate §8.5 / §9 headings; cannot verify the chain-rule formulas.",
            })
        else:
            section_text = _section_text(doc, p85, p9, "9")
            details["section_8_5_pages"] = [p85, p9]
            # §8.5 is a real #table now (blk_0399): the three Burmese column
            # headers plus the three chain-rule formulas as math cells.
            # Headers split across lines in extraction, so match squashed.
            squashed85 = re.sub(r"\s+", "", section_text)
            headers85 = {
                "ကိန်းရှင်တစ်လုံးတည်းစည်းမျဉ်း": "Single-variable rule header",
                "ကိန်းရှင်တစ်လုံးတည်းစုစုပေါင်းဒယ်ရီဗေးတစ်စည်းမျဉ်း": "Single-variable total-derivative rule header",
                "ဗက်တာစည်းမျဉ်း": "Vector rule header",
            }
            missing85 = [k for k in headers85 if k not in squashed85]
            details["section_8_5_headers_found"] = [k for k in headers85 if k in squashed85]
            if missing85:
                issues.append({
                    "severity": "error",
                    "code": "section_8_5_table_headers_missing",
                    "message": f"§8.5 chain-rule table headers not present as real text; missing: {missing85}.",
                })
            # Typst math extracts as mathematical-italic letters (𝑓, 𝑑, 𝑥…)
            # or, for the fraction, as "df/dx"-like text. Either is real text.
            math_italic = sum(1 for ch in section_text if "\U0001d434" <= ch <= "\U0001d467")
            details["section_8_5_math_italic_chars"] = math_italic
            has_formula = math_italic >= 5 or "df" in section_text.replace(" ", "") or "𝑑𝑓" in section_text
            if not has_formula:
                issues.append({
                    "severity": "error",
                    "code": "section_8_5_formulas_not_text",
                    "message": "§8.5 chain-rule formulas not present as real text (no math-italic letters / df tokens in the section).",
                })

        # §2 scalar derivative rules table (blk_0040, original p5): 4 cols
        # (Rule | f(x) | notation | Example), 7 rows. Extraction flattened
        # it into one paragraph + two orphaned equation blocks (blk_0041/
        # blk_0042); in v2 AND v3 it rendered as jumbled flowing text with
        # stray equation images mid-page. It is a real #table now (v4).
        # This check exists because v3's QA gate PASSED while this table
        # was still broken — no check covered §2 at all.
        p2 = headings.get("2")
        p3 = headings.get("3")
        if p2 is None or p3 is None:
            issues.append({
                "severity": "error",
                "code": "section_2_not_found",
                "message": "Could not locate §2 / §3 headings; cannot verify the scalar derivative rules table.",
            })
        else:
            section_text = _section_text(doc, p2, p3, "3")
            details["section_2_pages"] = [p2, p3]
            # Burmese extraction inserts zero-width chars inside words
            # ("ကိန်းသေဖြင့်" splits), so strip them before squashing.
            squashed2 = re.sub(r"\s+", "", _strip_zero_width(section_text))
            rows2 = {
                "ကိန်းသေ(Constant)": "Constant row",
                # "မြှောက်ခြင်း" extracts tripled ("မြှောမြှောမြှောက်") in
                # this table cell — the same bold-heading-style extraction
                # artefact as ကဲကဲကုလပ် (the rendered page shows a single
                # correct "မြှောက်ခြင်း", verified visually on v4 p6). Match
                # this row on its clean prefix + English label instead.
                "ကိန်းသေဖြင့်": "Multiplication row (Burmese prefix)",
                "Multiplicationbyconstant": "Multiplication row (English label)",
                "ထပ်ညွှန်းစည်းမျဉ်း(PowerRule)": "Power Rule row",
                "ပေါင်းလဒ်စည်းမျဉ်း(SumRule)": "Sum Rule row",
                "ခြားနားချက်စည်းမျဉ်း(DifferenceRule)": "Difference Rule row",
                "မြှောက်လဒ်စည်းမျဉ်း(ProductRule)": "Product Rule row",
                "ကွင်းဆက်စည်းမျဉ်း(ChainRule)": "Chain Rule row",
            }
            missing2 = [k for k in rows2 if k not in squashed2]
            details["section_2_rows_found"] = [k for k in rows2 if k in squashed2]
            if missing2:
                issues.append({
                    "severity": "error",
                    "code": "section_2_table_not_text",
                    "message": f"§2 rules table not present as real text; missing rows: {missing2}.",
                })
            math_italic2 = sum(1 for ch in section_text if "\U0001d434" <= ch <= "\U0001d467")
            details["section_2_math_italic_chars"] = math_italic2
            if "ln" not in section_text and "ln" not in squashed2:
                issues.append({
                    "severity": "error",
                    "code": "section_2_chain_example_missing",
                    "message": "§2 Chain Rule example (ln(x^2)) not present as real text.",
                })

        # §4.1 shape table + identity-function Jacobian chain (blk_0080–
        # blk_0091, original p8). The shape table (scalar/vector x f
        # ∂f/∂x grid) and the Jacobian chain were both raster images in v2
        # — and the chain image eq_blk_0091.png is TRUNCATED in the asset
        # itself ("= I (I is the identity matrix with on"). Both are
        # native Typst in v3. Note: Typst `dif` (∂) extracts as plain "d"
        # and the shape-table labels also exist as body paragraphs in v2,
        # so the token checks here are a WARNING-level regression guard —
        # the hard proof is the identity-line token (absent from v2's
        # image) plus the visual read of the rebuilt pages.
        p41 = headings.get("4.1")
        p42h = headings.get("4.2")
        if p41 is None or p42h is None:
            issues.append({
                "severity": "error",
                "code": "section_4_1_not_found",
                "message": "Could not locate §4.1 / §4.2 headings; cannot verify the shape table / identity chain.",
            })
        else:
            section_text = _section_text(doc, p41, p42h, "4.2")
            details["section_4_1_pages"] = [p41, p42h]
            squashed41 = re.sub(r"\s+", "", section_text)
            # The full identity line, only present as real text when
            # blk_0091 renders natively (v2's image is truncated at "on").
            if not any(
                pat in squashed41
                for pat in (
                    "identitymatrixwithonesonthediagonal",
                    "identitymatrixwithonesdownthediagonal",
                    "ထောင့်ဖြတ်တန်းတစ်လျှောက်1များပါဝင်သောအိုင်ဒန်တတီမက်ထရစ်",
                )
            ):
                issues.append({
                    "severity": "error",
                    "code": "section_4_1_identity_line_missing",
                    "message": "§4.1 Jacobian chain not present as real text — the full '(I is the identity matrix with ones on the diagonal)' line is missing (v2's image is truncated at 'on').",
                })
            else:
                details["section_4_1_identity_line"] = True
            labels41 = {
                "စကေလာ(scalar)": "scalar label (header + row)",
                "ဗက်တာ(vector)": "vector label (header + row)",
            }
            missing41 = [k for k in labels41 if k not in squashed41]
            details["section_4_1_labels_found"] = [k for k in labels41 if k in squashed41]
            math_italic41 = sum(1 for ch in section_text if "\U0001d434" <= ch <= "\U0001d467")
            details["section_4_1_math_italic_chars"] = math_italic41
            if missing41 or math_italic41 < 20:
                issues.append({
                    "severity": "warning",
                    "code": "section_4_1_shape_table_weak",
                    "message": f"§4.1 shape-table tokens weak (missing labels: {missing41}; math-italic chars: {math_italic41} < 20) — check the rendered table visually.",
                })

        # Image-equation inventory (reported, not failed on): v3 replaces a
        # few image equations with native math, so the counts should drop
        # slightly vs v2 (205 images, ~39 math strips) — never rise.
        total_images = 0
        strips = 0
        for pno in range(len(doc)):
            page = doc[pno]
            for img in page.get_images(full=True):
                total_images += 1
            for info in page.get_image_info(xrefs=True):
                b = info.get("bbox")
                if b and len(b) == 4:
                    w = float(b[2]) - float(b[0])
                    h = float(b[3]) - float(b[1])
                    # Math strips are wide and short; figures are taller.
                    if h <= 110.0 and w >= 100.0:
                        strips += 1
        details["total_images"] = total_images
        details["math_image_strips"] = strips
    finally:
        doc.close()

    status = "failed" if any(i["severity"] == "error" for i in issues) else (
        "warning" if issues else "passed")
    return {"check": "tables_and_math", "status": status, "issues": issues, "details": details}


def _printed_toc_block_ids(db_path: str | Path) -> set[str]:
    """Block ids of the printed-Contents section (excluded from rendering).

    Mirrors exporters/pdf_exporter.py::_drop_printed_toc_blocks: from the
    first heading whose source text is exactly "Contents" (or translation
    exactly "မာတိကာ") to the end of that chapter's block list.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT block_id, chapter_id, block_type, source_text, translated_text "
            "FROM blocks ORDER BY chapter_id, order_index"
        ).fetchall()
    finally:
        conn.close()
    dropped: set[str] = set()
    in_toc = False
    current_chapter: str | None = None
    for block_id, chapter_id, block_type, source_text, translated_text in rows:
        if chapter_id != current_chapter:
            current_chapter = chapter_id
            in_toc = False
        if in_toc:
            dropped.add(block_id)
            continue
        if block_type == "heading" and (
            (source_text or "").strip().lower() == "contents"
            or (translated_text or "").strip() == "မာတိကာ"
        ):
            in_toc = True
            dropped.add(block_id)
    return dropped


def check_source_terminology(
    db_path: str | Path,
    glossary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Terminology on SOURCE text (DB), never on extracted PDF text.

    - Repeated-syllable artefacts (ကဲကဲ, ချဲ့ချဲ့ချဲ့) must not occur in any
      block's translated_text — they are extraction artefacts, so a hit here
      would be a real source problem.
    - Non-canonical Summary/Notation variants must not occur in RENDERED
      heading blocks. The printed-TOC blocks are excluded (the exporter drops
      them); the longer Notation form in body prose is legitimate and is
      reported as a warning, not an error.
    - The canonical glossary entries must exist in config/glossary.json.
    """
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    dropped = _printed_toc_block_ids(db_path)
    details["printed_toc_blocks_excluded"] = sorted(dropped)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT block_id, chapter_id, block_type, translated_text FROM blocks"
        ).fetchall()
    finally:
        conn.close()

    artifact_hits: list[str] = []
    heading_variant_hits: list[dict[str, Any]] = []
    prose_variant_notes: list[dict[str, Any]] = []
    for block_id, _chapter_id, block_type, translated_text in rows:
        clean = _strip_zero_width(translated_text or "")
        for art in _ARTIFACT_REPEATS:
            if art in clean:
                artifact_hits.append(block_id)
                break
        if block_id in dropped:
            continue
        for variant in _FORBIDDEN_IN_HEADINGS:
            if variant not in clean:
                continue
            if block_type == "heading":
                heading_variant_hits.append({"block_id": block_id, "variant": variant})
            else:
                prose_variant_notes.append({"block_id": block_id, "variant": variant})
    details["artifact_repeat_blocks"] = sorted(set(artifact_hits))
    details["heading_variant_hits"] = heading_variant_hits
    details["prose_variant_notes"] = prose_variant_notes
    if artifact_hits:
        issues.append({
            "severity": "error",
            "code": "artifact_repeat_in_source",
            "message": f"Repeated-syllable artefact found in DB translated_text: {sorted(set(artifact_hits))}.",
        })
    if heading_variant_hits:
        issues.append({
            "severity": "error",
            "code": "noncanonical_term_in_heading",
            "message": f"Non-canonical Summary/Notation variant in rendered heading(s): {heading_variant_hits}.",
        })
    for note in prose_variant_notes:
        issues.append({
            "severity": "warning",
            "code": "noncanonical_variant_in_prose",
            "message": f"Non-canonical variant '{note['variant']}' in prose block {note['block_id']} — "
                       "legitimate prose choice (e.g. 'dense notation'), do not blanket-replace.",
        })

    if glossary_path is not None:
        try:
            glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))
            entries = {e.get("source_term", "").lower(): e.get("target_term", "")
                       for e in glossary.get("entries", [])}
            expected = {
                "summary": "အကျဉ်းချုပ်",
                "notation": "သင်္ကေတများ",
                "contents": "မာတိကာ",
                "matrix calculus": "မက်ထရစ် (matrix) ကဲကုလပ်",
                "scalar expansion": "စကေလာ ချဲ့ထွင်ခြင်း",
            }
            missing = [k for k, v in expected.items()
                       if entries.get(k, "") != v]
            details["glossary_entries_checked"] = expected
            details["glossary_missing_or_wrong"] = missing
            if missing:
                issues.append({
                    "severity": "error",
                    "code": "glossary_entry_missing",
                    "message": f"Canonical glossary entries missing or wrong in {glossary_path}: {missing}.",
                })
        except Exception as exc:  # noqa: BLE001 - report, don't crash QA
            issues.append({
                "severity": "warning",
                "code": "glossary_unreadable",
                "message": f"Could not read glossary {glossary_path}: {exc}",
            })

    status = "failed" if any(i["severity"] == "error" for i in issues) else (
        "warning" if issues else "passed")
    return {"check": "source_terminology", "status": status, "issues": issues, "details": details}


def check_ocr_guardrail(pdf_path: str | Path) -> dict[str, Any]:
    """The OCR triple condition must trigger 0 pages on a text-based PDF.

    Uses processors.ocr_guardrail: OCR only when text < 50 chars AND no
    usable text layer AND image coverage > 50%. Low-text math pages must not
    trigger. (A scanned book would trigger here legitimately — this check is
    for the Matrix Calculus original, which is text-based.)
    """
    from processors.ocr_guardrail import page_ocr_signal

    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    doc = fitz.open(str(pdf_path))
    try:
        triggering = []
        for idx in range(len(doc)):
            sig = page_ocr_signal(doc, idx)
            if sig["should_ocr"]:
                triggering.append(sig)
        details["pages"] = len(doc)
        details["ocr_trigger_pages"] = triggering
        if triggering:
            issues.append({
                "severity": "error",
                "code": "ocr_guardrail_triggered",
                "message": f"OCR guardrail would trigger on {len(triggering)} page(s): "
                           f"{[t['page'] for t in triggering]}. Verify they are genuine scans, not math pages.",
            })
    finally:
        doc.close()
    status = "failed" if issues else "passed"
    return {"check": "ocr_guardrail", "status": status, "issues": issues, "details": details}


def check_qpdf(pdf_path: str | Path) -> dict[str, Any]:
    """Run qpdf --check. A skipped qpdf is reported as skipped, never pass."""
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {"qpdf_available": shutil.which("qpdf") is not None}
    qpdf = shutil.which("qpdf")
    if qpdf is None:
        issues.append({
            "severity": "warning",
            "code": "qpdf_not_installed",
            "message": "qpdf is not installed; integrity check was SKIPPED, not passed.",
        })
        return {"check": "qpdf", "status": "warning", "issues": issues, "details": details}
    proc = subprocess.run(
        [qpdf, "--check", str(pdf_path)],
        capture_output=True, text=True, timeout=120,
    )
    details["returncode"] = proc.returncode
    details["output"] = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or "No syntax or stream encoding errors found" not in details["output"]:
        issues.append({
            "severity": "error",
            "code": "qpdf_check_failed",
            "message": f"qpdf --check failed (rc={proc.returncode}): {details['output'][:500]}",
        })
    status = "failed" if issues else "passed"
    return {"check": "qpdf", "status": status, "issues": issues, "details": details}


def run_all(
    pdf_path: str | Path,
    db_path: str | Path,
    original_pdf_path: str | Path | None = None,
    glossary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run every matrix check; returns a validate_output-style section dict."""
    results = {
        "single_toc": check_single_toc(pdf_path),
        "tables_and_math": check_tables_and_math(pdf_path),
        "source_terminology": check_source_terminology(db_path, glossary_path),
        "qpdf": check_qpdf(pdf_path),
    }
    if original_pdf_path is not None:
        results["ocr_guardrail"] = check_ocr_guardrail(original_pdf_path)
    statuses = [r["status"] for r in results.values()]
    if "failed" in statuses:
        status = "failed"
    elif "warning" in statuses:
        status = "warning"
    else:
        status = "passed"
    return {
        "status": status,
        "checks": results,
        "errors": [i for r in results.values() for i in r["issues"] if i["severity"] == "error"],
        "warnings": [i for r in results.values() for i in r["issues"] if i["severity"] == "warning"],
    }

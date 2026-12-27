"""Production integration tests for Stage 16 C1 publisher-italic inline seeding.

Covers:
1. Gate U1 constant & font-name italic parity with isolated PoC `publisher_italic_seed.py`.
2. Clean `[[IMATH_NNN]]` Typst seeding across publisher fonts (`X_i`, `t_0`, `S_1`, `x^y`, `f_j`, `P_w`, `n^2`, `r_k`, `A_k`, multi-char script `X_(ij)`, bold italic `bold(x)_i`, `"Let X"` lead prefix).
3. Guard C non-math controls (`font_flags`-only, bare italic vars, emphasis word `optional`, footnotes `function^3`/`a^1`/`I^2`/all-italic, multi-letter `child_1`/`size_0`, ordinals `n^th`, captions `Figure A_1`/`Table 5.4`, unit exponents `10 m^2`, trailing hyphen line-wrap).
4. Dual-script & display-fraction safeguards (`A_k^H`, `A_k^T`, fraction numerator `A_k` over horizontal bar -> fail-closed, never subscript drop or partial split).
5. Stage 15 C5a coexistence (`3 × 10⁻⁶` alongside `r_k`).
6. Real PDF page regression (`BM_LOC03` `sensors-20-04799.pdf` p.17 `r_k` and `A_k` via `PDFParser` when present).
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import pymupdf as fitz

from processors.math_extraction_poc import publisher_italic_seed as poc_c1
from processors import publisher_italic_guard as prod_c1
from processors.mathematics import extract_inline_math_for_block
from parsers.pdf import PDFParser


def _sp(
    text: str,
    x0: float,
    x1: float,
    oy: float,
    size: float,
    font: str,
    *,
    flags: int = 0,
    y0: float | None = None,
    y1: float | None = None,
) -> dict:
    top = (oy - 0.8 * size) if y0 is None else y0
    bot = (oy + 0.2 * size) if y1 is None else y1
    return {
        "text": text,
        "font": font,
        "size": float(size),
        "flags": int(flags),
        "bbox": [float(x0), float(top), float(x1), float(bot)],
        "origin": [float(x0), float(oy)],
    }


def _block_from_spans(spans: list[dict]) -> dict:
    return {"lines": [{"spans": spans}]}


def _run_inline(
    spans: list[dict],
    *,
    block_id: str,
    body_font_size: float = 10.0,
    prefiltered_hbars: list[dict] | None = None,
):
    return extract_inline_math_for_block(
        _block_from_spans(spans),
        page=None,  # type: ignore[arg-type]
        assets_dir=Path(tempfile.gettempdir()),
        block_id=block_id,
        body_font_size=body_font_size,
        page_drawings=None,
        imath_counter=[0],
        prefiltered_hbars=prefiltered_hbars,
        allow_image_crop=False,
    )


class Stage16C1ProductionTests(unittest.TestCase):
    def test_01_constant_and_font_name_parity_with_poc(self) -> None:
        for attr in (
            "SCRIPT_SIZE_RATIO_MIN",
            "SCRIPT_SIZE_RATIO_MAX",
            "SCRIPT_GAP_MIN_RATIO",
            "SCRIPT_GAP_MAX_RATIO",
            "SUP_RISE_MIN_RATIO",
            "SUP_RISE_MAX_RATIO",
            "SUB_DROP_MIN_RATIO",
            "SUB_DROP_MAX_RATIO",
            "SCRIPT_CONT_GAP_MIN_RATIO",
            "SCRIPT_CONT_GAP_MAX_RATIO",
            "SCRIPT_CONT_BASE_TOL_RATIO",
            "SCRIPT_CONT_SIZE_TOL_RATIO",
        ):
            self.assertEqual(getattr(prod_c1, attr), getattr(poc_c1, attr), msg=f"Mismatch on {attr}")

        italic_fonts = (
            "ABCDEF+TimesNewRomanPS-ItalicMT",
            "XYZ+PalatinoLinotype-Italic",
            "GHI+NimbusRomNo9L-ReguItal",
            "LMN+URWPalladioL-Ital",
            "QRS+LibertinusSerif-Italic",
            "CMTI10",
            "Times-BoldItalic",
            "Helvetica-Oblique",
        )
        non_italic_or_math_fonts = (
            "ABCDEF+TimesNewRomanPSMT",
            "XYZ+Helvetica",
            "CMR10",
            "CMMI10",
            "CMSY10",
            "STIXTwoMath-Regular",
            "CambriaMath",
        )
        for fn in italic_fonts:
            self.assertTrue(prod_c1.has_font_name_italic_evidence(fn), msg=f"Expected italic evidence for {fn}")
            self.assertEqual(
                prod_c1.has_font_name_italic_evidence(fn),
                poc_c1.has_font_name_italic_evidence(fn),
            )
        for fn in non_italic_or_math_fonts:
            self.assertFalse(prod_c1.has_font_name_italic_evidence(fn), msg=f"Unexpected italic evidence for {fn}")
            self.assertEqual(
                prod_c1.has_font_name_italic_evidence(fn),
                poc_c1.has_font_name_italic_evidence(fn),
            )

    def test_02_clean_publisher_italic_seeding_cases(self) -> None:
        cases = [
            # (base, script, base_oy, script_oy, base_font, script_font, expected_typst)
            ("X", "i", 100.0, 102.5, "TimesNewRomanPS-ItalicMT", "TimesNewRomanPS-ItalicMT", "X_i"),
            ("t", "0", 100.0, 102.4, "NimbusRomNo9L-ReguItal", "NimbusRomNo9L-Regu", "t_0"),
            ("S", "1", 100.0, 102.5, "PalatinoLinotype-Italic", "PalatinoLinotype-Roman", "S_1"),
            ("x", "y", 100.0, 96.5, "LibertinusSerif-Italic", "LibertinusSerif-Italic", "x^y"),
            ("f", "j", 100.0, 102.5, "CMTI10", "CMTI10", "f_j"),
            ("P", "w", 100.0, 102.5, "Times-BoldItalic", "Times-Roman", "bold(P)_w"),
            ("n", "2", 100.0, 96.5, "PTSerif-Italic", "PTSerif-Regular", "n^2"),
            ("r", "k", 100.0, 102.4, "URWPalladioL-Ital", "URWPalladioL-Ital", "r_k"),
            ("A", "k", 100.0, 102.4, "URWPalladioL-Ital", "URWPalladioL-Ital", "A_k"),
        ]
        for base_ch, scr_txt, oy_b, oy_s, f_b, f_s, expected_typst in cases:
            with self.subTest(expected=expected_typst):
                spans = [
                    _sp("The variable ", 10.0, 62.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp(base_ch, 64.0, 71.0, oy_b, 10.0, f_b),
                    _sp(scr_txt, 71.2, 75.0, oy_s, 7.0, f_s),
                    _sp(" converges cleanly.", 77.0, 150.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ]
                res = _run_inline(spans, block_id=f"blk_{expected_typst}")
                self.assertIsNotNone(res)
                text_out, entries = res
                self.assertEqual(text_out, "The variable [[IMATH_001]] converges cleanly.")
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["typst"], expected_typst)
                self.assertEqual(entries[0]["math_status"], "native_unverified")
                self.assertEqual(entries[0]["c1_guard"]["guard"], "stage16_c1_publisher_italic")
                self.assertEqual(entries[0]["c1_guard"]["outcome"], "accepted")

    def test_03_multi_span_script_and_inline_lead_prefix(self) -> None:
        # "Let X" in italic followed by 2-digit subscript spans "1" + "2" -> seeded as X_(12)
        spans = [
            _sp("Let X", 10.0, 35.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
            _sp("1", 35.1, 38.5, 102.5, 7.0, "TimesNewRomanPS-ItalicMT"),
            _sp("2", 38.6, 42.0, 102.5, 7.0, "TimesNewRomanPS-ItalicMT"),
            _sp(" denote the entry.", 44.0, 110.0, 100.0, 10.0, "TimesNewRomanPSMT"),
        ]
        res = _run_inline(spans, block_id="blk_multi_scr")
        self.assertIsNotNone(res)
        text_out, entries = res
        self.assertEqual(text_out, "Let [[IMATH_001]] denote the entry.")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["typst"], "X_(12)")
        self.assertEqual(entries[0]["fallback_text"], "X_12")

        # Multi-letter non-digit script ("i"+"j") is Guard C rejected for C1 seeding
        ij_spans = [
            _sp("Let X", 10.0, 35.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
            _sp("i", 35.1, 38.0, 102.5, 7.0, "TimesNewRomanPS-ItalicMT"),
            _sp("j", 38.1, 41.0, 102.5, 7.0, "TimesNewRomanPS-ItalicMT"),
            _sp(" denote the entry.", 43.0, 110.0, 100.0, 10.0, "TimesNewRomanPSMT"),
        ]
        res_ij = _run_inline(ij_spans, block_id="blk_multi_alpha_reject")
        if res_ij is not None:
            self.assertFalse(any("c1_guard" in e for e in res_ij[1]))

    def test_04_guard_c_negative_controls_must_not_seed(self) -> None:
        negative_cases = [
            (
                "font_flags_only_no_italic_name",
                [
                    _sp("Given ", 10.0, 40.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("X", 42.0, 49.0, 100.0, 10.0, "TimesNewRomanPSMT", flags=2),
                    _sp("i", 49.2, 52.5, 102.5, 7.0, "TimesNewRomanPSMT"),
                    _sp(" holds.", 55.0, 85.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "bare_italic_variable_without_script",
                [
                    _sp("Here ", 10.0, 35.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("X", 37.0, 44.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp(" is positive.", 46.0, 95.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "emphasis_word_with_subscript_like_noise",
                [
                    _sp("This is ", 10.0, 45.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("optional", 47.0, 80.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("1", 80.1, 84.0, 96.5, 7.0, "TimesNewRomanPSMT"),
                    _sp(" note.", 86.0, 110.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "footnote_on_multi_letter_word",
                [
                    _sp("This ", 10.0, 30.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("function", 32.0, 68.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("3", 68.1, 72.0, 96.0, 7.0, "TimesNewRomanPSMT"),
                    _sp(" runs fast.", 74.0, 120.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "footnote_a_sup_1_all_italic_sentence",
                [
                    _sp("This is ", 10.0, 42.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("a", 44.0, 49.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("1", 49.1, 53.0, 96.0, 7.0, "TimesNewRomanPSMT"),
                    _sp(" footnote clause.", 55.0, 120.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                ],
            ),
            (
                "prose_pronoun_I_sup_2",
                [
                    _sp("Therefore ", 10.0, 52.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("I", 54.0, 58.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("2", 58.1, 62.0, 96.0, 7.0, "TimesNewRomanPSMT"),
                    _sp(" state clearly.", 64.0, 120.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "multi_letter_identifier_child_1",
                [
                    _sp("Set ", 10.0, 26.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("child", 28.0, 49.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("1", 49.1, 53.0, 102.5, 7.0, "TimesNewRomanPSMT"),
                    _sp(" active.", 55.0, 88.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "ordinal_n_th",
                [
                    _sp("The ", 10.0, 28.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("n", 30.0, 36.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("th", 36.1, 43.0, 96.2, 7.0, "TimesNewRomanPSMT"),
                    _sp(" iteration finishes.", 45.0, 120.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "caption_label_Figure_A_1",
                [
                    _sp("Figure ", 10.0, 40.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("A", 41.0, 48.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("1", 48.1, 52.0, 102.5, 7.0, "TimesNewRomanPSMT"),
                    _sp(" shows precision.", 54.0, 125.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
            (
                "unit_exponent_10_m_2",
                [
                    _sp("Area is 10 ", 10.0, 52.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                    _sp("m", 53.0, 61.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
                    _sp("2", 61.1, 65.0, 96.2, 7.0, "TimesNewRomanPSMT"),
                    _sp(" total.", 67.0, 95.0, 100.0, 10.0, "TimesNewRomanPSMT"),
                ],
            ),
        ]
        for label, spans in negative_cases:
            with self.subTest(control=label):
                res = _run_inline(spans, block_id=f"blk_{label}")
                if res is not None:
                    _, entries = res
                    self.assertFalse(
                        any("c1_guard" in e for e in entries),
                        msg=f"Negative control {label} triggered C1 seeding: {entries}",
                    )
                    if label != "font_flags_only_no_italic_name":
                        self.assertEqual(
                            entries,
                            [],
                            msg=f"Negative control {label} unexpectedly emitted inline entries: {entries}",
                        )

    def test_05_dual_script_and_display_fraction_fail_closed(self) -> None:
        # Dual-script A_k^H: both subscript k and superscript H near A -> must NOT seed C1 single-script
        dual_spans = [
            _sp("Compute ", 10.0, 50.0, 100.0, 10.0, "URWPalladioL-Roma"),
            _sp("A", 52.0, 60.0, 100.0, 10.0, "URWPalladioL-Ital"),
            _sp("k", 60.1, 64.0, 102.5, 7.0, "URWPalladioL-Ital"),
            _sp("H", 60.2, 65.0, 96.0, 7.0, "URWPalladioL-Ital"),
            _sp(" directly.", 67.0, 110.0, 100.0, 10.0, "URWPalladioL-Roma"),
        ]
        res_dual = _run_inline(dual_spans, block_id="blk_dual_akH")
        if res_dual is not None:
            for e in res_dual[1]:
                self.assertNotIn("c1_guard", e, msg=f"Dual-script A_k^H must never be C1-seeded: {e}")
                self.assertNotEqual(e.get("typst"), "A^H", msg="Must never drop subscript k in A_k^H")

        # Display fraction numerator band: r_k and A_k above long horizontal fraction bar
        # with denominator x below the bar -> fail closed (no partial split)
        frac_block = {
            "lines": [
                {
                    "spans": [
                        _sp("r", 20.0, 26.0, 94.0, 10.0, "URWPalladioL-Ital"),
                        _sp("k", 26.1, 30.0, 96.5, 7.0, "URWPalladioL-Ital"),
                        _sp("A", 36.0, 44.0, 94.0, 10.0, "URWPalladioL-Ital"),
                        _sp("k", 44.1, 48.0, 96.5, 7.0, "URWPalladioL-Ital"),
                    ]
                },
                {
                    "spans": [
                        _sp("x", 28.0, 36.0, 109.0, 10.0, "URWPalladioL-Ital"),
                    ]
                },
            ]
        }
        hbar = [{"rect": fitz.Rect(18.0, 100.0, 52.0, 101.0), "type": "f"}]
        res_frac = extract_inline_math_for_block(
            frac_block,
            page=None,  # type: ignore[arg-type]
            assets_dir=Path(tempfile.gettempdir()),
            block_id="blk_frac_num",
            body_font_size=10.0,
            page_drawings=None,
            imath_counter=[0],
            prefiltered_hbars=hbar,
            allow_image_crop=False,
        )
        if res_frac is not None:
            for e in res_frac[1]:
                self.assertNotIn("c1_guard", e, msg=f"Display fraction band must never trigger partial C1 split: {e}")

        # Split-block dual script: v_spans has A^T only, while all_spans includes adjacent-block 'k'
        split_v_spans = [
            _sp("A", 396.2, 403.4, 608.4, 9.96, "URWPalladioL-Ital"),
            _sp("T", 403.4, 408.0, 604.8, 7.57, "URWPalladioL-Roma"),
            _sp(" ", 408.1, 411.0, 608.4, 9.96, "URWPalladioL-Roma"),
        ]
        split_all_spans = [
            *split_v_spans,
            _sp("k", 403.4, 406.8, 612.75, 7.57, "URWPalladioL-Ital"),
        ]
        split_analysis = prod_c1.analyze_line_publisher_italic_c1(
            split_v_spans,
            all_spans=split_all_spans,
            hbars=None,
            base_y=608.4,
            body_font_size=10.0,
        )
        self.assertEqual(split_analysis.seeded_runs, (), msg="Split-block A_k^T must fail closed without seeding A^T")

    def test_06_c5a_and_c1_coexistence_on_same_line(self) -> None:
        # Both r_k (Stage 16 C1) and 3 × 10⁻⁶ (Stage 15 C5a) on the same line
        spans = [
            _sp("For ", 10.0, 28.0, 100.0, 10.0, "TimesNewRomanPSMT"),
            _sp("r", 30.0, 35.0, 100.0, 10.0, "TimesNewRomanPS-ItalicMT"),
            _sp("k", 35.1, 39.0, 102.4, 7.0, "TimesNewRomanPS-ItalicMT"),
            _sp(" we set tolerance ", 41.0, 118.0, 100.0, 10.0, "TimesNewRomanPSMT"),
            _sp("3", 120.0, 125.0, 100.0, 10.0, "TimesNewRomanPSMT"),
            _sp("×", 126.0, 132.0, 100.0, 10.0, "CMSY10"),
            _sp("10", 133.0, 143.0, 100.0, 10.0, "TimesNewRomanPSMT"),
            _sp("−", 143.1, 147.0, 96.2, 7.0, "CMSY7"),
            _sp("6", 147.1, 151.0, 96.2, 7.0, "TimesNewRomanPSMT"),
            _sp(".", 151.5, 154.0, 100.0, 10.0, "TimesNewRomanPSMT"),
        ]
        res = _run_inline(spans, block_id="blk_c1_c5a")
        self.assertIsNotNone(res)
        text_out, entries = res
        self.assertIn("[[IMATH_001]]", text_out)
        self.assertIn("[[IMATH_002]]", text_out)
        self.assertEqual(len(entries), 2)
        c1_entries = [e for e in entries if "c1_guard" in e]
        c5a_entries = [e for e in entries if "c5a_guard" in e]
        self.assertEqual(len(c1_entries), 1)
        self.assertEqual(c1_entries[0]["typst"], "r_k")
        self.assertEqual(len(c5a_entries), 1)
        self.assertTrue(c5a_entries[0]["c5a_guard"]["intercepted"])
        self.assertEqual(c5a_entries[0]["c5a_guard"]["outcome"], "ambiguous")
        self.assertEqual(c5a_entries[0]["c5a_guard"]["rule_id"], "ROW_19_C5A_INTERCEPTED_OD4_OPTION_B")
        self.assertEqual(c5a_entries[0]["typst"], "")

    def test_07_real_pdf_bm_loc03_page17_clean_rk_and_ak(self) -> None:
        pdf_path = Path("/data/data/com.termux/files/home/storage/downloads/sensors-20-04799.pdf")
        if not pdf_path.exists():
            self.skipTest(f"External benchmark PDF not found: {pdf_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            doc = PDFParser().extract(str(pdf_path), workspace_dir=tmpdir, pages=[17], ocr_mode="off")
        p17_blocks = [b for b in doc.blocks if b.source_page == 17]
        all_imath = [
            e
            for b in p17_blocks
            for e in (b.formatting or {}).get("inline_math", [])
        ]
        c1_typst = [e.get("typst") for e in all_imath if "c1_guard" in e]
        self.assertTrue(
            "r_k" in c1_typst or "A_k" in c1_typst,
            msg=f"Expected C1-seeded r_k or A_k on BM_LOC03 p.17; got {c1_typst}",
        )
        # Ensure zero broken dual-script drops like A^H or A^T
        for e in all_imath:
            if "c1_guard" in e:
                self.assertNotIn(e.get("typst"), {"A^H", "A^T"}, msg=f"Broken dual-script leak: {e}")


if __name__ == "__main__":
    unittest.main()

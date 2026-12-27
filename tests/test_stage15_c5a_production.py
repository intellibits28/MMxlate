"""Stage 15 C5a Gate E production integration tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf as fitz

from engine.ir import MathStatus
from parsers.pdf import PDFParser
from processors.math_extraction_poc import signed_exponent as poc_se
from processors.mathematics import (
    extract_inline_math_for_block,
    reconstruct_block_to_typst_math,
    reconstruct_spans_to_typst_math,
)
from processors.signed_exponent_guard import (
    ADOPTED_BASELINE_JITTER_DEADZONE,
    ADOPTED_FB_SMALL_BODY_PARAMS,
    B1_BASE_RE,
    B1_EXP_RE,
    C5A_SIGN_CHARS,
    DEFERRED_OD1_PARAMS,
    GuardOutcome,
    ProdGlyphBox,
    evaluate_production_spans_c5a,
)


def _sp(
    text: str,
    x0: float,
    x1: float,
    baseline_y: float,
    font_size: float,
    font: str = "CMR10",
    *,
    explicit_space_before: bool = False,
) -> dict:
    top = baseline_y - 0.72 * font_size
    bot = baseline_y + 0.22 * font_size
    return {
        "text": text,
        "bbox": [x0, top, x1, bot],
        "origin": [x0, baseline_y],
        "size": font_size,
        "font": font,
        "explicit_space_before": explicit_space_before,
    }


def _make_pdf_bytes_from_chars(
    items: list[tuple[str, float, float, float]],
    *,
    width: float = 500.0,
    height: float = 300.0,
) -> bytes:
    """Create an in-memory PDF placing `(text, x, baseline_y, font_size)` items via PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    for text, x, y, sz in items:
        page.insert_text((x, y), text, fontsize=sz, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


class Stage15C5aProductionGateETests(unittest.TestCase):
    """Verify exact Gate D rev10 fidelity and uncertainty surfacing inside production."""

    def test_01_rev5_threshold_and_spec_constant_parity(self) -> None:
        self.assertEqual(dict(ADOPTED_FB_SMALL_BODY_PARAMS), dict(poc_se.ADOPTED_FB_SMALL_BODY_PARAMS))
        self.assertEqual(ADOPTED_BASELINE_JITTER_DEADZONE, poc_se.ADOPTED_BASELINE_JITTER_DEADZONE)
        self.assertEqual(DEFERRED_OD1_PARAMS, poc_se.DEFERRED_OD1_PARAMS)
        self.assertEqual(C5A_SIGN_CHARS, poc_se.C5A_SIGN_CHARS)
        self.assertNotIn("\u207a", C5A_SIGN_CHARS)
        self.assertEqual(B1_BASE_RE.pattern, poc_se.B1_BASE_RE.pattern)
        self.assertEqual(B1_EXP_RE.pattern, poc_se.B1_EXP_RE.pattern)

    def test_02_display_equation_signed_exponent_intercepted_fail_closed(self) -> None:
        # y = 3 × 10⁻⁶ with exact Gate 3 FB-BODY geometry -> ROW_19_C5A_INTERCEPTED_OD4_OPTION_B
        raw_block = {
            "lines": [
                {
                    "spans": [
                        _sp("y", 10.0, 16.0, 100.0, 10.0, "CMMI10"),
                        _sp("=", 20.0, 27.0, 100.0, 10.0, "CMR10"),
                        _sp("3", 31.0, 36.0, 100.0, 10.0, "CMR10"),
                        _sp("×", 38.0, 44.0, 100.0, 10.0, "CMSY10"),
                        _sp("10", 46.0, 56.0, 100.0, 10.0, "CMR10"),
                        _sp("−", 56.5, 61.5, 96.4, 7.0, "CMSY7"),
                        _sp("6", 62.0, 66.0, 96.4, 7.0, "CMR7"),
                    ]
                }
            ]
        }
        diag: dict = {}
        typst_expr, fallback_txt = reconstruct_block_to_typst_math(
            raw_block, body_font_size=10.0, block_id="blk_disp_sci", guard_diagnostics_out=diag
        )
        self.assertEqual(typst_expr, "")
        self.assertIn("10", fallback_txt)
        self.assertTrue(diag.get("intercepted"))
        self.assertEqual(diag.get("outcome"), GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(diag.get("rule_id"), "ROW_19_C5A_INTERCEPTED_OD4_OPTION_B")

    def test_03_display_baseline_subtraction_multiline_and_fraction_pass_through(self) -> None:
        # Single-line baseline subtraction: x − y = 0
        raw_sub = {
            "lines": [
                {
                    "spans": [
                        _sp("x", 10.0, 16.0, 100.0, 10.0, "CMMI10"),
                        _sp("−", 20.0, 26.0, 100.0, 10.0, "CMSY10"),
                        _sp("y", 30.0, 36.0, 100.0, 10.0, "CMMI10"),
                        _sp("=", 40.0, 47.0, 100.0, 10.0, "CMR10"),
                        _sp("0", 51.0, 56.0, 100.0, 10.0, "CMR10"),
                    ]
                }
            ]
        }
        diag_sub: dict = {}
        typst_sub, _ = reconstruct_block_to_typst_math(
            raw_sub, body_font_size=10.0, block_id="blk_sub", guard_diagnostics_out=diag_sub
        )
        self.assertFalse(diag_sub.get("intercepted", False))
        self.assertEqual(typst_sub, "x - y = 0")

        # Multi-line aligned equation with baseline subtractions
        raw_ml = {
            "lines": [
                {
                    "spans": [
                        _sp("a", 10.0, 15.0, 100.0, 10.0, "CMMI10"),
                        _sp("−", 19.0, 25.0, 100.0, 10.0, "CMSY10"),
                        _sp("b", 29.0, 34.0, 100.0, 10.0, "CMMI10"),
                        _sp("=", 38.0, 45.0, 100.0, 10.0, "CMR10"),
                        _sp("0", 49.0, 54.0, 100.0, 10.0, "CMR10"),
                    ]
                },
                {
                    "spans": [
                        _sp("c", 10.0, 15.0, 120.0, 10.0, "CMMI10"),
                        _sp("−", 19.0, 25.0, 120.0, 10.0, "CMSY10"),
                        _sp("d", 29.0, 34.0, 120.0, 10.0, "CMMI10"),
                        _sp("=", 38.0, 45.0, 120.0, 10.0, "CMR10"),
                        _sp("1", 49.0, 54.0, 120.0, 10.0, "CMR10"),
                    ]
                },
            ]
        }
        diag_ml: dict = {}
        typst_ml, _ = reconstruct_block_to_typst_math(
            raw_ml, body_font_size=10.0, block_id="blk_ml", guard_diagnostics_out=diag_ml
        )
        self.assertFalse(diag_ml.get("intercepted", False))
        self.assertIn("a - b = 0", typst_ml)
        self.assertIn("c - d = 1", typst_ml)

        # Fraction (a − b) / c with horizontal bar passes through (within 0.50*fs bar anchor gap)
        frac_spans = [
            _sp("a", 20.0, 25.0, 95.0, 10.0, "CMMI10"),
            _sp("−", 29.0, 35.0, 95.0, 10.0, "CMSY10"),
            _sp("b", 39.0, 44.0, 95.0, 10.0, "CMMI10"),
            _sp("c", 30.0, 35.0, 108.0, 10.0, "CMMI10"),
        ]
        hbar = [{"rect": fitz.Rect(18.0, 99.0, 46.0, 100.0)}]
        diag_fr: dict = {}
        typst_fr, _ = reconstruct_spans_to_typst_math(
            frac_spans, hbars=hbar, body_font_size=10.0, is_display=True, block_id="blk_fr", guard_diagnostics_out=diag_fr
        )
        self.assertFalse(diag_fr.get("intercepted", False))
        self.assertIn("frac(", typst_fr)

        # Subscript arithmetic w_{t+1} passes through cleanly (non-C5a subscript slice)
        raw_sub_idx = {
            "lines": [
                {
                    "spans": [
                        _sp("w", 10.0, 18.0, 100.0, 10.0, "CMMI10"),
                        _sp("t", 18.2, 22.0, 102.5, 7.0, "CMMI7"),
                        _sp("+", 22.2, 26.2, 102.5, 7.0, "CMR7"),
                        _sp("1", 26.4, 30.0, 102.5, 7.0, "CMR7"),
                        _sp("=", 34.0, 41.0, 100.0, 10.0, "CMR10"),
                        _sp("w", 45.0, 53.0, 100.0, 10.0, "CMMI10"),
                        _sp("t", 53.2, 57.0, 102.5, 7.0, "CMMI7"),
                    ]
                }
            ]
        }
        diag_sub_idx: dict = {}
        typst_sub_idx, _ = reconstruct_block_to_typst_math(
            raw_sub_idx, body_font_size=10.0, block_id="blk_wt1", guard_diagnostics_out=diag_sub_idx
        )
        self.assertFalse(diag_sub_idx.get("intercepted", False))
        self.assertTrue(bool(typst_sub_idx))

        # Subscripted function terms f_i(w_i) + g_i(x_i) pass through cleanly
        raw_fn_sum = {
            "lines": [
                {
                    "spans": [
                        _sp("f", 10.0, 15.0, 100.0, 10.0, "CMMI10"),
                        _sp("i", 15.2, 18.0, 102.5, 7.0, "CMMI7"),
                        _sp("(", 18.5, 22.0, 100.0, 10.0, "CMR10"),
                        _sp("w", 22.5, 29.5, 100.0, 10.0, "CMMI10"),
                        _sp("i", 29.7, 32.5, 102.5, 7.0, "CMMI7"),
                        _sp(")", 33.0, 36.5, 100.0, 10.0, "CMR10"),
                        _sp("+", 39.0, 46.0, 100.0, 10.0, "CMR10"),
                        _sp("g", 48.0, 53.5, 100.0, 10.0, "CMMI10"),
                        _sp("i", 53.7, 56.5, 102.5, 7.0, "CMMI7"),
                        _sp("(", 57.0, 60.5, 100.0, 10.0, "CMR10"),
                        _sp("x", 61.0, 67.0, 100.0, 10.0, "CMMI10"),
                        _sp("i", 67.2, 70.0, 102.5, 7.0, "CMMI7"),
                        _sp(")", 70.5, 74.0, 100.0, 10.0, "CMR10"),
                    ]
                }
            ]
        }
        diag_fn_sum: dict = {}
        typst_fn_sum, _ = reconstruct_block_to_typst_math(
            raw_fn_sum, body_font_size=10.0, block_id="blk_fn_sum", guard_diagnostics_out=diag_fn_sum
        )
        self.assertFalse(diag_fn_sum.get("intercepted", False))
        self.assertIn("+", typst_fn_sum)

        # Full-body math-axis `+` joining two stacked fractions passes through
        two_frac_spans = [
            _sp("a", 20.0, 25.0, 95.0, 10.0, "CMMI10"),
            _sp("b", 20.0, 25.0, 108.0, 10.0, "CMMI10"),
            _sp("+", 32.0, 39.0, 102.0, 10.0, "CMR10"),
            _sp("c", 46.0, 51.0, 95.0, 10.0, "CMMI10"),
            _sp("d", 46.0, 51.0, 108.0, 10.0, "CMMI10"),
        ]
        two_hbars = [
            {"rect": fitz.Rect(18.0, 99.0, 27.0, 100.0)},
            {"rect": fitz.Rect(44.0, 99.0, 53.0, 100.0)},
        ]
        diag_2fr: dict = {}
        typst_2fr, _ = reconstruct_spans_to_typst_math(
            two_frac_spans, hbars=two_hbars, body_font_size=10.0, is_display=True, block_id="blk_2fr", guard_diagnostics_out=diag_2fr
        )
        self.assertFalse(diag_2fr.get("intercepted", False))
        self.assertIn("frac(", typst_2fr)

    def test_04_inline_pdf_line_context_and_peel_surface_raster_fallback(self) -> None:
        # Build real PyMuPDF PDF with:
        # Line 1: "We use sensitivity 10-15 g/g in runs." (standalone 10^-15 needing base peel + line context)
        # Line 2: "Step size is y = (10-7) during eval." (parenthesized bracketed group inheritance)
        # Line 3: "Error delta is x - y = 1 overall." (ordinary baseline subtraction -> native Typst)
        pdf_bytes = _make_pdf_bytes_from_chars(
            [
                ("We use sensitivity 10", 40.0, 60.0, 10.0),
                ("-15", 136.0, 56.5, 7.0),
                ("g/g in runs.", 151.0, 60.0, 10.0),
                ("Step size is y = (", 40.0, 85.0, 10.0),
                ("10", 122.0, 85.0, 10.0),
                ("-7", 133.2, 81.5, 7.0),
                (") here.", 142.0, 85.0, 10.0),
                ("Error delta is x - y = 1 overall.", 40.0, 110.0, 10.0),
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                page = doc[0]
                pdict = page.get_text("dict")
                raw_block = pdict["blocks"][0]
                res = extract_inline_math_for_block(
                    raw_block,
                    page=page,
                    assets_dir=Path(td),
                    block_id="blk_inline",
                    body_font_size=10.0,
                    page_drawings=[],
                    imath_counter=[0],
                    allow_image_crop=False,
                )
            finally:
                doc.close()

            self.assertIsNotNone(res)
            tokenized_text, entries = res
            self.assertIn("[[IMATH_001]]", tokenized_text)
            c5a_entries = [e for e in entries if (e.get("c5a_guard") or {}).get("intercepted")]
            self.assertGreaterEqual(len(c5a_entries), 1)
            for ce in c5a_entries:
                self.assertEqual(ce["typst"], "")
                self.assertTrue(ce["use_image"])
                self.assertEqual(ce["math_status"], MathStatus.RASTER_FALLBACK.value)
                self.assertTrue(ce["math_fallback_reason"].startswith("c5a_ambiguous:"))
                self.assertTrue(ce["math_requires_verification"])
                self.assertTrue(Path(ce["asset_path"]).exists())
                self.assertGreater(Path(ce["asset_path"]).stat().st_size, 0)

            # Separate prose block with baseline subtraction x - y = 1 must NOT trigger C5a interception
            sub_block = {
                "lines": [
                    {
                        "spans": [
                            _sp("where ", 40.0, 68.0, 110.0, 10.0, "CMR10"),
                            _sp("x", 70.0, 76.0, 110.0, 10.0, "CMMI10"),
                            _sp(" − ", 78.0, 88.0, 110.0, 10.0, "CMSY10"),
                            _sp("y", 90.0, 96.0, 110.0, 10.0, "CMMI10"),
                            _sp("=", 99.0, 106.0, 110.0, 10.0, "CMR10"),
                            _sp("1", 109.0, 114.0, 110.0, 10.0, "CMR10"),
                            _sp(" holds.", 116.0, 145.0, 110.0, 10.0, "CMR10"),
                        ]
                    }
                ]
            }
            sub_res = extract_inline_math_for_block(
                sub_block,
                page=None,  # type: ignore[arg-type]
                assets_dir=Path(td),
                block_id="blk_sub_inline",
                body_font_size=10.0,
                page_drawings=[],
                imath_counter=[0],
                allow_image_crop=False,
            )
            self.assertIsNotNone(sub_res)
            _, sub_entries = sub_res
            self.assertEqual(len(sub_entries), 1)
            self.assertIsNone(sub_entries[0].get("c5a_guard"))
            self.assertEqual(sub_entries[0]["math_status"], MathStatus.NATIVE_UNVERIFIED.value)
            self.assertIn("-", sub_entries[0]["typst"])

    def test_05_str_short_no_line_context_fails_closed(self) -> None:
        # Isolated "10⁻⁶" with no other main item and no line_context_spans -> ROW_10_UI04_BASELINE_CTX
        spans = [
            _sp("10", 40.0, 50.0, 100.0, 10.0, "CMR10"),
            _sp("−", 50.5, 55.5, 96.4, 7.0, "CMSY7"),
            _sp("6", 56.0, 60.0, 96.4, 7.0, "CMR7"),
        ]
        res = evaluate_production_spans_c5a(spans, body_font_size=10.0, block_id="blk_short")
        self.assertTrue(res.intercepted)
        self.assertEqual(res.outcome, GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(res.rule_id, "ROW_10_UI04_BASELINE_CTX")

    def test_06_fb_large_raised_fails_closed_while_baseline_passes(self) -> None:
        # Raised 16pt (FB-LARGE >= 14pt): y = 3 × 10⁻⁶ -> DEFERRED_FB_LARGE_FAIL_CLOSED_AMBIGUOUS
        raised_large = [
            _sp("y", 10.0, 19.0, 100.0, 16.0, "CMMI10"),
            _sp("=", 24.0, 34.0, 100.0, 16.0, "CMR10"),
            _sp("10", 39.0, 55.0, 100.0, 16.0, "CMR10"),
            _sp("−", 56.0, 63.0, 94.0, 11.2, "CMSY7"),
            _sp("6", 64.0, 70.0, 94.0, 11.2, "CMR7"),
        ]
        res_r = evaluate_production_spans_c5a(raised_large, body_font_size=16.0, block_id="blk_lg1")
        self.assertTrue(res_r.intercepted)
        self.assertEqual(res_r.outcome, GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(res_r.rule_id, "DEFERRED_FB_LARGE_FAIL_CLOSED_AMBIGUOUS")

        # Baseline 16pt: a - b = c -> PASS_THROUGH via BASELINE_JITTER_DEADZONE = 0.03
        base_large = [
            _sp("a", 10.0, 18.0, 100.0, 16.0, "CMMI10"),
            _sp("-", 24.0, 32.0, 100.0, 16.0, "CMR10"),
            _sp("b", 38.0, 46.0, 100.0, 16.0, "CMMI10"),
            _sp("=", 52.0, 62.0, 100.0, 16.0, "CMR10"),
            _sp("c", 68.0, 76.0, 100.0, 16.0, "CMMI10"),
        ]
        res_b = evaluate_production_spans_c5a(base_large, body_font_size=16.0, block_id="blk_lg2")
        self.assertFalse(res_b.intercepted)

    def test_07_od5_u002b_ambiguous_vs_u207a_excluded_and_b2_symbolic(self) -> None:
        # Raised U+002B in B1 2×10⁺⁴ (drawn with raised ASCII '+' U+002B) -> ROW_18_OD5_RAISED_U002B_AMBIGUOUS
        u002b_spans = [
            _sp("2", 10.0, 15.0, 100.0, 10.0, "CMR10"),
            _sp("×", 17.0, 23.0, 100.0, 10.0, "CMSY10"),
            _sp("10", 25.0, 35.0, 100.0, 10.0, "CMR10"),
            _sp("+", 35.5, 40.5, 96.4, 7.0, "CMR7"),
            _sp("4", 41.0, 45.0, 96.4, 7.0, "CMR7"),
        ]
        res_plus = evaluate_production_spans_c5a(u002b_spans, body_font_size=10.0, block_id="blk_plus")
        self.assertTrue(res_plus.intercepted)
        self.assertEqual(res_plus.outcome, GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(res_plus.rule_id, "ROW_18_OD5_RAISED_U002B_AMBIGUOUS")

        # U+207A superscript plus stays Pass 2 only (NOT intercepted by C5a)
        u207a_spans = [
            _sp("2", 10.0, 15.0, 100.0, 10.0, "CMR10"),
            _sp("×", 17.0, 23.0, 100.0, 10.0, "CMSY10"),
            _sp("10", 25.0, 35.0, 100.0, 10.0, "CMR10"),
            _sp("\u207a", 35.5, 40.5, 96.4, 7.0, "CMR7"),
            _sp("4", 41.0, 45.0, 96.4, 7.0, "CMR7"),
        ]
        res_u207a = evaluate_production_spans_c5a(u207a_spans, body_font_size=10.0, block_id="blk_u207a")
        self.assertFalse(res_u207a.intercepted)

        # B2 symbolic: p -> K+nu with raised '+' (particle physics charge, non-B1 base) -> AMBIGUOUS (never REJECTED)
        sym_spans = [
            _sp("p", 10.0, 15.0, 100.0, 10.0, "CMMI10"),
            _sp("→", 18.0, 25.0, 100.0, 10.0, "CMSY10"),
            _sp("K", 28.0, 36.0, 100.0, 10.0, "CMMI10"),
            _sp("+", 36.5, 41.5, 96.4, 7.0, "CMR7"),
            _sp("ν", 42.0, 47.0, 96.4, 7.0, "CMMI7"),
        ]
        res_sym = evaluate_production_spans_c5a(sym_spans, body_font_size=10.0, block_id="blk_sym")
        self.assertTrue(res_sym.intercepted)
        self.assertEqual(res_sym.outcome, GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(res_sym.rule_id, "ROW_12_NON_B1_BASE")

    def test_08_ui05_layer2_glyph_id_uniqueness_enforced(self) -> None:
        g1 = ProdGlyphBox("g_1", "10", (10.0, 90.0, 20.0, 100.0), 100.0, 10.0, "CMR10", "blk_u")
        g2 = ProdGlyphBox("", "−", (20.5, 86.0, 25.5, 96.0), 96.4, 7.0, "CMSY7", "blk_u")
        g3 = ProdGlyphBox("g_3", "6", (26.0, 86.0, 30.0, 96.0), 96.4, 7.0, "CMR7", "blk_u")
        res_missing = evaluate_production_spans_c5a(
            [], body_font_size=10.0, block_id="blk_u", pre_built_glyphs=[g1, g2, g3]
        )
        self.assertTrue(res_missing.intercepted)
        self.assertEqual(res_missing.outcome, GuardOutcome.INSUFFICIENT_GEOMETRY.value)
        self.assertEqual(res_missing.reason, "missing_glyph_id")

        g2_dup = ProdGlyphBox("g_1", "−", (20.5, 86.0, 25.5, 96.0), 96.4, 7.0, "CMSY7", "blk_u")
        res_dup = evaluate_production_spans_c5a(
            [], body_font_size=10.0, block_id="blk_u", pre_built_glyphs=[g1, g2_dup, g3]
        )
        self.assertTrue(res_dup.intercepted)
        self.assertEqual(res_dup.outcome, GuardOutcome.AMBIGUOUS.value)
        self.assertEqual(res_dup.reason, "duplicate_glyph_id_in_region")

    def test_09_end_to_end_pdf_parser_display_c5a_crop_and_crop_unavailable(self) -> None:
        # Build a 1-page PDF with body prose + standalone centered display equation: "y = 3 x 10-6 (1)"
        doc = fitz.open()
        page = doc.new_page(width=500.0, height=400.0)
        page.insert_text((50.0, 60.0), "This section introduces a calibration constant.", fontsize=10.5, fontname="helv")
        # Centered display equation at y=130
        page.insert_text((195.0, 130.0), "y = 3 x 10", fontsize=10.5, fontname="helv")
        page.insert_text((246.0, 126.0), "-6", fontsize=7.2, fontname="helv")
        page.insert_text((420.0, 130.0), "(1)", fontsize=10.5, fontname="helv")
        page.insert_text((50.0, 200.0), "Ordinary arithmetic delta x - y = 0 works normally.", fontsize=10.5, fontname="helv")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "display_c5a_test.pdf"
            doc.save(str(src_pdf))
            doc.close()

            ir_crop = PDFParser().extract(str(src_pdf), td_p / "ws_crop", ocr_mode="off")
            c5a_eqs = [
                b for b in ir_crop.blocks
                if b.block_type == "equation" and (b.formatting or {}).get("c5a_guard", {}).get("intercepted")
            ]
            self.assertEqual(len(c5a_eqs), 1, f"Expected 1 C5a-intercepted equation block, got blocks={[(b.block_type, b.source_text, b.formatting) for b in ir_crop.blocks]}")
            eqb = c5a_eqs[0]
            self.assertEqual(eqb.formatting["math_mode"], "image_fallback")
            self.assertEqual(eqb.formatting["math_status"], MathStatus.RASTER_FALLBACK.value)
            self.assertTrue(str(eqb.formatting.get("math_fallback_reason", "")).startswith("c5a_ambiguous:"))
            self.assertTrue(eqb.formatting.get("math_requires_verification"))
            self.assertIsNotNone(eqb.asset_path)
            self.assertTrue(Path(eqb.asset_path).exists())

            # Verify crop-unavailable fail-closed surfaces RECONSTRUCTION_FAILED with raw source preserved
            with mock.patch("parsers.pdf.render_equation_crop", side_effect=RuntimeError("crop failed")):
                ir_fail = PDFParser().extract(str(src_pdf), td_p / "ws_fail", ocr_mode="off")
            fail_eqs = [
                b for b in ir_fail.blocks
                if b.block_type == "equation" and (b.formatting or {}).get("c5a_guard", {}).get("intercepted")
            ]
            self.assertEqual(len(fail_eqs), 1)
            feq = fail_eqs[0]
            self.assertEqual(feq.formatting["math_status"], MathStatus.RECONSTRUCTION_FAILED.value)
            self.assertIn("c5a_ambiguous:", feq.formatting["math_fallback_reason"])
            self.assertTrue(feq.formatting.get("math_requires_verification"))
            self.assertTrue(bool(feq.source_text.strip()))


if __name__ == "__main__":
    unittest.main()

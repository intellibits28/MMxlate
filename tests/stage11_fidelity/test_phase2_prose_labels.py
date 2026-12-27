"""Phase 2 tests: ordinary prose labels and orphan vertical-bar glyph filtering."""

from __future__ import annotations

import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    build_expression_for_region,
    extract_math_from_normalized_page,
    extract_math_from_page,
)


def _g(
    gid: str,
    text: str,
    x0: float,
    *,
    y0: float = 100.0,
    w: float = 5.0,
    font_size: float = 10.0,
    font_name: str = "Type3 (8 0 R)",
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + w, y0 + font_size),
        baseline_y=y0 + font_size - 1.5,
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _norm(glyphs: list[GlyphBox], *, body_fs: float = 10.0) -> NormalizedPageGeometry:
    meta = PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=body_fs,
    )
    return NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=())


def _chars(text: str, *, x0: float = 50.0, fs: float = 10.0, font_name: str = "Type3 (8 0 R)") -> list[GlyphBox]:
    glyphs: list[GlyphBox] = []
    x = x0
    step = 5.2 * (fs / 10.0)
    for i, ch in enumerate(text):
        if ch == " ":
            x += 2.2 * (fs / 10.0)
            continue
        glyphs.append(_g(f"c_{i}", ch, x, w=step - 0.5, font_size=fs, font_name=font_name))
        x += step
    return glyphs


class Phase2ProseLabelsTests(unittest.TestCase):
    def test_01_ordinary_two_word_labels_not_fabricated_into_symbols(self) -> None:
        sig_lbl = _chars("Sigmoid Function", fs=11.0, font_name="Type3 (8 0 R)")
        res1 = extract_math_from_normalized_page(_norm(sig_lbl, body_fs=11.0))
        self.assertEqual([r for r in res1.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        long_lbl = _chars("Long inputs", fs=6.2, font_name="Type3 (1510 0 R)")
        res2 = extract_math_from_normalized_page(_norm(long_lbl, body_fs=11.0))
        self.assertEqual([r for r in res2.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Direct builder invocation on unsplit label glyphs also blocked with traceable reason
        reg = MathRegionCandidate(
            region_id="lbl_direct",
            page_number=1,
            column_index=0,
            bbox=(50.0, 100.0, 140.0, 111.0),
            glyphs=tuple(sig_lbl),
            vector_lines=(),
            source_text="SigmoidFunction",
            is_inline=False,
        )
        direct_res = build_expression_for_region(reg, 11.0, 612.0)
        self.assertEqual(direct_res.outcome, DecisionOutcome.REJECTED.value)
        self.assertEqual(direct_res.uncertainty_reason, "prose_label_implicit_mul_fabrication")
        self.assertEqual(direct_res.source_text, "SigmoidFunction")

    def test_02_valid_math_identifiers_remain_eligible(self) -> None:
        for txt, expected in (
            ("y = sigmoid(z)", "y = op(\"sigmoid\")(z)"),
            ("p = softmax(x)", "p = op(\"softmax\")(x)"),
            ("h = ReLU(x)", "h ="),
            ("logistic(z) = 1", "op(\"logistic\")(z) = 1"),
        ):
            glyphs = _chars(txt, fs=10.0, font_name="NewCMMath-Book")
            res = extract_math_from_normalized_page(_norm(glyphs))
            accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
            self.assertEqual(len(accepted), 1, f"Expected valid identifier {txt} to be accepted")
            self.assertIn(expected, accepted[0].typst_output or "")

    def test_03_caption_vertical_bar_and_orphan_bars_blocked(self) -> None:
        cap = (
            _chars("Figure 3", x0=50.0, fs=10.0, font_name="XCharter-Roman")
            + [_g("bar", "|", 102.0, w=3.0, font_size=10.0, font_name="txsys")]
            + _chars("Illustration of pipeline", x0=110.0, fs=10.0, font_name="XCharter-Roman")
        )
        res_cap = extract_math_from_normalized_page(_norm(cap))
        self.assertEqual([r for r in res_cap.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        orphan = MathRegionCandidate(
            region_id="orphan_bar",
            page_number=1,
            column_index=0,
            bbox=(100.0, 100.0, 103.0, 110.0),
            glyphs=(_g("b1", "|", 100.0, w=3.0, font_name="txsys"),),
            vector_lines=(),
            source_text="|",
            is_inline=True,
        )
        res_orp = build_expression_for_region(orphan, 10.0, 612.0)
        self.assertEqual(res_orp.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_orp.uncertainty_reason, "orphan_vertical_bar_glyph")
        self.assertEqual(res_orp.source_text, "|")

    def test_04_real_pdfs_eliminate_sigmoid_function_long_inputs_and_orphan_bars(self) -> None:
        checks = [
            ("/sdcard/Download/15-AI-Algorithms.pdf", 14, ("S i g m o i d",)),
            ("/sdcard/Download/2502.02533v2.pdf", 5, ("L o n g", 'italic("|")')),
            ("/sdcard/Download/2602.19141v1.pdf", 3, ('italic("|")',)),
            ("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf", 8, ('italic("|")',)),
        ]
        for path_str, pno, forbidden in checks:
            p = Path(path_str)
            if not p.exists():
                continue
            with fitz.open(str(p)) as doc:
                res = extract_math_from_page(doc[pno - 1], page_number=pno)
                for reg in res.regions:
                    if reg.outcome == DecisionOutcome.ACCEPTED.value and reg.typst_output:
                        for bad in forbidden:
                            self.assertNotIn(
                                bad,
                                reg.typst_output,
                                f"Found forbidden {bad!r} in {p.name} p.{pno}: {reg.typst_output!r}",
                            )


if __name__ == "__main__":
    unittest.main()

"""Phase 1 tests: fail-closed strict pre-AST and post-AST reject gate."""

from __future__ import annotations

import json
import unittest

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    build_expression_for_region,
    evaluate_expression_post_gate,
    evaluate_region_pre_gate,
)
from processors.math_ir import MathExpression, ScriptNode, SymbolNode, SymbolStyle


def _glyph(gid: str, text: str, x0: float, *, font_name: str = "NewCMMath-Book", font_size: float = 10.0) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, 100.0, x0 + 6.0, 110.0),
        baseline_y=108.0,
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _region(rid: str, glyphs: list[GlyphBox], source_text: str | None = None) -> MathRegionCandidate:
    x0 = min(g.x0 for g in glyphs)
    x1 = max(g.x1 for g in glyphs)
    return MathRegionCandidate(
        region_id=rid,
        page_number=1,
        column_index=0,
        bbox=(x0, 100.0, x1, 110.0),
        glyphs=tuple(glyphs),
        vector_lines=(),
        source_text=source_text if source_text is not None else "".join(g.text for g in glyphs),
        is_inline=False,
    )


class Phase1StrictGateTests(unittest.TestCase):
    def test_rejects_control_characters_and_preserves_source(self) -> None:
        reg = _region("r_ctrl", [_glyph("g1", "a", 10), _glyph("g2", "\x12", 18), _glyph("g3", "b", 26)])
        res = build_expression_for_region(reg, 10.0, 600.0)
        self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
        self.assertIsNone(res.expression)
        self.assertEqual(res.source_text, "a\x12b")
        self.assertEqual(res.bbox, reg.bbox)

    def test_rejects_pua_glyphs(self) -> None:
        reg = _region("r_pua", [_glyph("g1", "\uf8ee", 10, font_name="HBIGSG+CMEX10"), _glyph("g2", "x", 18)])
        res = build_expression_for_region(reg, 10.0, 600.0)
        self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
        self.assertEqual(res.uncertainty_reason, "pua_glyph_unsupported")

    def test_rejects_publisher_mojibake_and_ligatures(self) -> None:
        for ch in ("\u00f0", "\u00bc", "\u00de", "\u00fe", "\ufb03", "\ufb04"):
            reg = _region(f"r_{ord(ch)}", [_glyph("g1", ch, 10, font_name="AdvTT99c"), _glyph("g2", "x", 18)])
            res = build_expression_for_region(reg, 10.0, 600.0)
            self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
            self.assertEqual(res.uncertainty_reason, "publisher_mojibake_glyph")

    def test_rejects_accents_and_combining_marks(self) -> None:
        for ch in ("\u0177", "a\u0302", "\u20dd"):
            reg = _region("r_acc", [_glyph("g1", ch, 10)])
            res = build_expression_for_region(reg, 10.0, 600.0)
            self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

    def test_rejects_radicals_big_ops_and_ellipsis(self) -> None:
        rad = _region("r_rad", [_glyph("g1", "\u221a", 10), _glyph("g2", "n", 18)])
        self.assertEqual(build_expression_for_region(rad, 10.0, 600.0).outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

        ell = _region("r_ell", [_glyph("g1", ".", 10), _glyph("g2", ".", 16), _glyph("g3", ".", 22)])
        self.assertEqual(build_expression_for_region(ell, 10.0, 600.0).uncertainty_reason, "unsupported_ellipsis")

        sigma_op = _region("r_sig", [_glyph("g1", "\u03a3", 10), _glyph("g2", "[", 20), _glyph("g3", "x", 28), _glyph("g4", "]", 36)])
        self.assertEqual(build_expression_for_region(sigma_op, 10.0, 600.0).uncertainty_reason, "unsupported_big_operator_sigma")

    def test_rejects_bare_underscore_and_prose_contamination(self) -> None:
        us = _region("r_us", [_glyph("g1", "_", 10, font_name="AdvTT3b"), _glyph("g2", "x", 18)])
        self.assertEqual(build_expression_for_region(us, 10.0, 600.0).outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

        prose_reg = _region(
            "r_prose",
            [_glyph(f"g{i}", ch, 10 + i * 7, font_name="TimesNewRomanPSMT") for i, ch in enumerate("thismeans")],
            source_text="this means",
        )
        # Test AST post-gate directly on prose symbols
        fake_expr = MathExpression(
            root=SymbolNode(name="because", style=SymbolStyle.UPRIGHT.value),
            display_mode="inline",
        )
        post = evaluate_expression_post_gate(prose_reg, fake_expr, 'op("because")')
        self.assertFalse(post.passed)
        self.assertEqual(post.outcome, DecisionOutcome.REJECTED.value)
        self.assertEqual(post.reason, "prose_contamination_in_ast")

    def test_rejects_pathological_script_chain_and_glyph_cap(self) -> None:
        deep = ScriptNode(
            base=SymbolNode(name="x", style=SymbolStyle.ITALIC.value),
            superscript=ScriptNode(
                base=SymbolNode(name="a", style=SymbolStyle.ITALIC.value),
                superscript=ScriptNode(
                    base=SymbolNode(name="b", style=SymbolStyle.ITALIC.value),
                    superscript=SymbolNode(name="c", style=SymbolStyle.ITALIC.value),
                ),
            ),
        )
        reg = _region("r_deep", [_glyph("g1", "x", 10)])
        post = evaluate_expression_post_gate(reg, MathExpression(root=deep, display_mode="inline"), "x^(a^(b^c))")
        self.assertFalse(post.passed)
        self.assertEqual(post.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(post.reason, "pathological_script_chain")

        huge = _region("r_huge", [_glyph(f"g{i}", "x", 10 + i * 6) for i in range(260)])
        pre = evaluate_region_pre_gate(huge)
        self.assertFalse(pre.passed)
        self.assertEqual(pre.outcome, DecisionOutcome.REJECTED.value)

    def test_accepts_clean_valid_equation(self) -> None:
        reg = _region(
            "r_ok",
            [_glyph("g1", "y", 10), _glyph("g2", "=", 20), _glyph("g3", "x", 30), _glyph("g4", "+", 40), _glyph("g5", "1", 50)],
        )
        res = build_expression_for_region(reg, 10.0, 600.0)
        self.assertEqual(res.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIsNotNone(res.expression)
        self.assertEqual(res.typst_output, "y = x + 1")


if __name__ == "__main__":
    unittest.main()

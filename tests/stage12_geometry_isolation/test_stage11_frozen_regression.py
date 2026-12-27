"""Phase 3 tests: frozen Stage 11 regression and cross-line bleed elimination."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import DecisionOutcome, extract_math_from_page
from processors.math_ir import BinaryOpNode, NumberNode, RelationNode, ScriptNode, SymbolNode
from tests.stage10_reliability.harness import run_dataset_evaluation
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR


class Stage11FrozenRegressionTests(unittest.TestCase):
    def test_01_stage11_holdout_failures_eliminated_and_correct_preserved(self) -> None:
        pdf_p196 = Path("/sdcard/Download/p196.pdf")
        pdf_calc = Path("/sdcard/Download/Calculus_for.pdf")
        if not (pdf_p196.exists() and pdf_calc.exists()):
            self.skipTest("Stage 11 holdout PDFs not available locally")

        ev = run_dataset_evaluation(
            STAGE11_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        by_id = {it["item_id"]: it for it in ev["items"]}

        # Failure A: holdout11_p196_p04_01 must reconstruct exact N_alpha = 10 (never pi 10)
        fa = by_id["holdout11_p196_p04_01"]
        self.assertFalse(fa["corrupted_typst_detected"])
        self.assertEqual(fa["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(fa["primary_typst"], "N_alpha = 10")

        # Failure B: holdout11_p196_p04_02 must reconstruct exact gamma = 2.2 (never 2 1^(. 2))
        fb = by_id["holdout11_p196_p04_02"]
        self.assertFalse(fb["corrupted_typst_detected"])
        self.assertEqual(fb["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(fb["primary_typst"], "gamma = 2.2")

        # Positive Stage 11 case preserved
        fc = by_id["holdout11_calc_p22_01"]
        self.assertEqual(fc["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(fc["primary_typst"], "X union Y")

        # Ambiguous / prose / unsupported Stage 11 controls preserved
        self.assertEqual(by_id["holdout11_calc_p22_02"]["primary_outcome"], DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(by_id["holdout11_calc_p22_03"]["primary_outcome"], "no_region_matched")
        self.assertEqual(by_id["holdout11_p196_p04_03"]["primary_outcome"], DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

    def test_02_exact_ast_structures_and_p196_band20_clean(self) -> None:
        pdf_p196 = Path("/sdcard/Download/p196.pdf")
        if not pdf_p196.exists():
            self.skipTest("p196.pdf not available locally")

        with fitz.open(str(pdf_p196)) as doc:
            res1 = extract_math_from_page(doc[3], page_number=4)
            res2 = extract_math_from_page(doc[3], page_number=4)

        # Deterministic page extraction
        self.assertEqual(
            [(r.region_id, r.outcome, r.typst_output, r.bbox) for r in res1.regions],
            [(r.region_id, r.outcome, r.typst_output, r.bbox) for r in res2.regions],
        )

        # Verify AST of Failure A region: RelationNode(=, ScriptNode(N, subscript=alpha), NumberNode("10"))
        reg_a = [r for r in res1.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "N_alpha = 10"]
        self.assertEqual(len(reg_a), 1)
        ast_a = reg_a[0].expression.root
        self.assertIsInstance(ast_a, RelationNode)
        self.assertEqual(ast_a.op, "eq")
        self.assertIsInstance(ast_a.left, ScriptNode)
        self.assertIsInstance(ast_a.left.base, SymbolNode)
        self.assertEqual(ast_a.left.base.name, "N")
        self.assertIsInstance(ast_a.left.subscript, SymbolNode)
        self.assertEqual(ast_a.left.subscript.name, "alpha")
        self.assertIsInstance(ast_a.right, NumberNode)
        self.assertEqual(ast_a.right.value, "10")
        # Ensure bbox did not bleed vertically into Band 20 fraction below
        self.assertLessEqual(reg_a[0].bbox[3], 527.0)

        # Verify AST of Failure B region: RelationNode(=, SymbolNode("gamma"), NumberNode("2.2"))
        reg_b = [
            r
            for r in res1.regions
            if r.column_index == 1 and r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "gamma = 2.2"
        ]
        self.assertEqual(len(reg_b), 1)
        ast_b = reg_b[0].expression.root
        self.assertIsInstance(ast_b, RelationNode)
        self.assertEqual(ast_b.op, "eq")
        self.assertIsInstance(ast_b.left, SymbolNode)
        self.assertEqual(ast_b.left.name, "gamma")
        self.assertIsInstance(ast_b.right, NumberNode)
        self.assertEqual(ast_b.right.value, "2.2")
        # Ensure bbox did not bleed vertically down into Band 29 circled (1) at y=613.47
        self.assertLessEqual(reg_b[0].bbox[3], 611.0)

        # Band 20 & Band 21 must never emit cross-line prose/fraction flattening
        accepted_texts = [r.typst_output or "" for r in res1.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        for bad_frag in ("pi 10", '1^(italic(".") 2)', "l e_pi s", "4 N pi", "a^N n d"):
            self.assertFalse(any(bad_frag in t for t in accepted_texts), f"Unexpected cross-line leak {bad_frag!r} in {accepted_texts}")


if __name__ == "__main__":
    unittest.main()

"""Phase 3 tests: explicit Unicode compatibility superscript/subscript decoding (no blanket NFKC)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    build_expression_for_region,
    decode_unicode_script_char,
    extract_math_from_page,
    is_supported_unicode_script_char,
    is_unmapped_unicode_compat_char,
)


_HAS_TYPST = shutil.which("typst") is not None


def _g(gid: str, text: str, x0: float, *, font_name: str = "ArialMT") -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, 100.0, x0 + 6.0, 110.0),
        baseline_y=108.0,
        font_size=10.0,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _reg(rid: str, chars: list[str]) -> MathRegionCandidate:
    glyphs = [_g(f"{rid}_{i}", ch, 20.0 + i * 7.0) for i, ch in enumerate(chars)]
    return MathRegionCandidate(
        region_id=rid,
        page_number=1,
        column_index=0,
        bbox=(20.0, 100.0, 20.0 + len(chars) * 7.0, 110.0),
        glyphs=tuple(glyphs),
        vector_lines=(),
        source_text="".join(chars),
        is_inline=False,
    )


class Phase3UnicodeScriptsTests(unittest.TestCase):
    def test_explicit_mapping_without_blanket_nfkc(self) -> None:
        self.assertEqual(decode_unicode_script_char("\u00b2"), ("superscript", "2"))
        self.assertEqual(decode_unicode_script_char("\u207b"), ("superscript", "-"))
        self.assertEqual(decode_unicode_script_char("\u1dbb"), ("superscript", "z"))
        self.assertEqual(decode_unicode_script_char("\u1d62"), ("subscript", "i"))
        self.assertEqual(decode_unicode_script_char("\u2080"), ("subscript", "0"))
        self.assertTrue(is_supported_unicode_script_char("\u207b"))

        for bad in ("\u00bd", "\u2122", "\u2103", "\u2116"):  # ½, ™, ℃, №
            self.assertIsNone(decode_unicode_script_char(bad))
            self.assertTrue(is_unmapped_unicode_compat_char(bad))
            res = build_expression_for_region(_reg(f"bad_{ord(bad)}", ["x", "=", bad]), 10.0, 600.0)
            self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
            self.assertIsNone(res.expression)

    def test_reconstructs_supported_compat_super_and_subscripts(self) -> None:
        r1 = build_expression_for_region(_reg("sq", ["x", "\u00b2"]), 10.0, 600.0)
        self.assertEqual(r1.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(r1.typst_output, "x^2")

        r2 = build_expression_for_region(_reg("sigmoid", ["\u03c3", "(", "z", ")", "=", "1", "/", "(", "1", "+", "e", "\u207b", "\u1dbb", ")"]), 10.0, 600.0)
        self.assertEqual(r2.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIn("e^(-z)", r2.typst_output or "")

        r3 = build_expression_for_region(_reg("xi", ["x", "\u1d62", "+", "w", "\u2080"]), 10.0, 600.0)
        self.assertEqual(r3.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(r3.typst_output, "x_i + w_0")

        r4 = build_expression_for_region(_reg("sub_pair", ["y", "\u2081", "+", "y", "\u2082"]), 10.0, 600.0)
        self.assertEqual(r4.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(r4.typst_output, "y_1 + y_2")

        r5 = build_expression_for_region(_reg("combined", ["a", "\u1d62", "\u00b2"]), 10.0, 600.0)
        self.assertEqual(r5.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(r5.typst_output, "a_i^2")

        r6 = build_expression_for_region(_reg("multi_sup", ["x", "\u00b9", "\u00b2"]), 10.0, 600.0)
        self.assertEqual(r6.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(r6.typst_output, "x^12")
        self.assertEqual(getattr(getattr(r6.expression.root, "superscript", None), "value", None), "12")

    def test_dangling_compat_scripts_rejected_as_ambiguous(self) -> None:
        for bad_seq in (["\u00b2", "x"], ["x", "=", "\u207b", "z"]):
            res = build_expression_for_region(_reg("dang", bad_seq), 10.0, 600.0)
            self.assertEqual(res.outcome, DecisionOutcome.AMBIGUOUS.value)
            self.assertEqual(res.uncertainty_reason, "dangling_unicode_compat_script")

    def test_real_pdf_gdocs_15ai_sigmoid_reconstructs_and_loss_stays_blocked(self) -> None:
        pdf_path = Path("/sdcard/Download/15-AI-Algorithms.pdf")
        if not pdf_path.exists():
            self.skipTest("15-AI-Algorithms.pdf not present locally")
        with fitz.open(str(pdf_path)) as doc:
            p14_res = extract_math_from_page(doc[13], page_number=14)
            accepted_p14 = [r for r in p14_res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
            sigmoid_hits = [r for r in accepted_p14 if "e^(-z)" in (r.typst_output or "")]
            self.assertGreaterEqual(len(sigmoid_hits), 1, f"Expected sigmoid on p14; got {[(r.outcome, r.typst_output, r.uncertainty_reason) for r in p14_res.regions]}")
            if _HAS_TYPST:
                with tempfile.TemporaryDirectory() as td:
                    tp = Path(td) / "sig.typ"
                    opdf = Path(td) / "sig.pdf"
                    tp.write_text(f"$ {sigmoid_hits[0].typst_output} $\n", encoding="utf-8")
                    proc = subprocess.run(["typst", "compile", str(tp), str(opdf)], capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
            # Loss function with Sigma big-op & precomposed y-hat must still be rejected
            self.assertFalse(any("Sigma" in (r.typst_output or "") for r in accepted_p14))


if __name__ == "__main__":
    unittest.main()

"""Isolated unit tests for Hybrid Layout Preservation + Reflow PoC."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import pymupdf as fitz

from engine.ir import ContentBlock, DocumentIR, MathStatus
from processors import math_ir as prod_math_ir
from processors.hybrid_layout_poc import (
    HYBRID_LAYOUT_IR_SCHEMA_VERSION,
    HYBRID_OVERRIDE_SCHEMA_VERSION,
    ElementKind,
    HybridOverrideEntry,
    HybridOverrideRegistry,
    LayoutDecision,
    LayoutPolicy,
    VerificationStatus,
    build_hybrid_document,
    build_matrix_calculus_hybrid_registry,
    compile_hybrid_pdf,
    compute_hybrid_content_hash,
    compute_hybrid_metrics,
    detect_zawgyi_or_orphan_marks,
    resolve_innermost_policy,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HybridLayoutPoCTests(unittest.TestCase):
    def test_01_ir_schema_isolated_from_math_ir_v1(self) -> None:
        self.assertEqual(HYBRID_LAYOUT_IR_SCHEMA_VERSION, "hybrid_layout_ir_v1.0")
        self.assertEqual(prod_math_ir.MATH_IR_SCHEMA_VERSION, "1.0")
        # Separate package namespace and untouched MathIR v1.0 schema contract
        self.assertNotEqual(HYBRID_LAYOUT_IR_SCHEMA_VERSION, prod_math_ir.MATH_IR_SCHEMA_VERSION)

    def test_02_innermost_wins_2level_and_3level_nesting(self) -> None:
        tbl_dec = LayoutDecision(
            policy=LayoutPolicy.PRESERVE_TABLE_STRUCTURE,
            verification_status=VerificationStatus.REFLOW_VALIDATED,
            granularity="block",
            rule_source="default_table_structure",
        )
        cell_dec = resolve_innermost_policy(
            tbl_dec,
            LayoutDecision(
                policy=LayoutPolicy.REFLOW_BURMESE,
                verification_status=VerificationStatus.REFLOW_VALIDATED,
                granularity="element",
                rule_source="innermost_table_cell_reflow",
            ),
        )
        self.assertEqual(cell_dec.policy, LayoutPolicy.REFLOW_BURMESE)
        self.assertEqual(cell_dec.overridden_parent_policy, LayoutPolicy.PRESERVE_TABLE_STRUCTURE)

        imath_dec = resolve_innermost_policy(
            cell_dec,
            LayoutDecision(
                policy=LayoutPolicy.NATIVE_TYPST_VERIFIED,
                verification_status=VerificationStatus.VERIFIED_TYPST_PROBE,
                granularity="element",
                rule_source="typst_probe",
            ),
        )
        self.assertEqual(imath_dec.policy, LayoutPolicy.NATIVE_TYPST_VERIFIED)
        self.assertEqual(imath_dec.overridden_parent_policy, LayoutPolicy.REFLOW_BURMESE)

    def test_03_override_registry_sha_and_math_distinction_guards(self) -> None:
        src_sha = "a" * 64
        wrong_sha = "b" * 64
        c_hash_neq = compute_hybrid_content_hash(
            kind="equation",
            block_id="blk_eq1",
            source_page=1,
            source_text="a ≠ b",
            math_mode="display",
            math_typst="a != b",
        )
        c_hash_eq = compute_hybrid_content_hash(
            kind="equation",
            block_id="blk_eq1",
            source_page=1,
            source_text="a = b",
            math_mode="display",
            math_typst="a = b",
        )
        self.assertNotEqual(c_hash_neq, c_hash_eq)

        c_hash_circ = compute_hybrid_content_hash(
            kind="inline_math",
            block_id="blk_p1",
            source_page=1,
            source_text="",
            token="[[IMATH_001]]",
            fallback_text="f ∘ g",
            inline_typst="f compose g",
        )
        c_hash_o = compute_hybrid_content_hash(
            kind="inline_math",
            block_id="blk_p1",
            source_page=1,
            source_text="",
            token="[[IMATH_001]]",
            fallback_text="f o g",
            inline_typst="f o g",
        )
        self.assertNotEqual(c_hash_circ, c_hash_o)

        reg = HybridOverrideRegistry(
            [
                HybridOverrideEntry(
                    override_id="ov_blk_eq1",
                    schema_version=HYBRID_OVERRIDE_SCHEMA_VERSION,
                    role="display_math",
                    source_sha256=src_sha,
                    block_id="blk_eq1",
                    content_sha256=c_hash_neq,
                    replacement="a != b",
                ),
                HybridOverrideEntry(
                    override_id="ov_el_circ",
                    schema_version=HYBRID_OVERRIDE_SCHEMA_VERSION,
                    role="inline_math",
                    source_sha256=src_sha,
                    block_id="blk_p1",
                    element_id="blk_p1:m0",
                    token="[[IMATH_001]]",
                    content_sha256=c_hash_circ,
                    replacement="f circle.small g",
                ),
            ]
        )

        # Exact match accepts
        e_ok, d_ok = reg.resolve(
            role="display_math",
            block_id="blk_eq1",
            source_sha256=src_sha,
            content_sha256=c_hash_neq,
            source_page=1,
        )
        self.assertIsNotNone(e_ok)
        self.assertEqual(d_ok.status, "accepted")

        # Source SHA mismatch rejects
        e_bad_s, d_bad_s = reg.resolve(
            role="display_math",
            block_id="blk_eq1",
            source_sha256=wrong_sha,
            content_sha256=c_hash_neq,
            source_page=1,
        )
        self.assertIsNone(e_bad_s)
        self.assertEqual(d_bad_s.status, "rejected")
        self.assertEqual(d_bad_s.reason, "source_sha256_mismatch")

        # Content SHA mismatch rejects (≠ vs = distinction preserved)
        e_bad_c, d_bad_c = reg.resolve(
            role="display_math",
            block_id="blk_eq1",
            source_sha256=src_sha,
            content_sha256=c_hash_eq,
            source_page=1,
        )
        self.assertIsNone(e_bad_c)
        self.assertEqual(d_bad_c.status, "rejected")
        self.assertEqual(d_bad_c.reason, "content_sha256_mismatch")

        # Missing metadata skips fail-closed
        e_skip, d_skip = reg.resolve(
            role="display_math",
            block_id="blk_eq1",
            source_sha256="",
            content_sha256=c_hash_neq,
            source_page=1,
        )
        self.assertIsNone(e_skip)
        self.assertEqual(d_skip.status, "skipped")

        # Element override beats block-level defaults
        e_el, d_el = reg.resolve(
            role="inline_math",
            block_id="blk_p1",
            element_id="blk_p1:m0",
            token="[[IMATH_001]]",
            source_sha256=src_sha,
            content_sha256=c_hash_circ,
            source_page=1,
        )
        self.assertIsNotNone(e_el)
        self.assertEqual(e_el.replacement, "f circle.small g")
        self.assertEqual(d_el.details["scope"], "element")

        # Read-only Matrix Calculus bridge populates entries without mutating production
        mc_reg = build_matrix_calculus_hybrid_registry()
        self.assertGreater(len(mc_reg.entries), 0)

    def test_04_display_formula_fail_closed_300dpi_fallback_and_uncertainty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "src.pdf"
            doc_pdf = fitz.open()
            pg = doc_pdf.new_page(width=400, height=500)
            pg.insert_text((50, 80), "y = m x + b", fontsize=12)
            pg.insert_text((50, 140), "2 x 10^-6", fontsize=12)
            pg.insert_text((50, 200), "A_k^T matrix", fontsize=12)
            pg.insert_text((50, 260), "[a; b]", fontsize=12)
            doc_pdf.save(str(src_pdf))
            doc_pdf.close()

            src_sha = _sha256_file(src_pdf)
            ov_hash = compute_hybrid_content_hash(
                kind="equation",
                block_id="blk_ov",
                source_page=1,
                source_text="y = m x + b",
                math_mode="display",
                math_typst="y = m x + b",
            )
            reg = HybridOverrideRegistry(
                [
                    HybridOverrideEntry(
                        override_id="test:ov_display",
                        schema_version=HYBRID_OVERRIDE_SCHEMA_VERSION,
                        role="display_math",
                        source_sha256=src_sha,
                        block_id="blk_ov",
                        content_sha256=ov_hash,
                        replacement="y = m x + b",
                    )
                ]
            )
            ir = DocumentIR(
                doc_id="synth_eq",
                title="Synthetic Eq",
                source_path=str(src_pdf),
                source_format="pdf",
                source_sha256=src_sha,
                blocks=[
                    ContentBlock(
                        block_id="blk_ov",
                        order_index=0,
                        block_type="equation",
                        source_page=1,
                        source_text="y = m x + b",
                        formatting={"math_mode": "display", "math_typst": "y = m x + b", "bbox": [45, 65, 160, 92]},
                    ),
                    ContentBlock(
                        block_id="blk_c5a",
                        order_index=1,
                        block_type="equation",
                        source_page=1,
                        source_text="2 × 10^-6",
                        formatting={
                            "math_mode": "display",
                            "math_typst": "",
                            "c5a_guard": {"intercepted": True, "reason": "c5a_intercepted_od4_option_b"},
                            "bbox": [45, 125, 160, 152],
                        },
                    ),
                    ContentBlock(
                        block_id="blk_pua",
                        order_index=2,
                        block_type="equation",
                        source_page=1,
                        source_text="\uf8f6 A \uf8f8",
                        formatting={"math_mode": "display", "math_typst": "\uf8f6 A \uf8f8", "bbox": [45, 185, 160, 212]},
                    ),
                    ContentBlock(
                        block_id="blk_2d",
                        order_index=3,
                        block_type="equation",
                        source_page=1,
                        source_text="[a; b]",
                        formatting={"math_mode": "display", "math_typst": 'mat(delim: "[", a; b)', "bbox": [45, 245, 140, 272]},
                    ),
                ],
            )
            hyb = build_hybrid_document(
                ir,
                assets_dir=td_p / "crops",
                registry=reg,
                pdf_path=src_pdf,
            )
            by_id = {b.block_id: b for b in hyb.blocks}
            self.assertEqual(by_id["blk_ov"].decision.policy, LayoutPolicy.NATIVE_TYPST_VERIFIED)
            self.assertEqual(by_id["blk_ov"].decision.verification_status, VerificationStatus.VERIFIED_OVERRIDE)

            for fid, exp_reason in (
                ("blk_c5a", "c5a_intercepted"),
                ("blk_pua", "pua_or_symbol_artifact"),
                ("blk_2d", "unverified_complex_2d_formula"),
            ):
                b = by_id[fid]
                self.assertEqual(b.decision.policy, LayoutPolicy.IMAGE_FALLBACK_300DPI)
                self.assertEqual(b.decision.verification_status, VerificationStatus.UNVERIFIED_FALLBACK)
                self.assertEqual(b.decision.reason_code, exp_reason)
                self.assertIsNotNone(b.crop_path)
                self.assertTrue(Path(b.crop_path).exists())
                self.assertEqual(b.crop_dpi, 300)

            self.assertEqual(len(hyb.uncertainty_entries), 3)

    def test_05_completeness_and_burmese_zawgyi_guards(self) -> None:
        zg, orph = detect_zawgyi_or_orphan_marks("ေဇာ္ဂ်ီ ်")
        self.assertGreater(zg, 0)
        self.assertGreater(orph, 0)

        zg_clean, orph_clean = detect_zawgyi_or_orphan_marks("ဗက်တာများပေါ်ရှိ ဒယ်ရီဗေးတစ် တွက်ချက်မှု။")
        self.assertEqual(zg_clean, 0)
        self.assertEqual(orph_clean, 0)

        # Completeness detects missing block ID
        ir = DocumentIR(
            doc_id="comp_chk",
            title="Comp",
            source_path="/tmp/none.pdf",
            source_format="pdf",
            source_sha256="c" * 64,
            blocks=[
                ContentBlock(
                    block_id="blk_1",
                    order_index=0,
                    block_type="paragraph",
                    source_page=1,
                    source_text="Hello",
                    translated_text="မင်္ဂလာပါ။",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            hyb = build_hybrid_document(ir, assets_dir=Path(td))
            metrics = compute_hybrid_metrics(hyb, source_block_ids=["blk_1", "blk_missing"])
            self.assertFalse(metrics["completeness"]["complete"])
            self.assertEqual(metrics["completeness"]["missing_blocks"], ["blk_missing"])
            self.assertTrue(metrics["gate_only_pass_prohibited"])

    def test_06_end_to_end_4element_typst_pdf_compile_and_reextract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "src.pdf"
            doc_pdf = fitz.open()
            pg = doc_pdf.new_page(width=450, height=500)
            pg.insert_text((50, 120), "F = m a", fontsize=12)
            pg.insert_text((50, 180), "A_k^T (8)", fontsize=12)
            pg.insert_text((50, 240), "2 x 10^-6", fontsize=10)
            doc_pdf.save(str(src_pdf))
            doc_pdf.close()

            src_sha = _sha256_file(src_pdf)
            ir = DocumentIR(
                doc_id="e2e_4elem",
                title="Hybrid PoC Synthetic 4-Element Test",
                source_path=str(src_pdf),
                source_format="pdf",
                source_sha256=src_sha,
                blocks=[
                    ContentBlock(
                        block_id="blk_para",
                        order_index=0,
                        block_type="paragraph",
                        source_page=1,
                        source_text="Vector [[IMATH_001]] with tolerance [[IMATH_002]].",
                        translated_text="ဗက်တာ [[IMATH_001]] ၏ ခံနိုင်ရည်အတိုင်းအတာမှာ [[IMATH_002]] ဖြစ်သည်။",
                        formatting={
                            "inline_math": [
                                {"token": "[[IMATH_001]]", "typst": "r_k", "fallback_text": "r_k"},
                                {
                                    "token": "[[IMATH_002]]",
                                    "typst": "",
                                    "fallback_text": "2 × 10^-6",
                                    "c5a_guard": {"intercepted": True, "reason": "c5a_intercepted_od4_option_b"},
                                    "bbox": [48, 226, 125, 246],
                                },
                            ]
                        },
                    ),
                    ContentBlock(
                        block_id="blk_tbl",
                        order_index=1,
                        block_type="table",
                        source_page=1,
                        source_text="| Symbol | Description |\n| --- | --- |\n| [[IMATH_003]] | State vector |",
                        translated_text="| သင်္ကေတ | ရှင်းလင်းချက် |\n| --- | --- |\n| [[IMATH_003]] | အခြေအနေ ဗက်တာ (State vector) ဖြစ်ပြီး ဆဲလ်အတွင်း စာကြောင်းလိုက် စီးဆင်းနိုင်သည် |",
                        formatting={
                            "inline_math": [
                                {"token": "[[IMATH_003]]", "typst": "A_k", "fallback_text": "A_k"}
                            ]
                        },
                    ),
                    ContentBlock(
                        block_id="blk_eq_native",
                        order_index=2,
                        block_type="equation",
                        source_page=1,
                        source_text="F = m a",
                        formatting={"math_mode": "display", "math_typst": "F = m a", "bbox": [48, 106, 120, 126]},
                    ),
                    ContentBlock(
                        block_id="blk_eq_fb",
                        order_index=3,
                        block_type="equation",
                        source_page=1,
                        source_text="A_k^T (8)",
                        formatting={"math_mode": "display", "math_typst": "", "math_status": MathStatus.RASTER_FALLBACK.value, "bbox": [48, 166, 130, 186]},
                    ),
                ],
            )
            hyb = build_hybrid_document(ir, assets_dir=td_p / "assets", pdf_path=src_pdf)
            out_pdf = td_p / "out.pdf"
            render_res = compile_hybrid_pdf(
                hyb,
                typ_path=td_p / "out.typ",
                pdf_path=out_pdf,
                root_dir=td_p,
                raster_dir=td_p / "pages",
            )
            self.assertTrue(out_pdf.exists())
            self.assertGreater(len(render_res["page_pngs_300dpi"]), 0)
            metrics = compute_hybrid_metrics(
                hyb,
                source_block_ids=["blk_para", "blk_tbl", "blk_eq_native", "blk_eq_fb"],
                compiled_pdf_path=out_pdf,
            )
            self.assertTrue(metrics["completeness"]["complete"])
            self.assertEqual(metrics["completeness"]["tables_preserved"], 1)
            self.assertEqual(metrics["completeness"]["table_cells_reflowed"], 4)
            self.assertEqual(metrics["formulas"]["display_native_probe"], 1)
            self.assertEqual(metrics["formulas"]["display_fallback"], 1)
            self.assertEqual(metrics["formulas"]["inline_native_probe"], 2)
            self.assertEqual(metrics["formulas"]["inline_fallback"], 1)
            self.assertTrue(metrics["burmese_readability"]["unicode_clean"])
            self.assertGreater(metrics["burmese_readability"]["compiled_pdf_myanmar_chars"], 20)


if __name__ == "__main__":
    unittest.main()

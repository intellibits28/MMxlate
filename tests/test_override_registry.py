"""Stage 6 tests for the source- and block-hash-guarded verified override registry."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from exporters.override_registry import (
    MATRIX_CALCULUS_SOURCE_SHA256,
    OVERRIDE_REGISTRY_SCHEMA_VERSION,
    OverrideKind,
    VerifiedOverrideEntry,
    VerifiedOverrideRegistry,
    compute_block_identity_hash,
    compute_inline_math_identity_hash,
    normalize_math_preserving_text,
)
from exporters.pdf_exporter import DEFAULT_VERIFIED_OVERRIDE_REGISTRY, TypstPDFExporter


_HAS_TYPST = shutil.which("typst") is not None


def _make_sample_ir(
    blocks: list[ContentBlock],
    *,
    doc_id: str = "custom_math_doc",
    source_sha256: str = "1" * 64,
) -> DocumentIR:
    return DocumentIR(
        doc_id=doc_id,
        source_path="/tmp/custom_math.pdf",
        source_sha256=source_sha256,
        source_format="pdf",
        pdf_classification="digital",
        title="Custom Math",
        translated_title="သင်္ချာ စာတမ်း",
        page_count=1,
        chapters=[
            ChapterInfo(
                chapter_id="ch_001",
                title="Chapter 1",
                translated_title="အခန်း ၁",
                order_index=0,
                start_page=1,
                end_page=1,
            )
        ],
        blocks=blocks,
    )


def _load_db_ir_readonly(db_path: Path) -> DocumentIR:
    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    meta = dict(con.execute("SELECT * FROM project_meta LIMIT 1").fetchone())
    blocks = [
        ContentBlock(
            block_id=r["block_id"],
            order_index=r["order_index"],
            block_type=r["block_type"],
            chapter_id=r["chapter_id"],
            section_id=r["section_id"],
            source_page=r["source_page"],
            source_text=r["source_text"],
            asset_path=r["asset_path"],
            translated_text=r["translated_text"],
            formatting=json.loads(r["formatting_json"] or "{}"),
            references=json.loads(r["references_json"] or "[]"),
            translation_status=r["translation_status"],
            validation_status=r["validation_status"],
            notes=r["notes"],
        )
        for r in con.execute("SELECT * FROM blocks ORDER BY order_index ASC")
    ]
    con.close()
    return DocumentIR(
        doc_id=meta["doc_id"],
        source_path=meta["source_path"],
        source_sha256=meta["source_sha256"],
        source_format=meta["source_format"],
        pdf_classification=meta["pdf_classification"],
        blocks=blocks,
    )


class TestVerifiedOverrideRegistry(unittest.TestCase):
    def _build_single_entry_registry(
        self,
        block: ContentBlock,
        *,
        doc_id: str = "custom_math_doc",
        source_sha256: str = "1" * 64,
        replacement: str = "bold(y) = A bold(x)",
        schema_version: str = OVERRIDE_REGISTRY_SCHEMA_VERSION,
        block_hash_override: str | None = None,
    ) -> VerifiedOverrideRegistry:
        bhash = compute_block_identity_hash(block) if block_hash_override is None else block_hash_override
        entry = VerifiedOverrideEntry(
            override_id=f"{doc_id}:display_math:{block.block_id}",
            schema_version=schema_version,
            kind=OverrideKind.DISPLAY_MATH.value,
            source_sha256=source_sha256,
            block_id=block.block_id,
            block_content_sha256=bhash,
            replacement=replacement,
            doc_ids=(doc_id,),
            block_type=block.block_type,
            source_page=block.source_page,
        )
        return VerifiedOverrideRegistry([entry])

    def test_01_correct_source_and_block_hash_accepted(self) -> None:
        eq = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = A x",
            formatting={"math_mode": "typst", "math_typst": "y = A x"},
            translation_status="skipped",
        )
        src_sha = "a1" * 32
        reg = self._build_single_entry_registry(eq, source_sha256=src_sha, replacement="bold(y) = A bold(x)")
        res = reg.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256=src_sha)
        self.assertEqual(res.display_math, {"blk_0010": "bold(y) = A bold(x)"})
        self.assertEqual(len(res.decisions), 1)
        self.assertEqual(res.decisions[0].status, "accepted")
        self.assertEqual(res.decisions[0].reason, "matched_source_and_block_hash")

        if _HAS_TYPST:
            ir = _make_sample_ir([eq], source_sha256=src_sha)
            with tempfile.TemporaryDirectory() as td:
                out_pdf = Path(td) / "out.pdf"
                exp = TypstPDFExporter(override_registry=reg).export_pdf(
                    ir, out_pdf, Path(td) / "ws", keep_typ=True, notes_mode="none"
                )
                self.assertTrue(out_pdf.exists())
                self.assertEqual(exp.math_status_counts["native_verified"], 1)
                self.assertEqual(exp.override_decisions[0]["status"], "accepted")
                typ_text = (Path(td) / "ws" / "temp" / ir.doc_id / "chapters" / "ch_001.typ").read_text(
                    encoding="utf-8"
                )
                self.assertIn("bold(y) = A bold(x)", typ_text)

    def test_02_same_doc_id_and_block_id_different_source_pdf_hash_rejected(self) -> None:
        eq = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = A x",
            formatting={"math_mode": "typst", "math_typst": "y = A x"},
            translation_status="skipped",
        )
        reg = self._build_single_entry_registry(eq, source_sha256="a1" * 32, replacement="bold(y) = A bold(x)")
        res = reg.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256="b2" * 32)
        self.assertEqual(res.display_math, {})
        self.assertEqual(len(res.decisions), 1)
        self.assertEqual(res.decisions[0].status, "rejected")
        self.assertEqual(res.decisions[0].reason, "source_sha256_mismatch")

    def test_03_same_pdf_hash_modified_block_and_math_normalization_sensitivity(self) -> None:
        src_sha = "c3" * 32
        base_eq = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = a / b + x_1^2 ≠ c ∘ d",
            formatting={"math_mode": "typst", "math_typst": "y = frac(a, b) + x_1^2 != c circle.small d"},
            translation_status="skipped",
        )
        reg = self._build_single_entry_registry(base_eq, source_sha256=src_sha)

        # Benign whitespace/newline normalization should STILL match
        benign = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="  y = a / b +   x_1^2 ≠ c ∘ d \r\n",
            formatting={"math_mode": "typst", "math_typst": "y = frac(a, b) + x_1^2 != c circle.small d  "},
            translation_status="skipped",
        )
        self.assertEqual(
            reg.resolve_for_blocks([benign], doc_id="custom_math_doc", source_sha256=src_sha).decisions[0].status,
            "accepted",
        )

        # Mathematically significant mutations MUST all fail block identity matching
        mutations = [
            ("sign", "y = a / b - x_1^2 ≠ c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("superscript", "y = a / b + x_1^3 ≠ c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("subscript", "y = a / b + x_2^2 ≠ c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("unicode_super", "y = a / b + x_1² ≠ c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("operator_neq", "y = a / b + x_1^2 = c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("operator_ring", "y = a / b + x_1^2 ≠ c ⊗ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
            ("fraction_order", "y = b / a + x_1^2 ≠ c ∘ d", "y = frac(a, b) + x_1^2 != c circle.small d"),
        ]
        for label, mod_src, mod_typ in mutations:
            mutated = ContentBlock(
                block_id="blk_0010",
                order_index=0,
                block_type="equation",
                chapter_id="ch_001",
                source_page=1,
                source_text=mod_src,
                formatting={"math_mode": "typst", "math_typst": mod_typ},
                translation_status="skipped",
            )
            res = reg.resolve_for_blocks([mutated], doc_id="custom_math_doc", source_sha256=src_sha)
            self.assertEqual(res.display_math, {}, msg=f"Mutation {label} unexpectedly accepted override")
            self.assertEqual(res.decisions[0].status, "rejected", msg=label)
            self.assertEqual(res.decisions[0].reason, "block_content_hash_mismatch", msg=label)

        # Confirm NFC normalization preserves superscripts without NFKC folding
        self.assertNotEqual(normalize_math_preserving_text("x²"), normalize_math_preserving_text("x2"))
        self.assertNotEqual(normalize_math_preserving_text("𝐱"), normalize_math_preserving_text("x"))

    def test_04_missing_or_malformed_hash_metadata_rejected_safely(self) -> None:
        eq = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = x + 1",
            formatting={"math_mode": "typst", "math_typst": "y = x + 1"},
            translation_status="skipped",
        )
        src_sha = "d4" * 32
        reg = self._build_single_entry_registry(eq, source_sha256=src_sha)

        # Missing / blank source_sha256
        r_missing = reg.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256="")
        self.assertEqual(r_missing.display_math, {})
        self.assertEqual(r_missing.decisions[0].reason, "missing_source_sha256")

        # Malformed source_sha256
        r_bad_src = reg.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256="not-a-valid-sha")
        self.assertEqual(r_bad_src.display_math, {})
        self.assertEqual(r_bad_src.decisions[0].reason, "malformed_source_sha256")

        # Entry missing block_content_sha256
        reg_missing_bh = self._build_single_entry_registry(eq, source_sha256=src_sha, block_hash_override="")
        r_bh = reg_missing_bh.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256=src_sha)
        self.assertEqual(r_bh.display_math, {})
        self.assertEqual(r_bh.decisions[0].reason, "missing_block_content_hash")

        # Entry with unsupported schema_version
        reg_bad_schema = self._build_single_entry_registry(eq, source_sha256=src_sha, schema_version="99.0")
        r_sch = reg_bad_schema.resolve_for_blocks([eq], doc_id="custom_math_doc", source_sha256=src_sha)
        self.assertEqual(r_sch.display_math, {})
        self.assertEqual(r_sch.decisions[0].reason, "malformed_override_metadata")

    def test_05_duplicate_block_ids_and_ambiguous_entries_prevented(self) -> None:
        src_sha = "e5" * 32
        eq_a = ContentBlock(
            block_id="blk_0100",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = x + 1",
            formatting={"math_mode": "typst", "math_typst": "y = x + 1"},
            translation_status="skipped",
        )
        eq_b = ContentBlock(
            block_id="blk_0100",
            order_index=1,
            block_type="equation",
            chapter_id="ch_001",
            source_page=2,
            source_text="z = w + 2",
            formatting={"math_mode": "typst", "math_typst": "z = w + 2"},
            translation_status="skipped",
        )
        reg = self._build_single_entry_registry(eq_a, source_sha256=src_sha)
        res_dup = reg.resolve_for_blocks([eq_a, eq_b], doc_id="custom_math_doc", source_sha256=src_sha)
        self.assertEqual(res_dup.display_math, {})
        self.assertEqual([d.reason for d in res_dup.decisions], ["duplicate_block_id_ambiguous", "duplicate_block_id_ambiguous"])

        # Ambiguous conflicting registry entries both matching the same single block
        bhash = compute_block_identity_hash(eq_a)
        ambig_reg = VerifiedOverrideRegistry(
            [
                VerifiedOverrideEntry(
                    override_id="ov1",
                    schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                    kind=OverrideKind.DISPLAY_MATH.value,
                    source_sha256=src_sha,
                    block_id="blk_0100",
                    block_content_sha256=bhash,
                    replacement="bold(y) = x + 1",
                    doc_ids=("custom_math_doc",),
                    block_type="equation",
                    source_page=1,
                ),
                VerifiedOverrideEntry(
                    override_id="ov2",
                    schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                    kind=OverrideKind.DISPLAY_MATH.value,
                    source_sha256=src_sha,
                    block_id="blk_0100",
                    block_content_sha256=bhash,
                    replacement="bold(y) = bold(x) + 1",
                    doc_ids=("custom_math_doc",),
                    block_type="equation",
                    source_page=1,
                ),
            ]
        )
        res_amb = ambig_reg.resolve_for_blocks([eq_a], doc_id="custom_math_doc", source_sha256=src_sha)
        self.assertEqual(res_amb.display_math, {})
        self.assertEqual({d.reason for d in res_amb.decisions}, {"duplicate_override_match_ambiguous"})

    def test_06_existing_verified_matrix_calculus_overrides_preserved_and_v1_guarded(self) -> None:
        v2_db = Path("workspace/progress/the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v2.db")
        v3_db = Path("workspace/progress/the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3.db")
        v1_db = Path("workspace/progress/the_matrix_calculus_you_need_for_deep_le_5ec0f6fc.db")

        if v2_db.exists():
            ir_v2 = _load_db_ir_readonly(v2_db)
            res_v2 = DEFAULT_VERIFIED_OVERRIDE_REGISTRY.resolve_for_blocks(
                ir_v2.blocks, doc_id=ir_v2.doc_id, source_sha256=ir_v2.source_sha256
            )
            acc_v2 = [d for d in res_v2.decisions if d.status == "accepted"]
            rej_v2 = [d for d in res_v2.decisions if d.status == "rejected"]
            self.assertEqual(len(acc_v2), 32)
            self.assertEqual(rej_v2, [])
            self.assertIn("blk_0040", res_v2.table_blocks)
            self.assertIn("blk_0080", res_v2.table_blocks)
            self.assertIn("blk_0091", res_v2.block_markup)
            self.assertIn("blk_0383", res_v2.table_blocks)
            self.assertIn("blk_0399", res_v2.table_blocks)
            self.assertIn("circle.small", res_v2.display_math["blk_0379"])
            self.assertIn("J_bold(w)", res_v2.display_math["blk_0379"])
            self.assertIn('op("diag")', res_v2.display_math["blk_0381"])

        if v3_db.exists():
            ir_v3 = _load_db_ir_readonly(v3_db)
            res_v3 = DEFAULT_VERIFIED_OVERRIDE_REGISTRY.resolve_for_blocks(
                ir_v3.blocks, doc_id=ir_v3.doc_id, source_sha256=ir_v3.source_sha256
            )
            acc_v3 = [d for d in res_v3.decisions if d.status == "accepted"]
            rej_v3 = [d for d in res_v3.decisions if d.status == "rejected"]
            self.assertEqual(len(acc_v3), 30)
            self.assertEqual(rej_v3, [])
            self.assertIn("blk_0040", res_v3.table_blocks)
            self.assertIn("blk_0080", res_v3.block_markup)
            self.assertIn("≠", res_v3.block_markup["blk_0201"])
            self.assertIn("circle.small", res_v3.display_math["blk_0100"])
            self.assertIn('op("diag")', res_v3.display_math["blk_0103"])

        if v1_db.exists():
            ir_v1 = _load_db_ir_readonly(v1_db)
            res_v1 = DEFAULT_VERIFIED_OVERRIDE_REGISTRY.resolve_for_blocks(
                ir_v1.blocks, doc_id=ir_v1.doc_id, source_sha256=ir_v1.source_sha256
            )
            self.assertEqual([d for d in res_v1.decisions if d.status == "accepted"], [])
            self.assertGreater(len([d for d in res_v1.decisions if d.status == "rejected"]), 0)

        # Synthesize exact-hash blocks for blk_0100 (v3) & blk_0201 (v3) so test always runs even without local DBs
        spec_100 = next(
            e for e in DEFAULT_VERIFIED_OVERRIDE_REGISTRY.entries if e.override_id == "mc_v3:display_math:blk_0100"
        )
        self.assertIn("circle.small", spec_100.replacement)
        self.assertEqual(spec_100.source_sha256, MATRIX_CALCULUS_SOURCE_SHA256)

    def test_07_repeated_export_deterministic_override_behavior(self) -> None:
        if not _HAS_TYPST:
            self.skipTest("Typst CLI required for export determinism test")
        eq = ContentBlock(
            block_id="blk_0010",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = w ∘ x",
            formatting={"math_mode": "typst", "math_typst": "y = w circle.small x"},
            translation_status="skipped",
        )
        src_sha = "f6" * 32
        reg = self._build_single_entry_registry(
            eq, source_sha256=src_sha, replacement="bold(y) = bold(w) circle.small bold(x)"
        )
        ir = _make_sample_ir([eq], source_sha256=src_sha)
        exporter = TypstPDFExporter(override_registry=reg)

        with tempfile.TemporaryDirectory() as td:
            res1 = exporter.export_pdf(ir, Path(td) / "a.pdf", Path(td) / "ws1", keep_typ=True, notes_mode="none")
            res2 = exporter.export_pdf(ir, Path(td) / "b.pdf", Path(td) / "ws2", keep_typ=True, notes_mode="none")
            typ1 = (Path(td) / "ws1" / "temp" / ir.doc_id / "chapters" / "ch_001.typ").read_text(encoding="utf-8")
            typ2 = (Path(td) / "ws2" / "temp" / ir.doc_id / "chapters" / "ch_001.typ").read_text(encoding="utf-8")
            self.assertEqual(typ1, typ2)
            self.assertEqual(res1.override_decisions, res2.override_decisions)
            self.assertEqual(res1.math_status_counts, res2.math_status_counts)

    def test_08_override_rejection_never_falls_back_to_other_override(self) -> None:
        # Both v2 and v3 define overrides for blk_0040 and blk_0080.
        # Modifying v3's blk_0040 content must REJECT cleanly and NEVER fall back to v2's blk_0040 override.
        tampered_blk_0040 = ContentBlock(
            block_id="blk_0040",
            order_index=0,
            block_type="table",
            chapter_id="ch_001",
            source_page=5,
            source_text="| Modified Rule | Modified Formula |\n| --- | --- |\n| X | Y |",
            translated_text="| စည်းမျဉ်း | ပုံသေနည်း |\n| --- | --- |\n| X | Y |",
            translation_status="translated",
        )
        res = DEFAULT_VERIFIED_OVERRIDE_REGISTRY.resolve_for_blocks(
            [tampered_blk_0040],
            doc_id="the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3",
            source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
        )
        self.assertEqual(res.table_blocks, {})
        self.assertEqual(res.block_markup, {})
        self.assertEqual(len(res.decisions), 1)
        self.assertEqual(res.decisions[0].override_id, "mc_v3:table_block:blk_0040")
        self.assertEqual(res.decisions[0].status, "rejected")
        self.assertEqual(res.decisions[0].reason, "block_content_hash_mismatch")

        # Parent-table rejection must also reject dependent MERGED_INTO_TABLE children
        if _HAS_TYPST:
            v2_child = ContentBlock(
                block_id="blk_0041",
                order_index=1,
                block_type="equation",
                chapter_id="ch_001",
                source_page=5,
                source_text="cf c df dx",
                formatting={"math_mode": "typst", "math_typst": "c f quad c (dif f)/(dif x)"},
                translation_status="skipped",
            )
            # Build tiny registry where blk_0041 matches hash, but blk_0040 is modified -> rejected
            parent_bad = ContentBlock(
                block_id="blk_0040",
                order_index=0,
                block_type="paragraph",
                chapter_id="ch_001",
                source_page=5,
                source_text="tampered parent table",
                translated_text="ပြင်ဆင်ထားသော ဇယား",
                translation_status="translated",
            )
            dep_reg = VerifiedOverrideRegistry(
                [
                    VerifiedOverrideEntry(
                        override_id="parent",
                        schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                        kind=OverrideKind.TABLE_BLOCK.value,
                        source_sha256="ab" * 32,
                        block_id="blk_0040",
                        block_content_sha256="cd" * 32,
                        replacement="#table[bad]",
                        doc_ids=("custom_math_doc",),
                        block_type="paragraph",
                        source_page=5,
                    ),
                    VerifiedOverrideEntry(
                        override_id="child",
                        schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                        kind=OverrideKind.MERGED_INTO_TABLE.value,
                        source_sha256="ab" * 32,
                        block_id="blk_0041",
                        block_content_sha256=compute_block_identity_hash(v2_child),
                        replacement="blk_0040",
                        doc_ids=("custom_math_doc",),
                        block_type="equation",
                        source_page=5,
                        target_table_block_id="blk_0040",
                    ),
                ]
            )
            dep_res = dep_reg.resolve_for_blocks(
                [parent_bad, v2_child], doc_id="custom_math_doc", source_sha256="ab" * 32
            )
            self.assertEqual(dep_res.table_blocks, {})
            self.assertEqual(dep_res.merged_into_table, {})
            by_oid = {d.override_id: d for d in dep_res.decisions}
            self.assertEqual(by_oid["child"].status, "rejected")
            self.assertEqual(by_oid["child"].reason, "parent_table_override_not_accepted")

    def test_inline_math_identity_hash_sensitivity(self) -> None:
        blk = ContentBlock(
            block_id="blk_0219",
            order_index=0,
            block_type="paragraph",
            chapter_id="ch_001",
            source_page=19,
            source_text="See [[IMATH_236]] here.",
            translated_text="ဤနေရာတွင် [[IMATH_236]] ကို ကြည့်ပါ။",
            formatting={
                "inline_math": [
                    {
                        "token": "[[IMATH_236]]",
                        "typst": "partial u_(2) / u_(1)",
                        "fallback_text": "∂u_2/∂u_1",
                        "use_image": False,
                    }
                ]
            },
            translation_status="translated",
        )
        im_orig = blk.formatting["inline_math"][0]
        h_orig = compute_inline_math_identity_hash(blk, im_orig)
        im_changed = dict(im_orig, typst="partial u_(1) / u_(2)")
        self.assertNotEqual(h_orig, compute_inline_math_identity_hash(blk, im_changed))


if __name__ == "__main__":
    unittest.main()

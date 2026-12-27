"""Regression tests for Stage 3 math fidelity safeguards and structural math QA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf as fitz

from engine.ir import (
    SCHEMA_VERSION,
    ChapterInfo,
    ContentBlock,
    DocumentIR,
    MathStatus,
    StateStore,
    get_math_status,
    has_explicit_raster_fallback,
    set_math_status,
)
from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import PDFParser
from qa.completeness import check_completeness
from qa.structure import _check_typst_math_fidelity, check_structure


def _make_equation_pdf(pdf_path: Path, text: str = "y = f(x) + (a / b) - c   (1)") -> None:
    """Create a minimal 1-page digital PDF containing body prose and a centered equation line."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "1. Introduction", fontsize=16)
    page.insert_text(
        (72, 160),
        "Consider a standard linear model used in optimization and matrix calculus over vector inputs.",
        fontsize=11,
    )
    page.insert_text((210, 210), text, fontsize=12)
    doc.save(str(pdf_path))
    doc.close()


def _base_doc(
    blocks: list[ContentBlock],
    *,
    source_path: str = "/tmp/dummy.pdf",
    doc_id: str = "doc_stage3_test",
) -> DocumentIR:
    return DocumentIR(
        doc_id=doc_id,
        source_path=source_path,
        source_sha256="a" * 64,
        source_format="pdf",
        pdf_classification="digital",
        title="Stage 3 Test",
        translated_title="အဆင့် ၃ စမ်းသပ်ချက်",
        page_count=1,
        chapters=[
            ChapterInfo(
                chapter_id="ch_001",
                title="Introduction",
                translated_title="နိဒါန်း",
                order_index=0,
                start_page=1,
                end_page=1,
            )
        ],
        blocks=blocks,
    )


class TestMathStatusMetadataAndCompat(unittest.TestCase):
    def test_set_and_get_math_status_defaults_and_provenance(self) -> None:
        fmt_unverified: dict[str, object] = {}
        set_math_status(fmt_unverified, MathStatus.NATIVE_UNVERIFIED)
        self.assertEqual(get_math_status(fmt_unverified), "native_unverified")
        self.assertTrue(fmt_unverified["math_requires_verification"])

        fmt_verified: dict[str, object] = {"math_fallback_reason": "stale"}
        set_math_status(fmt_verified, MathStatus.NATIVE_VERIFIED)
        self.assertEqual(get_math_status(fmt_verified), "native_verified")
        self.assertFalse(fmt_verified["math_requires_verification"])
        self.assertNotIn("math_fallback_reason", fmt_verified)

        fmt_fb: dict[str, object] = {"bbox": [10.0, 20.0, 120.0, 50.0]}
        set_math_status(fmt_fb, MathStatus.RASTER_FALLBACK, reason="typst_compile_rejected")
        self.assertTrue(has_explicit_raster_fallback(fmt_fb, source_page=1))
        self.assertFalse(has_explicit_raster_fallback({"math_status": "raster_fallback"}))

        with self.assertRaises(ValueError):
            set_math_status({}, "not_a_valid_state")

    def test_v2_v3_legacy_blocks_and_sqlite_roundtrip_without_schema_migration(self) -> None:
        legacy_eq = ContentBlock(
            block_id="blk_legacy_eq",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = x + 1",
            formatting={"math_mode": "typst", "math_typst": "y = x + 1"},
            translation_status="skipped",
            notes="Legacy v2/v3 equation without math_status",
        )
        new_eq = ContentBlock(
            block_id="blk_new_eq",
            order_index=1,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="z = a / b",
            formatting=set_math_status(
                {"math_mode": "typst", "math_typst": "z = frac(a, b)"},
                MathStatus.NATIVE_UNVERIFIED,
            ),
            translation_status="skipped",
            notes="New equation with explicit math_status",
        )
        ir = _base_doc([legacy_eq, new_eq])

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "state.db"
            with StateStore(db_path) as store:
                self.assertEqual(store.get_schema_version(), SCHEMA_VERSION)
                store.upsert_document(ir)
                loaded = store.load_document()

            by_id = {b.block_id: b for b in loaded.blocks}
            self.assertIsNone(get_math_status(by_id["blk_legacy_eq"].formatting))
            self.assertEqual(get_math_status(by_id["blk_new_eq"].formatting), "native_unverified")
            self.assertTrue(by_id["blk_new_eq"].formatting["math_requires_verification"])

            comp = check_completeness(loaded)
            self.assertEqual(comp.math_status_summary["counts"]["unspecified"], 1)
            self.assertEqual(comp.math_status_summary["counts"]["native_unverified"], 1)
            self.assertFalse(comp.math_status_summary["semantic_verification_performed"])


class TestExtractionAndExporterMathSafeguards(unittest.TestCase):
    def test_native_typst_compile_remains_native_unverified_not_verified(self) -> None:
        blocks = [
            ContentBlock(
                block_id="h1",
                order_index=0,
                block_type="heading",
                chapter_id="ch_001",
                source_page=1,
                source_text="Intro",
                translated_text="နိဒါန်း",
                formatting={"heading_level": 1},
                translation_status="translated",
            ),
            ContentBlock(
                block_id="eq_native",
                order_index=1,
                block_type="equation",
                chapter_id="ch_001",
                source_page=1,
                source_text="y = x + 1",
                formatting=set_math_status(
                    {"math_mode": "typst", "math_typst": "y = x + 1"},
                    MathStatus.NATIVE_UNVERIFIED,
                ),
                translation_status="skipped",
                notes="Structured math equation",
            ),
        ]
        ir = _base_doc(blocks)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            out_pdf = Path(td) / "out.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_pdf, ws, notes_mode="none")
            self.assertTrue(out_pdf.exists())
            self.assertEqual(res.math_status_counts["native_unverified"], 1)
            self.assertEqual(res.math_status_counts["native_verified"], 0)

    def test_rejected_typst_expression_uses_source_preserving_raster_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_pdf = td_path / "src.pdf"
            _make_equation_pdf(src_pdf, "y = f(x) + 1")

            eq_blk = ContentBlock(
                block_id="eq_bad_probe",
                order_index=1,
                block_type="equation",
                chapter_id="ch_001",
                source_page=1,
                source_text="y = f(x) + 1",
                formatting={
                    "math_mode": "typst",
                    "math_typst": "nonexistent_typst_macro_xyz(x)",
                    "bbox": [160.0, 200.0, 320.0, 235.0],
                },
                translation_status="skipped",
                notes="Structured math equation",
            )
            ir = _base_doc([eq_blk], source_path=str(src_pdf))
            out_pdf = td_path / "out_fallback.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_pdf, td_path / "ws", keep_typ=True, notes_mode="none")

            self.assertTrue(out_pdf.exists())
            self.assertEqual(eq_blk.formatting["math_status"], "raster_fallback")
            self.assertEqual(eq_blk.formatting["math_fallback_reason"], "typst_compile_rejected")
            self.assertTrue(eq_blk.formatting["math_requires_verification"])
            self.assertEqual(res.math_status_counts["raster_fallback"], 1)
            self.assertEqual(res.equation_images_embedded, 1)
            self.assertTrue(
                any(
                    ev.get("block_id") == "eq_bad_probe" and ev.get("math_status") == "raster_fallback"
                    for ev in res.math_fallback_events
                )
            )
            ch_typ = (td_path / "ws" / "temp" / ir.doc_id / "chapters" / "ch_001.typ").read_text(encoding="utf-8")
            self.assertIn("#image(", ch_typ)
            self.assertNotIn("Math reconstruction failed", ch_typ)

    def test_missing_source_region_marks_reconstruction_failed_without_silent_downgrade(self) -> None:
        eq_blk = ContentBlock(
            block_id="eq_no_src",
            order_index=1,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="J = d f / d x",
            formatting={"math_mode": "typst", "math_typst": "bad_macro_xyz(x)"},
            translation_status="skipped",
            notes="Equation with missing source PDF",
        )
        ir = _base_doc([eq_blk], source_path="/nonexistent/missing_source.pdf")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fallback_events: list[dict[str, object]] = []
            typ_src, stats = TypstPDFExporter().render_typst_source(
                ir,
                td_path,
                failed_math_keys={"display:eq_no_src"},
                notes_mode="none",
                fallback_events=fallback_events,
            )
            self.assertEqual(eq_blk.formatting["math_status"], "reconstruction_failed")
            self.assertTrue(eq_blk.formatting["math_requires_verification"])
            self.assertIn("typst_compile_rejected", eq_blk.formatting["math_fallback_reason"])
            self.assertEqual(stats["math_reconstruction_failed"], 1)
            self.assertIn("Math reconstruction failed", typ_src)
            self.assertIn("J = d f / d x", typ_src)
            self.assertEqual(fallback_events[0]["math_status"], "reconstruction_failed")

    def test_pdf_parser_empty_typst_reconstruction_falls_back_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_pdf = td_path / "eq_src.pdf"
            _make_equation_pdf(src_pdf)

            # 0) Native reconstruction succeeds -> native_unverified (never native_verified)
            ir_native = PDFParser().extract(str(src_pdf), td_path / "assets_native")
            eqs_native = [b for b in ir_native.blocks if b.block_type == "equation"]
            self.assertTrue(eqs_native)
            fmt_native = eqs_native[0].formatting or {}
            self.assertEqual(fmt_native.get("math_mode"), "typst")
            self.assertEqual(fmt_native.get("math_status"), "native_unverified")
            self.assertTrue(fmt_native.get("math_requires_verification"))

            # 1) Empty reconstruction with valid crop -> raster_fallback
            with (
                mock.patch("parsers.pdf.reconstruct_block_to_typst_math", return_value=("", "y = f(x) + (a / b) - c")),
                mock.patch("parsers.pdf.reconstruct_region_to_typst_math", return_value=("", "")),
            ):
                ir_crop = PDFParser().extract(str(src_pdf), td_path / "assets_crop")
            eqs_crop = [b for b in ir_crop.blocks if b.block_type == "equation"]
            self.assertTrue(eqs_crop)
            fmt_crop = eqs_crop[0].formatting or {}
            self.assertEqual(fmt_crop.get("math_mode"), "image_fallback")
            self.assertEqual(fmt_crop.get("math_status"), "raster_fallback")
            self.assertEqual(fmt_crop.get("math_fallback_reason"), "native_typst_reconstruction_empty")
            self.assertTrue(fmt_crop.get("math_requires_verification"))
            self.assertTrue(eqs_crop[0].asset_path and Path(eqs_crop[0].asset_path).exists())

            # 2) Empty reconstruction with failing crop -> reconstruction_failed
            with (
                mock.patch("parsers.pdf.reconstruct_block_to_typst_math", return_value=("", "y = f(x) + (a / b) - c")),
                mock.patch("parsers.pdf.reconstruct_region_to_typst_math", return_value=("", "")),
                mock.patch("parsers.pdf.render_equation_crop", side_effect=RuntimeError("crop failed")),
            ):
                ir_fail = PDFParser().extract(str(src_pdf), td_path / "assets_fail")
            eqs_fail = [b for b in ir_fail.blocks if b.block_type == "equation"]
            self.assertTrue(eqs_fail)
            fmt_fail = eqs_fail[0].formatting or {}
            self.assertEqual(fmt_fail.get("math_status"), "reconstruction_failed")
            self.assertEqual(
                fmt_fail.get("math_fallback_reason"),
                "native_typst_reconstruction_empty_and_crop_unavailable",
            )
            self.assertTrue(fmt_fail.get("math_requires_verification"))
            self.assertTrue(eqs_fail[0].source_text.strip())


class TestMathFidelityQAGates(unittest.TestCase):
    def test_completeness_qa_distinguishes_explicit_fallback_vs_unexplained_digital_crop(self) -> None:
        heading = ContentBlock(
            block_id="h1",
            order_index=0,
            block_type="heading",
            chapter_id="ch_001",
            source_page=1,
            source_text="Intro",
            translated_text="နိဒါန်း",
            translation_status="translated",
        )
        unexplained = ContentBlock(
            block_id="eq_unexplained",
            order_index=1,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = x^2",
            asset_path="/tmp/fake_unexplained.png",
            formatting={"math_mode": "image_fallback"},
            translation_status="skipped",
            notes="Accidental unexplained crop",
        )
        rep_err = check_completeness(_base_doc([heading, unexplained]))
        self.assertEqual(rep_err.status, "failed")
        self.assertIn("cropped_equation_image_on_digital_pdf", [e["code"] for e in rep_err.errors])

        explicit = ContentBlock(
            block_id="eq_explicit",
            order_index=1,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = x^2",
            asset_path="/tmp/fake_explicit.png",
            formatting=set_math_status(
                {"math_mode": "image_fallback", "bbox": [10.0, 20.0, 100.0, 50.0]},
                MathStatus.RASTER_FALLBACK,
                reason="typst_compile_rejected",
                requires_verification=True,
            ),
            translation_status="skipped",
            notes="Source-preserving fallback",
        )
        rep_warn = check_completeness(_base_doc([heading, explicit]))
        self.assertNotEqual(rep_warn.status, "failed")
        self.assertNotIn("cropped_equation_image_on_digital_pdf", [e["code"] for e in rep_warn.errors])
        self.assertIn("explicit_math_raster_fallback", [w["code"] for w in rep_warn.warnings])
        self.assertTrue(any(m["block_id"] == "eq_explicit" for m in rep_warn.manual_review_items))
        self.assertEqual(rep_warn.math_status_summary["counts"]["raster_fallback"], 1)
        self.assertEqual(rep_warn.math_status_summary["requires_verification_count"], 1)

        failed_eq = ContentBlock(
            block_id="eq_failed",
            order_index=2,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="y = f(x)",
            formatting=set_math_status(
                {"math_mode": "display"},
                MathStatus.RECONSTRUCTION_FAILED,
                reason="typst_compile_rejected; source_crop_unavailable",
                requires_verification=True,
            ),
            translation_status="skipped",
            notes="Preserved failed source",
        )
        rep_rf = check_completeness(_base_doc([heading, failed_eq]))
        self.assertIn("math_reconstruction_failed", [w["code"] for w in rep_rf.warnings])
        self.assertEqual(rep_rf.math_status_summary["counts"]["reconstruction_failed"], 1)

    def test_structural_math_fidelity_checks_and_no_false_positives_on_verified_overrides(self) -> None:
        from exporters import pdf_exporter as pe

        self.assertIn("unbalanced_math_delimiters", [c for c, _ in _check_typst_math_fidelity("(a + b")])
        self.assertIn("unbalanced_math_delimiters", [c for c, _ in _check_typst_math_fidelity("frac(a, b))")])
        self.assertIn("empty_math_fraction", [c for c, _ in _check_typst_math_fidelity("frac(, b)")])
        self.assertIn("empty_math_fraction", [c for c, _ in _check_typst_math_fidelity("a / ")])
        self.assertIn("incomplete_math_script", [c for c, _ in _check_typst_math_fidelity("x^")])
        self.assertIn("incomplete_math_script", [c for c, _ in _check_typst_math_fidelity("x_()")])
        self.assertIn("corrupted_matrix_structure", [c for c, _ in _check_typst_math_fidelity("mat(1, 2; 3)")])

        # Valid math including half-open interval
        self.assertEqual(_check_typst_math_fidelity("x in [0, 1) union (1, 2]"), [])
        self.assertEqual(_check_typst_math_fidelity("sum_(i=1)^n frac(x_i, n)"), [])

        # All verified overrides in pdf_exporter must have 0 structural fidelity issues
        for dict_name in (
            "_VERIFIED_IMATH_TYPST",
            "_VERIFIED_DISPLAY_MATH",
            "_VERIFIED_V3_IMATH_TYPST",
            "_VERIFIED_V3_DISPLAY_MATH",
        ):
            overrides = getattr(pe, dict_name)
            for k, v in overrides.items():
                self.assertEqual(
                    _check_typst_math_fidelity(str(v)),
                    [],
                    msg=f"Unexpected fidelity issue in {dict_name}[{k}]",
                )

    def test_check_structure_reports_math_fidelity_summary_honestly(self) -> None:
        bad_eq = ContentBlock(
            block_id="eq_bad_struct",
            order_index=0,
            block_type="equation",
            chapter_id="ch_001",
            source_page=1,
            source_text="f(x) = a / ",
            formatting=set_math_status(
                {"math_mode": "typst", "math_typst": "f(x) = frac(a, )"},
                MathStatus.NATIVE_UNVERIFIED,
            ),
            translation_status="skipped",
            notes="Broken fraction",
        )
        res = check_structure(_base_doc([bad_eq]))
        self.assertEqual(res["status"], "failed")
        summary = res["math_fidelity_summary"]
        self.assertFalse(summary["structural_checks_passed"])
        self.assertGreaterEqual(summary["structural_issue_count"], 1)
        self.assertFalse(summary["semantic_verification_performed"])
        self.assertEqual(summary["math_status_counts"]["native_unverified"], 1)
        self.assertIn("empty_math_fraction", [e["code"] for e in res["equation_issues"]])


if __name__ == "__main__":
    unittest.main()

"""Stage 4 synthetic PDF math regression suite (end-to-end extraction, export, and QA)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz

from engine.ir import ContentBlock, DocumentIR, MathStatus, set_math_status
from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import PDFParser
from qa.completeness import check_completeness
from qa.structure import _check_typst_math_fidelity, check_structure


_HAS_TYPST = shutil.which("typst") is not None
_HAS_TESSERACT = shutil.which("tesseract") is not None

_IMATH_RE = re.compile(r"\[\[IMATH_\d+\]\]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_MATH_SYM_RE = re.compile(
    r"[±×÷≤≥≠≈≡∞∑∏∫∂∇√∈∉⊂⊃∪∩→←↔⇒⇔∀∃αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ]"
)


def _count_dark_pixels(img_path: Path, threshold: int = 220) -> int:
    """Count non-white ink pixels in a raster image to detect blank/misaligned crops."""
    pix = fitz.Pixmap(str(img_path))
    samples = pix.samples
    step = pix.n
    if step >= 3:
        return sum(
            1
            for i in range(0, len(samples), step)
            if samples[i] < threshold or samples[i + 1] < threshold or samples[i + 2] < threshold
        )
    return sum(1 for i in range(0, len(samples), step) if samples[i] < threshold)


def _compile_typst_source_pdf(typ_body: str, out_pdf: Path) -> None:
    """Compile a synthetic Typst document to a digital PDF with real 2D math layout."""
    typ_path = out_pdf.with_suffix(".typ")
    typ_path.write_text(typ_body, encoding="utf-8")
    subprocess.run(
        ["typst", "compile", str(typ_path), str(out_pdf)],
        check=True,
        capture_output=True,
        text=True,
    )


def _populate_mock_burmese_translations(ir: DocumentIR) -> None:
    """Populate strict Myanmar Unicode translations preserving tokens, numbers, and math symbols."""
    ir.translated_title = ir.translated_title or "သင်္ချာ စမ်းသပ်ချက် စာတမ်း"
    for ch in ir.chapters:
        ch.translated_title = ch.translated_title or "အခန်း ၁ - သင်္ချာ စမ်းသပ်ချက်"

    _burmese_tags = ("က", "ခ", "ဂ", "ဃ", "င", "စ", "ဆ", "ဇ", "ဈ", "ည")
    prose_idx = 0
    for blk in ir.blocks:
        if blk.translation_status == "skipped" or blk.block_type in (
            "equation",
            "figure",
            "image",
            "code",
            "header",
            "footer",
        ):
            continue
        src = (blk.source_text or "").strip()
        if not src:
            blk.translation_status = "skipped"
            blk.notes = "Empty source block"
            continue

        tag = _burmese_tags[prose_idx % len(_burmese_tags)]
        prose_idx += 1
        tokens = _IMATH_RE.findall(src)
        stripped = _IMATH_RE.sub(" ", src)
        nums = _NUM_RE.findall(stripped)
        syms = sorted(set(_MATH_SYM_RE.findall(stripped)))

        extras: list[str] = []
        if tokens:
            extras.append(" နှင့် ".join(tokens))
        if nums:
            extras.append("ကိန်းဂဏန်း (" + "၊ ".join(nums) + ")")
        if syms:
            extras.append("သင်္ကေတ (" + " ".join(syms) + ")")
        suffix = (" — " + "၊ ".join(extras)) if extras else ""

        if blk.block_type == "heading":
            blk.translated_text = f"သင်္ချာ ခေါင်းစဉ် ({tag}){suffix}".strip()
        elif blk.block_type == "list":
            lead_m = re.match(r"^\s*(\d+\.|[•\-])\s+", src)
            prefix = f"{lead_m.group(1)} " if lead_m else "- "
            blk.translated_text = f"{prefix}စာရင်းအချက်အလက် ({tag}) မြန်မာဘာသာပြန် ဖြစ်ပါသည်။{suffix}"
        elif blk.block_type == "table":
            blk.translated_text = src
        else:
            blk.translated_text = f"ဤစာပိုဒ် ({tag}) သည် မြန်မာဘာသာဖြင့် ဘာသာပြန်ဆိုထားသော စာသားဖြစ်ပါသည်။{suffix}"
        blk.translation_status = "translated"


def _maybe_record_artifacts(
    fixture_name: str,
    src_pdf: Path,
    out_pdf: Path,
    ir: DocumentIR,
    export_res: Any,
    comp_rep: Any,
    struct_rep: dict[str, Any],
) -> None:
    """Optionally persist inspectable artifacts when MMXLATE_STAGE4_ARTIFACT_DIR is set."""
    art_root_raw = os.environ.get("MMXLATE_STAGE4_ARTIFACT_DIR", "").strip()
    if not art_root_raw:
        return
    art_root = Path(art_root_raw)
    f_dir = art_root / fixture_name
    f_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_pdf, f_dir / "source.pdf")
    shutil.copy2(out_pdf, f_dir / "exported_mm.pdf")

    rendered_pages: list[str] = []
    with fitz.open(str(out_pdf)) as doc:
        for idx, pg in enumerate(doc, start=1):
            pix = pg.get_pixmap(dpi=150, alpha=False)
            p_png = f_dir / f"exported_page_{idx:02d}.png"
            pix.save(str(p_png))
            rendered_pages.append(str(p_png))

    crop_copies: list[dict[str, Any]] = []
    crops_dir = f_dir / "crops"
    for blk in ir.blocks:
        if blk.block_type == "equation" and blk.asset_path and Path(blk.asset_path).exists():
            crops_dir.mkdir(parents=True, exist_ok=True)
            dst = crops_dir / f"{blk.block_id}_{Path(blk.asset_path).name}"
            shutil.copy2(blk.asset_path, dst)
            crop_copies.append(
                {
                    "block_id": blk.block_id,
                    "source_page": blk.source_page,
                    "math_status": (blk.formatting or {}).get("math_status"),
                    "path": str(dst),
                    "dark_pixels": _count_dark_pixels(dst),
                }
            )

    summary_path = art_root / "stage4_summary.json"
    existing: dict[str, Any] = {}
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
    existing[fixture_name] = {
        "source_pdf": str(f_dir / "source.pdf"),
        "exported_pdf": str(f_dir / "exported_mm.pdf"),
        "exported_pages": rendered_pages,
        "equation_crops": crop_copies,
        "pdf_classification": ir.pdf_classification,
        "export_math_status_counts": export_res.math_status_counts,
        "export_fallback_events": export_res.math_fallback_events,
        "completeness_status": comp_rep.status,
        "completeness_math_summary": comp_rep.math_status_summary,
        "completeness_errors": comp_rep.errors,
        "completeness_warnings": comp_rep.warnings,
        "structure_status": struct_rep["status"],
        "structure_math_summary": struct_rep["math_fidelity_summary"],
    }
    summary_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


@unittest.skipUnless(_HAS_TYPST, "Typst CLI is required for end-to-end PDF regression suite")
class TestSyntheticMathRegressionSuite(unittest.TestCase):
    """End-to-end PDF -> IR -> Typst PDF -> Completeness QA -> Structural QA suite."""

    def _run_full_pipeline(
        self,
        fixture_name: str,
        src_pdf: Path,
        work_dir: Path,
        *,
        ocr_mode: str = "off",
        ocr_dpi: int = 200,
        tamper_ir: Callable[[DocumentIR], None] | None = None,
    ) -> tuple[DocumentIR, Any, Any, dict[str, Any], Path]:
        ir = PDFParser().extract(
            str(src_pdf),
            work_dir / "extract",
            ocr_mode=ocr_mode,
            ocr_dpi=ocr_dpi,
        )
        _populate_mock_burmese_translations(ir)
        if tamper_ir is not None:
            tamper_ir(ir)
        out_pdf = work_dir / f"{fixture_name}_mm.pdf"
        export_res = TypstPDFExporter().export_pdf(
            ir,
            out_pdf,
            work_dir / "export_ws",
            keep_typ=True,
            notes_mode="none",
        )
        comp_rep = check_completeness(ir)
        struct_rep = check_structure(ir, output_pdf_path=out_pdf)
        _maybe_record_artifacts(fixture_name, src_pdf, out_pdf, ir, export_res, comp_rep, struct_rep)
        return ir, export_res, comp_rep, struct_rep, out_pdf

    def test_fixture_01_inline_and_display_digital(self) -> None:
        typ = """#set page(width: 595pt, height: 842pt, margin: 72pt)
#set text(size: 11pt)
#text(size: 16pt, weight: "bold")[1. Inline and Display Math]
#v(14pt)
For scalar $x_i$ and step $alpha$, compute $f(x_i) = alpha x_i^2 + beta$ using partial derivatives.
#v(14pt)
$ y = f(x) + g(x) quad (1) $
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_01.pdf"
            _compile_typst_source_pdf(typ, src_pdf)
            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_01_inline_and_display", src_pdf, td_p / "run"
            )
            self.assertEqual(ir.pdf_classification, "digital")
            self.assertTrue(out_pdf.exists() and out_pdf.stat().st_size > 0)
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertGreaterEqual(len(eqs), 1)
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertEqual(fmt.get("math_status"), MathStatus.NATIVE_UNVERIFIED.value)
                self.assertTrue(fmt.get("math_requires_verification"))
                self.assertIsNotNone(eq.source_page)
                self.assertTrue(isinstance(fmt.get("bbox"), list) and len(fmt["bbox"]) == 4)
            inline_entries = [
                im
                for b in ir.blocks
                for im in ((b.formatting or {}).get("inline_math") or [])
                if isinstance(im, dict)
            ]
            self.assertGreaterEqual(len(inline_entries), 1)
            for im in inline_entries:
                self.assertEqual(im.get("math_status"), MathStatus.NATIVE_UNVERIFIED.value)
                self.assertTrue(im.get("math_requires_verification"))
            self.assertEqual(exp.math_status_counts["native_verified"], 0)
            self.assertGreaterEqual(exp.math_status_counts["native_unverified"], 1)
            self.assertNotEqual(comp.status, "failed")
            self.assertNotIn("cropped_equation_image_on_digital_pdf", [e["code"] for e in comp.errors])
            self.assertNotEqual(struct["status"], "failed")
            self.assertFalse(struct["math_fidelity_summary"]["semantic_verification_performed"])

    def test_fixture_02_fractions_and_nested_fractions(self) -> None:
        typ = """#set page(width: 595pt, height: 842pt, margin: 72pt)
#set text(size: 11pt)
#text(size: 16pt, weight: "bold")[2. Fractions and Nested Fractions]
#v(14pt)
Evaluating simple and nested division forms in multivariable calculus:
#v(14pt)
$ y = frac(partial f, partial x) + frac(1, 2) quad (1) $
#v(14pt)
Now divide a ratio by another scalar parameter:
#v(14pt)
$ z = frac(frac(a, b), c) quad (2) $
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_02.pdf"
            _compile_typst_source_pdf(typ, src_pdf)
            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_02_fractions_nested", src_pdf, td_p / "run"
            )
            self.assertTrue(out_pdf.exists())
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertEqual(len(eqs), 2)
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertIn(fmt.get("math_status"), (MathStatus.NATIVE_UNVERIFIED.value, MathStatus.RASTER_FALLBACK.value))
                self.assertTrue(fmt.get("math_requires_verification"))
                self.assertTrue(isinstance(fmt.get("bbox"), list) and len(fmt["bbox"]) == 4)
            self.assertEqual(comp.errors, [])
            self.assertNotEqual(struct["status"], "failed")

    def test_fixture_03_scripts_delimiters_and_intervals(self) -> None:
        typ = """#set page(width: 595pt, height: 842pt, margin: 72pt)
#set text(size: 11pt)
#text(size: 16pt, weight: "bold")[3. Scripts, Nested Delimiters, and Intervals]
#v(14pt)
Let weights $w_j^t$ and vectors $x_i^2$ range over the interval $x in [0, 1) union (1, 2]$.
#v(14pt)
$ S = ((a^2 + [b_2 + \\{c_3^k\\}])) quad (1) $
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_03.pdf"
            _compile_typst_source_pdf(typ, src_pdf)
            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_03_scripts_delimiters_intervals", src_pdf, td_p / "run"
            )
            self.assertTrue(out_pdf.exists())
            self.assertEqual(comp.errors, [])
            self.assertNotEqual(struct["status"], "failed")
            self.assertEqual(struct["math_fidelity_summary"]["structural_issue_count"], 0)
            self.assertTrue(struct["math_fidelity_summary"]["structural_checks_passed"])

            # Verify zero false positives on canonical valid interval/script expressions
            self.assertEqual(_check_typst_math_fidelity("x in [0, 1) union (1, 2]"), [])
            self.assertEqual(_check_typst_math_fidelity("((a_1^2 + [b_2 + {c_3^k}]))"), [])

            # Verify structural QA catches real defects (no false negatives)
            self.assertIn("unbalanced_math_delimiters", [c for c, _ in _check_typst_math_fidelity("((a + b)")])
            self.assertIn("empty_math_fraction", [c for c, _ in _check_typst_math_fidelity("frac(a, )")])
            self.assertIn("incomplete_math_script", [c for c, _ in _check_typst_math_fidelity("x_i^")])

    def test_fixture_04_matrices_empty_cells_and_jagged_fallback(self) -> None:
        typ = """#set page(width: 595pt, height: 842pt, margin: 72pt)
#set text(size: 11pt)
#text(size: 16pt, weight: "bold")[4. Matrices and Controlled Raster Fallback]
#v(14pt)
First consider a sparse diagonal matrix with empty off-diagonal cells:
#v(14pt)
$ J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1) $
#v(14pt)
Second consider the activation derivative expression:
#v(14pt)
$ h(x) = sigma(x) + 1 quad (2) $
"""
        # Confirm sparse empty-cell matrix passes structural QA while jagged matrix fails
        self.assertEqual(_check_typst_math_fidelity('mat(delim: "[", a, , 0; , b, ; 0, , c)'), [])
        self.assertIn("corrupted_matrix_structure", [c for c, _ in _check_typst_math_fidelity("mat(1, 2, 3; 4, 5)")])

        def _force_second_eq_probe_reject(ir: DocumentIR) -> None:
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertEqual(len(eqs), 2)
            eqs[1].formatting["math_typst"] = "invalid_macro_for_fallback_test(x)"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_04.pdf"
            _compile_typst_source_pdf(typ, src_pdf)
            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_04_matrices_and_fallback",
                src_pdf,
                td_p / "run",
                tamper_ir=_force_second_eq_probe_reject,
            )
            self.assertTrue(out_pdf.exists())
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            fb_eq = eqs[1]
            self.assertEqual((fb_eq.formatting or {}).get("math_mode"), "image_fallback")
            self.assertEqual((fb_eq.formatting or {}).get("math_status"), MathStatus.RASTER_FALLBACK.value)
            self.assertEqual((fb_eq.formatting or {}).get("math_fallback_reason"), "typst_compile_rejected")
            self.assertTrue((fb_eq.formatting or {}).get("math_requires_verification"))
            self.assertTrue(fb_eq.asset_path and Path(fb_eq.asset_path).exists())
            self.assertGreater(_count_dark_pixels(Path(fb_eq.asset_path)), 30)

            # Fallback event counts match cleanly without duplication
            self.assertEqual(exp.math_status_counts["raster_fallback"], 1)
            self.assertEqual(len(exp.math_fallback_events), 1)
            self.assertEqual(comp.errors, [])
            self.assertIn("explicit_math_raster_fallback", [w["code"] for w in comp.warnings])
            self.assertEqual(comp.math_status_summary["counts"]["raster_fallback"], 1)
            self.assertEqual(len(comp.math_status_summary["fallback_events"]), 1)
            self.assertNotEqual(struct["status"], "failed")
            self.assertEqual(struct["math_fidelity_summary"]["math_status_counts"]["raster_fallback"], 1)
            self.assertEqual(len(struct["math_fidelity_summary"]["fallback_events"]), 1)

            # Confirm unexplained digital raster crop STILL triggers error (no QA weakening)
            unexplained_ir = DocumentIR(
                doc_id="unexplained_chk",
                source_path=str(src_pdf),
                source_sha256="b" * 64,
                source_format="pdf",
                pdf_classification="digital",
                chapters=ir.chapters,
                blocks=[
                    ContentBlock(
                        block_id="blk_raw_crop",
                        order_index=0,
                        block_type="equation",
                        chapter_id=ir.chapters[0].chapter_id,
                        source_page=1,
                        source_text="h(x) = s(x) + 1",
                        asset_path=fb_eq.asset_path,
                        formatting={"math_mode": "image_fallback"},
                        translation_status="skipped",
                    )
                ],
            )
            unexplained_comp = check_completeness(unexplained_ir)
            self.assertIn("cropped_equation_image_on_digital_pdf", [e["code"] for e in unexplained_comp.errors])

    def test_fixture_05_multiline_and_aligned_equations(self) -> None:
        typ = """#set page(width: 595pt, height: 842pt, margin: 72pt)
#set text(size: 11pt)
#text(size: 16pt, weight: "bold")[5. Multi-line Aligned Equations]
#v(14pt)
Aligned system of two equations in gradient computation:
#v(14pt)
$ f(x) &= a x + b \
  g(x) &= c x + d quad (1) $
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_05.pdf"
            _compile_typst_source_pdf(typ, src_pdf)
            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_05_multiline_aligned", src_pdf, td_p / "run"
            )
            self.assertTrue(out_pdf.exists())
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertGreaterEqual(len(eqs), 1)
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertIn(fmt.get("math_status"), (MathStatus.NATIVE_UNVERIFIED.value, MathStatus.RASTER_FALLBACK.value))
                self.assertTrue(fmt.get("math_requires_verification"))
                self.assertEqual(eq.source_page, 1)
                self.assertTrue(isinstance(fmt.get("bbox"), list) and len(fmt["bbox"]) == 4)
            self.assertEqual(comp.errors, [])
            self.assertNotEqual(struct["status"], "failed")

    @unittest.skipUnless(_HAS_TESSERACT, "Tesseract OCR CLI is required for scanned PDF regression fixture")
    def test_fixture_06_scanned_image_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Render vector page to high-contrast PNG and embed as image-only scanned PDF
            tmp_vec = td_p / "vec_src.pdf"
            doc_v = fitz.open()
            pg_v = doc_v.new_page(width=595, height=842)
            pg_v.insert_text((72, 100), "Chapter 1: Calculus Basics", fontsize=18)
            pg_v.insert_text(
                (72, 150),
                "This paragraph explains how gradient descent updates parameters using derivatives.",
                fontsize=12,
            )
            pg_v.insert_text((190, 220), "y = (a + b) / (c + d)   (1)", fontsize=14)
            pg_v.insert_text(
                (72, 290),
                "Notice how the denominator remains positive during optimization training steps.",
                fontsize=12,
            )
            doc_v.save(str(tmp_vec))
            doc_v.close()

            with fitz.open(str(tmp_vec)) as dv:
                scan_png = td_p / "scan_p1.png"
                dv[0].get_pixmap(dpi=200, alpha=False).save(str(scan_png))

            src_pdf = td_p / "fixture_06_scanned.pdf"
            doc_s = fitz.open()
            pg_s = doc_s.new_page(width=595, height=842)
            pg_s.insert_image(pg_s.rect, filename=str(scan_png))
            doc_s.save(str(src_pdf))
            doc_s.close()

            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_06_scanned_ocr",
                src_pdf,
                td_p / "run",
                ocr_mode="auto",
                ocr_dpi=200,
            )
            self.assertTrue(out_pdf.exists())
            self.assertEqual(ir.pdf_classification, "scanned")
            self.assertEqual((ir.metadata or {}).get("ocr_summary", {}).get("ocr_pages_processed"), [1])
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertGreaterEqual(len(eqs), 1)
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertEqual(fmt.get("math_status"), MathStatus.SOURCE_PRESERVED.value)
                self.assertTrue(fmt.get("math_requires_verification"))
                self.assertEqual(fmt.get("source_page"), 1)
                self.assertTrue(eq.asset_path and Path(eq.asset_path).exists())
                self.assertGreater(_count_dark_pixels(Path(eq.asset_path)), 30)
            self.assertNotIn("cropped_equation_image_on_digital_pdf", [e["code"] for e in comp.errors])
            self.assertEqual(comp.errors, [])
            self.assertEqual(exp.math_status_counts["source_preserved"], len(eqs))
            self.assertEqual(struct["math_fidelity_summary"]["math_status_counts"]["source_preserved"], len(eqs))

    def test_fixture_07_rotated_90_and_270_pages(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_07_rot.pdf"
            doc = fitz.open()
            for pg_idx, rot in enumerate((90, 270), start=1):
                pg = doc.new_page(width=595, height=842)
                pg.insert_text((72, 110), f"Section {pg_idx}: Rotated Equations", fontsize=16)
                pg.insert_text(
                    (72, 155),
                    f"Consider a rotated page ({rot} deg) with prose and a centered equation for verification.",
                    fontsize=11,
                )
                pg.insert_text((200, 220), f"y_{pg_idx} = f(x) + (a / b)   ({pg_idx})", fontsize=12)
                pg.set_rotation(rot)
            doc.save(str(src_pdf))
            doc.close()

            def _force_both_rot_fallbacks(ir: DocumentIR) -> None:
                eqs = [b for b in ir.blocks if b.block_type == "equation"]
                self.assertEqual(len(eqs), 2)
                for eq in eqs:
                    eq.formatting["math_typst"] = "invalid_rotated_probe_macro(x)"

            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_07_rotated_90_270",
                src_pdf,
                td_p / "run",
                tamper_ir=_force_both_rot_fallbacks,
            )
            self.assertTrue(out_pdf.exists())
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertEqual([b.source_page for b in eqs], [1, 2])
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertEqual(fmt.get("math_status"), MathStatus.RASTER_FALLBACK.value)
                self.assertEqual(fmt.get("math_fallback_reason"), "typst_compile_rejected")
                self.assertTrue(fmt.get("math_requires_verification"))
                self.assertTrue(eq.asset_path and Path(eq.asset_path).exists())
                # Proves compute_safe_equation_clip_rect rotation mapping captured real ink (not blank)
                self.assertGreater(_count_dark_pixels(Path(eq.asset_path)), 300)
            self.assertEqual(exp.math_status_counts["raster_fallback"], 2)
            self.assertEqual(len(exp.math_fallback_events), 2)
            self.assertEqual(comp.errors, [])
            self.assertEqual(
                sum(1 for w in comp.warnings if w["code"] == "explicit_math_raster_fallback"),
                2,
            )
            self.assertEqual(len(struct["math_fidelity_summary"]["fallback_events"]), 2)
            self.assertNotEqual(struct["status"], "failed")

    def test_fixture_08_nondefault_cropbox_and_combined_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pdf = td_p / "fixture_08_cropbox.pdf"
            doc = fitz.open()
            for pg_idx, rot in enumerate((0, 90), start=1):
                pg = doc.new_page(width=650, height=900)
                pg.insert_text((110, 140), f"Section {pg_idx}: Cropped Page", fontsize=16)
                pg.insert_text(
                    (110, 185),
                    "Consider a PDF with non-default CropBox margins and a display formula inside.",
                    fontsize=11,
                )
                pg.insert_text((210, 240), f"z_{pg_idx} = x^2 + y^2   ({pg_idx})", fontsize=12)
                pg.set_cropbox(fitz.Rect(50, 60, 600, 840))
                if rot:
                    pg.set_rotation(rot)
            doc.save(str(src_pdf))
            doc.close()

            def _force_cropbox_fallbacks(ir: DocumentIR) -> None:
                eqs = [b for b in ir.blocks if b.block_type == "equation"]
                self.assertEqual(len(eqs), 2)
                for eq in eqs:
                    eq.formatting["math_typst"] = "invalid_cropbox_probe_macro(z)"

            ir, exp, comp, struct, out_pdf = self._run_full_pipeline(
                "fixture_08_cropbox_and_rot90",
                src_pdf,
                td_p / "run",
                tamper_ir=_force_cropbox_fallbacks,
            )
            self.assertTrue(out_pdf.exists())
            eqs = [b for b in ir.blocks if b.block_type == "equation"]
            self.assertEqual([b.source_page for b in eqs], [1, 2])
            for eq in eqs:
                fmt = eq.formatting or {}
                self.assertEqual(fmt.get("math_status"), MathStatus.RASTER_FALLBACK.value)
                self.assertTrue(fmt.get("source_bbox"))
                self.assertTrue(eq.asset_path and Path(eq.asset_path).exists())
                self.assertGreater(_count_dark_pixels(Path(eq.asset_path)), 300)
            self.assertEqual(exp.math_status_counts["raster_fallback"], 2)
            self.assertEqual(comp.errors, [])
            self.assertNotEqual(struct["status"], "failed")

            # Also verify no silent plain-text downgrade when source PDF is unavailable
            missing_blk = ContentBlock(
                block_id="eq_missing_pdf",
                order_index=0,
                block_type="equation",
                chapter_id="ch_001",
                source_page=1,
                source_text="z_1 = x^2 + y^2",
                formatting={"math_mode": "typst", "math_typst": "invalid_cropbox_probe_macro(z)"},
                translation_status="skipped",
            )
            missing_ir = DocumentIR(
                doc_id="missing_pdf_chk",
                source_path=str(td_p / "does_not_exist.pdf"),
                source_sha256="c" * 64,
                source_format="pdf",
                pdf_classification="digital",
                chapters=ir.chapters[:1],
                blocks=[missing_blk],
            )
            failed_pdf = td_p / "missing_src_out.pdf"
            res_fail = TypstPDFExporter().export_pdf(
                missing_ir, failed_pdf, td_p / "ws_fail", keep_typ=True, notes_mode="none"
            )
            self.assertTrue(failed_pdf.exists())
            self.assertEqual(missing_blk.formatting.get("math_status"), MathStatus.RECONSTRUCTION_FAILED.value)
            self.assertTrue(missing_blk.formatting.get("math_requires_verification"))
            self.assertEqual(res_fail.math_status_counts["reconstruction_failed"], 1)
            fail_comp = check_completeness(missing_ir)
            self.assertIn("math_reconstruction_failed", [w["code"] for w in fail_comp.warnings])


if __name__ == "__main__":
    unittest.main()

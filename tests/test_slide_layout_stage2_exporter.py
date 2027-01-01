"""Stage 2 tests: slide-aware Typst exporter geometry & --layout-mode CLI wiring."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ir import ChapterInfo, ContentBlock, DocumentIR, StateStore, TranslationStatus
from exporters.pdf_exporter import TypstPDFExporter
from qa.rendering import check_rendering


def _png_bytes(width: int, height: int, bg: tuple[int, int, int] = (220, 228, 232)) -> bytes:
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([4, 4, max(6, width - 5), max(6, height - 5)], outline=(45, 70, 90), width=3)
    draw.line([0, 0, width - 1, height - 1], fill=(180, 90, 65), width=4)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, width: int, height: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(width, height))
    return path


def _make_slide_pdf(path: Path, width: float, height: float) -> Path:
    """Create a 3-slide source PDF of given dimensions (matching raster images for QA parity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    p1 = doc.new_page(width=width, height=height)
    p1.insert_image(fitz.Rect(80, 50, width * 0.60, height * 0.58), stream=_png_bytes(640, 360))
    p1.insert_text((80, height * 0.78), "PhoneSHM Title Slide", fontsize=22)

    p2 = doc.new_page(width=width, height=height)
    p2.insert_image(fitz.Rect(40, 50, width * 0.36, height * 0.90), stream=_png_bytes(320, 480))
    p2.insert_text((width * 0.44, 120), "Opportunity Heading", fontsize=18)
    p2.insert_text((width * 0.44, 170), "Buildings vibrate continuously under wind and ambient loads.", fontsize=13)

    p3 = doc.new_page(width=width, height=height)
    p3.insert_text((60, 90), "Workflow Overview", fontsize=18)
    p3.insert_text((60, 140), "Long prose slide details and structural notes.", fontsize=13)
    doc.save(str(path))
    doc.close()
    return path


def _build_slide_ir(
    tmp_dir: Path,
    *,
    width: float = 1280.0,
    height: float = 720.0,
    aspect_label: str = "16:9",
    long_slide3: bool = False,
    omit_metadata_slide_detection: bool = False,
) -> DocumentIR:
    src_pdf = _make_slide_pdf(tmp_dir / "deck_src.pdf", width=width, height=height)
    hero_png = _write_png(tmp_dir / "hero.png", 640, 360)
    tall_png = _write_png(tmp_dir / "tall.png", 1280, 1920)

    long_para_mm = (
        "အဆောက်အအုံ တုန်ခါမှု စောင့်ကြည့်ခြင်း စနစ်တွင် စမတ်ဖုန်း အာရုံခံကိရိယာများမှ ရရှိသော အချက်အလက်များကို "
        "စနစ်တကျ ခွဲခြမ်းစိတ်ဖြာရန် လိုအပ်ပါသည်။ " * (35 if long_slide3 else 2)
    ).strip()

    blocks = [
        ContentBlock(
            block_id="blk_0001",
            chapter_id="ch_001",
            block_type="image",
            order_index=0,
            source_page=1,
            source_text="",
            translated_text="",
            translation_status=TranslationStatus.SKIPPED.value,
            asset_path=str(hero_png),
            formatting={"bbox": [0.0, 0.0, width, height * 0.65], "width": 640, "height": 360, "aspect_ratio": round(640 / 360, 4)},
        ),
        ContentBlock(
            block_id="blk_0002",
            chapter_id="ch_001",
            block_type="heading",
            order_index=1,
            source_page=1,
            source_text="PhoneSHM",
            translated_text="PhoneSHM — တုန်ခါမှု စမ်းသပ်ခန်း",
            translation_status=TranslationStatus.TRANSLATED.value,
            formatting={"heading_level": 1, "is_document_title": True},
        ),
        ContentBlock(
            block_id="blk_0003",
            chapter_id="ch_001",
            block_type="paragraph",
            order_index=2,
            source_page=1,
            source_text="Product concept overview.",
            translated_text="ထုတ်ကုန် အယူအဆ အကျဉ်းချုပ် ဖြစ်ပါသည်။",
            translation_status=TranslationStatus.TRANSLATED.value,
            formatting={"is_document_subtitle": True},
        ),
        ContentBlock(
            block_id="blk_0004",
            chapter_id="ch_002",
            block_type="image",
            order_index=3,
            source_page=2,
            source_text="",
            translated_text="",
            translation_status=TranslationStatus.SKIPPED.value,
            asset_path=str(tall_png),
            formatting={"bbox": [0.0, 0.0, 480.0, 720.0], "width": 1280, "height": 1920, "aspect_ratio": 0.6667},
        ),
        ContentBlock(
            block_id="blk_0005",
            chapter_id="ch_002",
            block_type="heading",
            order_index=4,
            source_page=2,
            source_text="Accessible Sensor Instrumentation",
            translated_text="အသုံးပြုရလွယ်ကူသော အာရုံခံကိရိယာ တိုင်းတာရေး",
            translation_status=TranslationStatus.TRANSLATED.value,
            formatting={"heading_level": 1},
        ),
        ContentBlock(
            block_id="blk_0006",
            chapter_id="ch_002",
            block_type="paragraph",
            order_index=5,
            source_page=2,
            source_text="Buildings vibrate continuously under wind and machinery loads.",
            translated_text="အဆောက်အအုံများသည် လေတိုက်ခတ်မှုနှင့် စက်ပစ္စည်းများကြောင့် အဆက်မပြတ် တုန်ခါနေပါသည်။",
            translation_status=TranslationStatus.TRANSLATED.value,
        ),
        ContentBlock(
            block_id="blk_0007",
            chapter_id="ch_003",
            block_type="heading",
            order_index=6,
            source_page=3,
            source_text="Workflow Overview",
            translated_text="လုပ်ငန်းစဉ် အကျဉ်းချုပ်",
            translation_status=TranslationStatus.TRANSLATED.value,
            formatting={"heading_level": 1},
        ),
        ContentBlock(
            block_id="blk_0008",
            chapter_id="ch_003",
            block_type="paragraph",
            order_index=7,
            source_page=3,
            source_text="Workflow prose paragraph.",
            translated_text=long_para_mm,
            translation_status=TranslationStatus.TRANSLATED.value,
        ),
    ]
    if long_slide3:
        for extra_idx in range(8):
            blocks.append(
                ContentBlock(
                    block_id=f"blk_{8 + extra_idx + 1:04d}",
                    chapter_id="ch_003",
                    block_type="paragraph",
                    order_index=8 + extra_idx,
                    source_page=3,
                    source_text=f"Additional workflow prose paragraph {extra_idx + 1}.",
                    translated_text=(
                        f"အပိုဒ် ({extra_idx + 1}) — အဆောက်အအုံ တုန်ခါမှု စောင့်ကြည့်ခြင်း စနစ်တွင် စမတ်ဖုန်း အာရုံခံကိရိယာများမှ ရရှိသော "
                        "အချက်အလက်များကို စနစ်တကျ ခွဲခြမ်းစိတ်ဖြာရန် လိုအပ်ပါသည်။ " * 4
                    ).strip(),
                    translation_status=TranslationStatus.TRANSLATED.value,
                )
            )
    chapters = [
        ChapterInfo(chapter_id="ch_001", title="Slide 1", translated_title="ဆလိုက် ၁", start_page=1, end_page=1, order_index=0),
        ChapterInfo(chapter_id="ch_002", title="Slide 2", translated_title="ဆလိုက် ၂", start_page=2, end_page=2, order_index=1),
        ChapterInfo(chapter_id="ch_003", title="Slide 3", translated_title="ဆလိုက် ၃", start_page=3, end_page=3, order_index=2),
    ]
    meta = (
        {}
        if omit_metadata_slide_detection
        else {
            "slide_detection": {
                "is_slide_deck": True,
                "dominant_size_pt": [width, height],
                "dominant_aspect_ratio": round(width / height, 4),
                "dominant_aspect_label": aspect_label,
            }
        }
    )
    return DocumentIR(
        doc_id="slide_stage2_test",
        source_path=str(src_pdf),
        source_format="pdf",
        source_sha256="a" * 64,
        title="PhoneSHM",
        translated_title="PhoneSHM — တုန်ခါမှု စမ်းသပ်ခန်း",
        chapters=chapters,
        blocks=blocks,
        metadata=meta,
    )


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _make_mock_cli_translator(script_path: Path) -> str:
    script_path.write_text(
        """import json, re, sys
for s in (sys.stdin, sys.stdout):
    reconf = getattr(s, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")
prompt = sys.stdin.read()
m = re.search(r'"chunk_id"\\s*:\\s*"([^"]+)"', prompt)
chunk_id = m.group(1) if m else "chunk_0001"
ids = re.findall(r'"block_id"\\s*:\\s*"(blk_[^"]+)"', prompt)
seen = []
for bid in ids:
    if bid not in seen:
        seen.append(bid)
payload = {
    "chunk_id": chunk_id,
    "translations": [
        {"block_id": bid, "translated_text": f"မြန်မာဘာသာပြန် ({bid}) ဖြစ်ပါသည်။"}
        for bid in seen
    ],
    "unresolved_terms": [],
    "translation_notes": [],
}
print(json.dumps(payload, ensure_ascii=False))
""",
        encoding="utf-8",
    )
    return f'"{sys.executable}" "{script_path}"'


class TestSlideLayoutStage2Exporter(unittest.TestCase):
    def test_preserve_slide_16_9_landscape_and_overflow_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "ws"
            # Test both 1-slide/page (3 slides -> 3 pages) and overflow continuation slide (long slide 3 -> >=4 pages)
            ir_compact = _build_slide_ir(tmp_p, width=1280.0, height=720.0, aspect_label="16:9", long_slide3=False)
            out_compact = tmp_p / "compact_preserve.pdf"
            exporter = TypstPDFExporter()
            res = exporter.export_pdf(
                ir_compact,
                out_compact,
                ws,
                layout_mode="preserve-slide",
            )
            self.assertEqual(res.layout_mode, "preserve-slide")
            with fitz.open(str(out_compact)) as doc:
                self.assertEqual(len(doc), 3)
                for pg in doc:
                    ratio = pg.rect.width / pg.rect.height
                    self.assertGreater(ratio, 1.70)
                    self.assertLess(ratio, 1.85)
                self.assertIn("PhoneSHM", doc[0].get_text("text"))

            qa_compact = check_rendering(out_compact, doc=ir_compact, qa_pages_dir=tmp_p / "qa1")
            self.assertEqual(qa_compact.errors, [])
            self.assertEqual(qa_compact.overflow_pages, [])
            self.assertEqual(qa_compact.clipped_elements, [])
            warn_codes = {i["code"] for i in qa_compact.warnings}
            self.assertNotIn("slide_orientation_mismatch", warn_codes)
            self.assertNotIn("image_text_page_separation", warn_codes)

            # Long overflow slide cleanly wraps to continuation page without clipping
            ir_long = _build_slide_ir(
                tmp_p / "long",
                width=1280.0,
                height=720.0,
                aspect_label="16:9",
                long_slide3=True,
                omit_metadata_slide_detection=True,  # verify source PDF probe fallback too
            )
            out_long = tmp_p / "long_preserve.pdf"
            exporter.export_pdf(ir_long, out_long, ws, layout_mode="preserve-slide")
            with fitz.open(str(out_long)) as doc_long:
                self.assertGreaterEqual(len(doc_long), 4)
                for pg in doc_long:
                    self.assertGreater(pg.rect.width, pg.rect.height * 1.15)
            qa_long = check_rendering(out_long, doc=ir_long, qa_pages_dir=tmp_p / "qa2")
            self.assertEqual(qa_long.errors, [])
            self.assertEqual(qa_long.overflow_pages, [])
            self.assertEqual(qa_long.clipped_elements, [])

    def test_preserve_slide_4_3_landscape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ir = _build_slide_ir(tmp_p, width=1024.0, height=768.0, aspect_label="4:3")
            out_pdf = tmp_p / "out_4_3.pdf"
            TypstPDFExporter().export_pdf(ir, out_pdf, tmp_p / "ws", layout_mode="preserve-slide")
            with fitz.open(str(out_pdf)) as doc:
                self.assertEqual(len(doc), 3)
                for pg in doc:
                    ratio = pg.rect.width / pg.rect.height
                    self.assertGreater(ratio, 1.28)
                    self.assertLess(ratio, 1.38)

    def test_a4_reflow_caps_paired_image_and_prevents_orphan_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ir = _build_slide_ir(tmp_p, width=1280.0, height=720.0)
            out_pdf = tmp_p / "out_a4_reflow.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_pdf, tmp_p / "ws", layout_mode="a4-reflow")
            self.assertEqual(res.layout_mode, "a4-reflow")

            with fitz.open(str(out_pdf)) as doc:
                # Output pages are A4 portrait
                for pg in doc:
                    self.assertLess(pg.rect.width, pg.rect.height)
                    self.assertAlmostEqual(pg.rect.width, 595.28, delta=3.0)

                # Slide 2's tall portrait image (1280x1920 -> previously 697pt) must be capped <= 38% of body height
                # and placed on the SAME page as its heading/prose (no orphan image page).
                slide2_img_pages = []
                for idx, pg in enumerate(doc):
                    pg_txt = pg.get_text("text")
                    if "မာတိကာ" in pg_txt:
                        continue
                    if "အသုံးပြုရလွယ်ကူသော" in pg_txt:
                        slide2_img_pages.append((idx + 1, pg))
                self.assertEqual(len(slide2_img_pages), 1)
                pg_num, slide2_pg = slide2_img_pages[0]
                imgs = slide2_pg.get_image_info(xrefs=True)
                self.assertEqual(len(imgs), 1, f"Expected paired image on Slide 2 text page {pg_num}")
                bbox = imgs[0]["bbox"]
                img_h_pt = bbox[3] - bbox[1]
                self.assertLessEqual(img_h_pt, 265.0)
                compact_slide2_txt = "".join(slide2_pg.get_text("text").split())
                self.assertIn("အဆောက်အအုံများသည်", compact_slide2_txt)

            qa = check_rendering(out_pdf, doc=ir, qa_pages_dir=tmp_p / "qa")
            self.assertEqual(qa.errors, [])
            warn_codes = {i["code"] for i in qa.warnings}
            self.assertNotIn("image_text_page_separation", warn_codes)

    def test_images_separate_emits_markers_and_visuals_appendix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ir = _build_slide_ir(tmp_p, width=1280.0, height=720.0)
            out_pdf = tmp_p / "out_images_separate.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_pdf, tmp_p / "ws", layout_mode="images-separate")
            self.assertEqual(res.layout_mode, "images-separate")
            self.assertEqual(res.images_embedded, 2)

            with fitz.open(str(out_pdf)) as doc:
                all_text = "\n".join(pg.get_text("text") for pg in doc)
                all_text_compact = "".join(all_text.split())
                self.assertIn("[ပုံ1—စာမျက်နှာ1]", all_text_compact)
                self.assertIn("[ပုံ2—စာမျက်နှာ2]", all_text_compact)
                self.assertIn("ပုံများနောက်ဆက်တွဲ", all_text_compact)

                # Images must live ONLY in the Visuals Appendix pages, NOT on body prose pages
                body_img_count = 0
                appendix_img_count = 0
                in_appendix = False
                for pg in doc:
                    txt = pg.get_text("text")
                    compact_pg = "".join(txt.split())
                    if "မာတိကာ" in txt:
                        continue
                    if "ပုံများနောက်ဆက်တွဲ" in compact_pg:
                        in_appendix = True
                    cnt = len(pg.get_images(full=True))
                    if in_appendix:
                        appendix_img_count += cnt
                    elif cnt > 0 and "ဘာသာပြန် မှတ်ချက်" not in txt:
                        body_img_count += cnt
                self.assertEqual(body_img_count, 0)
                self.assertEqual(appendix_img_count, 2)

            qa = check_rendering(out_pdf, doc=ir, qa_pages_dir=tmp_p / "qa")
            self.assertEqual(qa.errors, [])
            self.assertEqual(qa.output_image_placements, qa.expected_image_blocks)
            warn_codes = {i["code"] for i in qa.warnings}
            self.assertNotIn("image_text_page_separation", warn_codes)

    def test_non_slide_portrait_document_remains_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_pdf = tmp_p / "portrait.pdf"
            pdoc = fitz.open()
            pg = pdoc.new_page(width=595, height=842)
            pg.insert_image(fitz.Rect(72, 120, 520, 620), stream=_png_bytes(448, 500))
            pg.insert_text((72, 80), "Chapter 1", fontsize=16)
            pdoc.save(str(src_pdf))
            pdoc.close()

            fig_png = _write_png(tmp_p / "portrait_fig.png", 448, 500)
            ir = DocumentIR(
                doc_id="portrait_doc",
                source_path=str(src_pdf),
                source_format="pdf",
                source_sha256="b" * 64,
                title="Portrait Book",
                translated_title="ပုံမှန် စာအုပ်",
                chapters=[ChapterInfo(chapter_id="ch_001", title="Chapter 1", start_page=1, end_page=1, order_index=0)],
                blocks=[
                    ContentBlock(
                        block_id="blk_0001",
                        chapter_id="ch_001",
                        block_type="heading",
                        order_index=0,
                        source_page=1,
                        source_text="Chapter 1",
                        translated_text="အခန်း ၁",
                        translation_status=TranslationStatus.TRANSLATED.value,
                        formatting={"heading_level": 1},
                    ),
                    ContentBlock(
                        block_id="blk_0002",
                        chapter_id="ch_001",
                        block_type="image",
                        order_index=1,
                        source_page=1,
                        source_text="",
                        translated_text="",
                        translation_status=TranslationStatus.SKIPPED.value,
                        asset_path=str(fig_png),
                        formatting={"bbox": [72.0, 120.0, 520.0, 620.0], "width": 448, "height": 500},
                    ),
                ],
                metadata={"slide_detection": {"is_slide_deck": False, "dominant_size_pt": [595.0, 842.0]}},
            )
            out_default = tmp_p / "portrait_default.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_default, tmp_p / "ws")
            self.assertEqual(res.layout_mode, "a4-reflow")
            with fitz.open(str(out_default)) as out_doc:
                self.assertAlmostEqual(out_doc[0].rect.width, 595.28, delta=3.0)
                imgs = []
                for p in out_doc:
                    imgs.extend(p.get_image_info(xrefs=True))
                self.assertEqual(len(imgs), 1)
                ib = imgs[0]["bbox"]
                # Non-slide tall figure preserves natural ~500pt height (> 38% slide cap)
                self.assertGreater(ib[3] - ib[1], 450.0)

    def test_cli_rebuild_pdf_and_translate_book_wire_layout_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ir = _build_slide_ir(tmp_p, width=1280.0, height=720.0)
            db_path = tmp_p / "state.db"
            with StateStore(db_path) as store:
                store.upsert_document(ir)

            out_preserve = tmp_p / "cli_preserve.pdf"
            cp = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "rebuild_pdf.py"),
                    "--db",
                    str(db_path),
                    "--output",
                    str(out_preserve),
                    "--workspace",
                    str(tmp_p / "ws"),
                    "--layout-mode",
                    "preserve-slide",
                    "--json",
                ]
            )
            self.assertEqual(cp.returncode, 0, msg=cp.stderr or cp.stdout)
            payload = json.loads(cp.stdout)
            self.assertEqual(payload["layout_mode"], "preserve-slide")
            with fitz.open(str(out_preserve)) as d:
                self.assertGreater(d[0].rect.width, d[0].rect.height * 1.15)

            # End-to-end translate_book.py --layout-mode preserve-slide with mock translator
            e2e_src = tmp_p / "e2e_deck.pdf"
            edoc = fitz.open()
            ep1 = edoc.new_page(width=1280.0, height=720.0)
            ep1.insert_image(fitz.Rect(80, 50, 720, 410), stream=_png_bytes(640, 360))
            ep1.insert_text((80, 540), "PhoneSHM Title Slide", fontsize=22)
            ep2 = edoc.new_page(width=1280.0, height=720.0)
            ep2.insert_text((80, 120), "Opportunity Heading", fontsize=18)
            ep2.insert_text((80, 170), "Buildings vibrate continuously under wind and ambient loads.", fontsize=13)
            edoc.save(str(e2e_src))
            edoc.close()

            mock_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")
            manifest = tmp_p / "manifest.json"
            out_e2e = tmp_p / "e2e_preserve.pdf"
            ws_e2e = tmp_p / "ws_e2e"
            dry = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input",
                    str(e2e_src),
                    "--output",
                    str(out_e2e),
                    "--workspace",
                    str(ws_e2e),
                    "--manifest",
                    str(manifest),
                    "--mode",
                    "full-book",
                    "--tone",
                    "default",
                    "--collision",
                    "overwrite",
                    "--layout-mode",
                    "preserve-slide",
                    "--adapter",
                    "cli",
                    "--cli-cmd",
                    mock_cmd,
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(dry.returncode, 4, msg=dry.stderr or dry.stdout)
            plan_hash = json.loads(dry.stdout)["plan_hash"]

            run = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input",
                    str(e2e_src),
                    "--output",
                    str(out_e2e),
                    "--workspace",
                    str(ws_e2e),
                    "--manifest",
                    str(manifest),
                    "--mode",
                    "full-book",
                    "--tone",
                    "default",
                    "--collision",
                    "overwrite",
                    "--layout-mode",
                    "preserve-slide",
                    "--adapter",
                    "cli",
                    "--cli-cmd",
                    mock_cmd,
                    "--confirm-plan",
                    plan_hash,
                    "--json",
                ]
            )
            self.assertEqual(run.returncode, 0, msg=run.stderr or run.stdout)
            run_json = json.loads(run.stdout)
            self.assertEqual(run_json["layout_mode"], "preserve-slide")
            with fitz.open(str(out_e2e)) as d2:
                self.assertGreater(d2[0].rect.width, d2[0].rect.height * 1.15)


if __name__ == "__main__":
    unittest.main()

"""Stage 3 tests: clip_groups fix, diagram-vs-card classifier, hero scrim composite, and inline UI icons."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ir import ChapterInfo, ContentBlock, DocumentIR, TranslationStatus
from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import PDFParser
from processors.images import extract_page_icons, extract_page_images
from qa.rendering import check_rendering


def _png_bytes(width: int, height: int, bg: tuple[int, int, int] = (80, 110, 130)) -> bytes:
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([4, 4, max(6, width - 5), max(6, height - 5)], outline=(220, 120, 80), width=3)
    draw.line([0, 0, width - 1, height - 1], fill=(240, 240, 240), width=4)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _scrim_rgba_bytes(width: int, height: int) -> bytes:
    """Create a horizontal semi-transparent white scrim overlay (opaque left, transparent right)."""
    im = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    px = im.load()
    for x in range(width):
        alpha = max(0, min(230, int(230 * (1.0 - x / max(1, width - 1)))))
        for y in range(height):
            px[x, y] = (255, 255, 255, alpha)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class TestSlideLayoutStage3DiagramsAndIcons(unittest.TestCase):
    def test_clip_groups_fix_extracts_slide9_chart_with_clipped_band(self) -> None:
        """A panel containing a nested XObject-style clipped band + chart dots must extract as a vector_crop."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pdf_path = tmp_p / "clipped_chart.pdf"

            # Sub-PDF Form XObject whose single shaded band sits inside its own clip path (Tr58 style)
            sub_doc = fitz.open()
            sp = sub_doc.new_page(width=340, height=52)
            sp.draw_rect(fitz.Rect(0, 0, 340, 52), fill=(0.19, 0.30, 0.35), color=None)
            sub_doc_path = tmp_p / "band_xobj.pdf"
            sub_doc.save(str(sub_doc_path))
            sub_doc.close()

            doc = fitz.open()
            p = doc.new_page(width=1280, height=720)
            p.insert_text((60, 140), "Measurements become context over time", fontsize=24)
            p.insert_text((60, 220), "Baseline sessions allow repeatable structural comparison.", fontsize=14)

            # Outer chart container [800, 110, 1220, 580]
            p.draw_rect(fitz.Rect(800, 110, 1220, 580), fill=(0.90, 0.92, 0.92), color=None)
            # Embedded Form XObject (clipped band) -> create nested clip path
            band_src = fitz.open(str(sub_doc_path))
            p.show_pdf_page(fitz.Rect(840, 304, 1180, 356), band_src, 0)
            band_src.close()

            # Baseline divider + dashed reference line + 4 scatter dots (< 8 unclipped primitives without band!)
            p.draw_line(fitz.Point(840, 330), fitz.Point(1180, 330), color=(0.19, 0.30, 0.35), width=0.8)
            p.draw_line(fitz.Point(840, 420), fitz.Point(1180, 420), color=(0.80, 0.84, 0.83), width=0.7)
            for cx, cy in ((880, 337), (960, 321), (1040, 345), (1120, 301)):
                p.draw_circle(fitz.Point(cx, cy), 5.0, fill=(0.19, 0.30, 0.35), color=None)
            p.insert_text((824, 142), "f1 (Hz)", fontsize=13)
            p.insert_text((872, 444), "S1   S2   S3   S4", fontsize=12)
            p.insert_text((824, 496), "Schematic of the tracking view — not measured data.", fontsize=12)
            p.insert_text((824, 544), "Band = expected scatter of the baseline.", fontsize=12)
            doc.save(str(pdf_path))
            doc.close()

            ir = PDFParser().extract(pdf_path, workspace_dir=tmp_p / "ws")
            vec_blocks = [
                b for b in ir.blocks
                if b.block_type in ("image", "figure") and (b.formatting or {}).get("source_type") == "vector_crop"
            ]
            self.assertEqual(len(vec_blocks), 1)
            vbbox = vec_blocks[0].formatting["bbox"]
            # Prose tail below S1..S4 must stay outside the cropped chart so it translates cleanly
            self.assertLess(vbbox[3], 480.0)
            self.assertGreaterEqual(vbbox[3], 440.0)
            prose_texts = " ".join(b.source_text or "" for b in ir.blocks if b.block_type == "paragraph")
            self.assertIn("Schematic of the tracking view", prose_texts)
            self.assertIn("Band = expected scatter", prose_texts)

    def test_diagram_vs_text_card_classifier_separates_mockups_from_text_cards(self) -> None:
        """Showcase vector mockups must extract as one strip crop; plain accent text cards stay cards."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pdf_path = tmp_p / "cards_vs_mockups.pdf"
            doc = fitz.open()

            # Page 1: Pure text cards with top accent stripes (Slide 3 / Slide 6 pattern -> stay cards)
            p1 = doc.new_page(width=1280, height=720)
            p1.insert_text((60, 80), "Classification Overview", fontsize=22)
            for col in range(3):
                x0 = 60 + col * 400
                p1.draw_rect(fitz.Rect(x0, 160, x0 + 360, 412), fill=(0.90, 0.92, 0.92), color=None)
                p1.draw_rect(fitz.Rect(x0, 160, x0 + 360, 165), fill=(0.20, 0.30, 0.35), color=None)
                p1.insert_text((x0 + 20, 200), f"Category {col + 1}", fontsize=15)
                p1.insert_text((x0 + 20, 235), "Detailed explanation of classification criteria.", fontsize=12)

            # Page 2: 5-mockup strip (bars, rings, PSD stroke, nested rows, dots) + captions below
            p2 = doc.new_page(width=1280, height=720)
            p2.insert_text((60, 80), "Compose Experience Mockups", fontsize=22)
            # Card 1: LIVE bars
            p2.draw_rect(fitz.Rect(60, 176, 273, 476), fill=(0.90, 0.92, 0.92), color=None)
            p2.draw_rect(fitz.Rect(78, 232, 228, 242), fill=(0.19, 0.30, 0.35), color=None)
            p2.draw_rect(fitz.Rect(78, 266, 186, 276), fill=(0.19, 0.30, 0.35), color=None)
            p2.draw_rect(fitz.Rect(78, 300, 243, 310), fill=(0.19, 0.30, 0.35), color=None)
            p2.insert_text((78, 206), "LIVE", fontsize=12)
            # Card 2: RECORD concentric rings
            p2.draw_rect(fitz.Rect(297, 176, 510, 476), fill=(0.90, 0.92, 0.92), color=None)
            p2.draw_circle(fitz.Point(404, 275), 27.0, fill=(0.70, 0.36, 0.27), color=None)
            p2.draw_circle(fitz.Point(404, 275), 14.0, fill=(0.96, 0.97, 0.96), color=None)
            p2.insert_text((315, 206), "RECORD", fontsize=12)
            # Card 3: ANALYSIS PSD triangle + vertical peak
            p2.draw_rect(fitz.Rect(534, 176, 747, 476), fill=(0.90, 0.92, 0.92), color=None)
            p2.draw_polyline([fitz.Point(610, 352), fitz.Point(638, 268), fitz.Point(666, 352)], color=(0.19, 0.30, 0.35), width=2.0)
            p2.draw_line(fitz.Point(638, 252), fitz.Point(638, 352), color=(0.70, 0.36, 0.27), width=1.5)
            p2.insert_text((552, 206), "ANALYSIS", fontsize=12)
            # Captions below
            p2.insert_text((60, 515), "Live preview", fontsize=14)
            p2.insert_text((297, 515), "Record session", fontsize=14)
            p2.insert_text((534, 515), "Analysis results", fontsize=14)
            doc.save(str(pdf_path))
            doc.close()

            ir = PDFParser().extract(pdf_path, workspace_dir=tmp_p / "ws")
            p1_vecs = [b for b in ir.blocks if b.source_page == 1 and b.block_type in ("image", "figure")]
            p1_cards = [b for b in ir.blocks if b.source_page == 1 and (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p1_vecs), 0)
            self.assertEqual(len(p1_cards), 3)

            p2_vecs = [
                b for b in ir.blocks
                if b.source_page == 2 and b.block_type in ("image", "figure") and (b.formatting or {}).get("source_type") == "vector_crop"
            ]
            self.assertEqual(len(p2_vecs), 1)
            # Strip spans from Card 1 (x0~56) across Card 3 (x1~751)
            self.assertGreater(p2_vecs[0].formatting["bbox"][2], 740.0)
            p2_text = " ".join(b.source_text or "" for b in ir.blocks if b.source_page == 2 and b.block_type != "image")
            self.assertIn("Live preview", p2_text)
            self.assertIn("Analysis results", p2_text)

    def test_hero_scrim_composite_blends_translucent_overlay_without_duplicate(self) -> None:
        """Overlapping hero photo + translucent scrim should composite into one PNG with composited_xrefs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pdf_path = tmp_p / "hero_scrim.pdf"
            doc = fitz.open()
            pg = doc.new_page(width=1280, height=720)
            base_bytes = _png_bytes(400, 225, bg=(30, 50, 70))
            scrim_bytes = _scrim_rgba_bytes(200, 112)
            pg.insert_image(fitz.Rect(0, 0, 1280, 720), stream=base_bytes)
            pg.insert_image(fitz.Rect(0, 0, 1280, 720), stream=scrim_bytes)
            pg.insert_text((100, 180), "PhoneSHM", fontsize=40)
            doc.save(str(pdf_path))
            doc.close()

            with fitz.open(str(pdf_path)) as rdoc:
                imgs = extract_page_images(rdoc, rdoc[0], 1, tmp_p / "assets")
            self.assertEqual(len(imgs), 1)
            self.assertIsNotNone(imgs[0].composited_xrefs)
            self.assertEqual(len(imgs[0].composited_xrefs or []), 2)

            # Verify left side is lightened by the white scrim compared to pure dark base blue (30,50,70)
            with Image.open(imgs[0].asset_path) as comp_im:
                r, g, b = comp_im.convert("RGB").getpixel((20, 110))
                self.assertGreater(r, 150)
                self.assertGreater(g, 150)
                self.assertGreater(b, 150)

            ir = PDFParser().extract(pdf_path, workspace_dir=tmp_p / "ws")
            img_blks = [b for b in ir.blocks if b.block_type in ("image", "figure")]
            self.assertEqual(len(img_blks), 1)
            self.assertTrue((img_blks[0].formatting or {}).get("has_scrim_overlay"))
            self.assertEqual(len((img_blks[0].formatting or {}).get("composited_xrefs") or []), 2)

    def test_inline_ui_icons_extracted_aligned_rendered_and_clear_qa_warnings(self) -> None:
        """5 small 20pt icons inside a card + standalone icon render inline and clear Stage 1 QA warnings."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pdf_path = tmp_p / "icons_slide.pdf"
            doc = fitz.open()
            pg = doc.new_page(width=1280, height=720)
            pg.insert_text((60, 80), "Trust the signal", fontsize=24)

            # Right Quality Gates card container [880, 150, 1220, 620] with 5 x 20pt icons + thin divider
            pg.draw_rect(fitz.Rect(880, 150, 1220, 620), fill=(0.90, 0.92, 0.92), color=None)
            pg.insert_text((904, 185), "QUALITY GATES", fontsize=14)
            labels = ["Clock continuity", "Offset stability", "Clipping detected", "Drift trend", "Repeatability"]
            for idx, lbl in enumerate(labels):
                y_top = 216 + idx * 60
                icon_stream = _png_bytes(96, 96, bg=(40 + idx * 35, 90, 130))
                pg.insert_image(fitz.Rect(904, y_top, 924, y_top + 20), stream=icon_stream)
                pg.insert_text((936, y_top + 15), lbl, fontsize=14)
            pg.draw_line(fitz.Point(904, 520), fitz.Point(1196, 520), color=(0.82, 0.85, 0.84), width=0.8)
            pg.insert_text((904, 555), "A failed gate lowers the confidence label.", fontsize=13)
            doc.save(str(pdf_path))
            doc.close()

            with fitz.open(str(pdf_path)) as rdoc:
                icos = extract_page_icons(rdoc, rdoc[0], 1, tmp_p / "raw_icos")
            self.assertEqual(len(icos), 5)

            ir = PDFParser().extract(pdf_path, workspace_dir=tmp_p / "ws")
            card_blks = [b for b in ir.blocks if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(card_blks), 1)
            card_fmt = card_blks[0].formatting or {}
            self.assertEqual(len(card_fmt.get("line_icons") or []), 5)
            self.assertEqual(len(card_fmt.get("leading_icon_assets") or []), 5)

            # Simulate Burmese translation preserving line structure
            for blk in ir.blocks:
                if blk.translation_status == "pending":
                    if (blk.formatting or {}).get("is_card"):
                        blk.translated_text = (
                            "အရည်အသွေး စစ်ဆေးမှု တံခါးများ (QUALITY GATES)\n"
                            "နာရီ အချိန်ဆက်စပ်မှု\n"
                            "Offset တည်ငြိမ်မှု\n"
                            "Clipping ဖြစ်ပေါ်မှု\n"
                            "Drift ရွေ့လျားမှု\n"
                            "ထပ်ခါတလဲလဲ ပြန်လည်တိုင်းတာနိုင်မှု\n"
                            "စစ်ဆေးမှု တစ်ခုခု ကျရှုံးပါက ယုံကြည်စိတ်ချရမှု အညွှန်းကို လျှော့ချသတ်မှတ်ပါသည်။"
                        )
                    else:
                        blk.translated_text = "တိုင်းတာမှု ယုံကြည်စိတ်ချရမှု စစ်ဆေးခြင်း"
                    blk.translation_status = TranslationStatus.TRANSLATED.value

            out_pdf = tmp_p / "icons_out.pdf"
            res = TypstPDFExporter().export_pdf(ir, out_pdf, tmp_p / "ws", layout_mode="preserve-slide")
            self.assertGreaterEqual(res.images_embedded, 5)

            qa = check_rendering(out_pdf, doc=ir, qa_pages_dir=tmp_p / "qa")
            self.assertEqual(qa.errors, [])
            warn_codes = {i["code"] for i in qa.warnings}
            self.assertNotIn("dropped_source_icons", warn_codes)
            self.assertNotIn("missing_source_vector_diagrams", warn_codes)


if __name__ == "__main__":
    unittest.main()

"""Stage 1 tests: slide-deck detection, --layout-mode ask-back gate, and source-aware visual QA."""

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

from engine.intake import (
    EXIT_AWAITING_CONFIRMATION,
    EXIT_PLAN_HASH_MISMATCH,
    EXIT_SLOTS_INCOMPLETE,
    build_intake_plan,
    load_manifest,
)
from engine.ir import ChapterInfo, ContentBlock, DocumentIR, TranslationStatus
from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import PDFParser
from qa.rendering import check_rendering


def _png_bytes(width: int, height: int, bg: tuple[int, int, int] = (230, 236, 234)) -> bytes:
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([4, 4, max(6, width - 5), max(6, height - 5)], outline=(48, 76, 89), width=3)
    draw.line([0, 0, width - 1, height - 1], fill=(179, 92, 68), width=4)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_portrait_pdf(path: Path, pages: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages:
        pg = doc.new_page(width=595, height=842)
        pg.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _make_slide_deck_pdf(path: Path, *, include_vector_chart: bool = True, include_icons: bool = True) -> Path:
    """Create a 4-slide 1280x720 landscape PDF with scrim photo, paired photo, icons, text cards, and vector chart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()

    # Slide 1: Cover hero photo + overlapping gradient scrim (counted as 1 substantive raster + hero overlay)
    p1 = doc.new_page(width=1280, height=720)
    hero = _png_bytes(320, 180, (190, 200, 198))
    scrim = _png_bytes(320, 180, (240, 244, 243))
    p1.insert_image(fitz.Rect(0, 0, 1280, 720), stream=hero)
    p1.insert_image(fitz.Rect(0, 0, 1280, 720), stream=scrim)
    p1.insert_text((80, 160), "PhoneSHM — Structural Vibration Lab", fontsize=28)

    # Slide 2: Side-by-side substantive photo + prose + optional small 20x20pt icons
    p2 = doc.new_page(width=1280, height=720)
    col_photo = _png_bytes(240, 360, (120, 145, 160))
    p2.insert_image(fitz.Rect(40, 60, 440, 660), stream=col_photo)
    p2.insert_text((520, 120), "Low-friction sensor deployment on steel columns", fontsize=22)
    p2.insert_text((520, 175), "Buildings vibrate continuously under wind and machinery loads.", fontsize=14)
    if include_icons:
        icon_bytes = _png_bytes(96, 96, (210, 220, 218))
        for k in range(3):
            y0 = 240 + k * 50
            p2.insert_image(fitz.Rect(520, y0, 540, y0 + 20), stream=icon_bytes)
            p2.insert_text((552, y0 + 15), f"Quality Gate Check {k + 1}", fontsize=13)

    # Slide 3: Pure text cards (should NOT be misclassified as vector diagrams)
    p3 = doc.new_page(width=1280, height=720)
    p3.insert_text((60, 80), "Classification Overview", fontsize=22)
    for col in range(3):
        x0 = 60 + col * 400
        p3.draw_rect(fitz.Rect(x0, 150, x0 + 360, 420), fill=(0.90, 0.92, 0.92), color=None)
        p3.draw_rect(fitz.Rect(x0, 150, x0 + 360, 155), fill=(0.20, 0.30, 0.35), color=None)
        p3.insert_text((x0 + 20, 195), f"Category Card {col + 1}\nDetailed description text.", fontsize=13)

    # Slide 4: Vector chart inside container panel (dots + dashed baseline + shaded band)
    p4 = doc.new_page(width=1280, height=720)
    p4.insert_text((60, 80), "Baseline Tracking", fontsize=22)
    if include_vector_chart:
        p4.draw_rect(fitz.Rect(780, 120, 1210, 560), fill=(0.90, 0.92, 0.92), color=None)
        p4.draw_rect(fitz.Rect(820, 290, 1170, 350), fill=(0.19, 0.30, 0.35), color=None)
        p4.draw_line(fitz.Point(820, 320), fitz.Point(1170, 320), color=(0.19, 0.30, 0.35), width=1.0)
        for dx in (860, 940, 1020, 1100):
            p4.draw_circle(fitz.Point(dx, 315 if dx < 1100 else 260), 6.0, fill=(0.70, 0.36, 0.27), color=None)
        p4.insert_text((820, 160), "f1 (Hz)", fontsize=12)
    else:
        p4.insert_text((60, 160), "Summary notes without chart primitives.", fontsize=14)

    doc.save(str(path))
    doc.close()
    return path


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


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


class TestSlideDetectionAndIntakeAskBack(unittest.TestCase):
    def test_inspect_detects_landscape_slide_deck_and_visual_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            deck = _make_slide_deck_pdf(tmp_p / "deck.pdf", include_vector_chart=True, include_icons=True)
            rep = PDFParser().inspect(deck)
            sdet = rep.metadata["slide_detection"]

            self.assertTrue(sdet["is_slide_deck"])
            self.assertEqual(sdet["landscape_pages"], 4)
            self.assertEqual(sdet["landscape_ratio"], 1.0)
            self.assertEqual(sdet["dominant_aspect_ratio"], "16:9")
            vis = sdet["visual_inventory"]
            # Slide 1 hero+scrim deduped to 1 + Slide 2 photo = 2 substantive rasters
            self.assertEqual(vis["substantive_rasters"], 2)
            self.assertEqual(vis["small_icons"], 3)
            self.assertEqual(vis["hero_overlay_pages"], [1])
            # Slide 3 text cards NOT misclassified; Slide 4 baseline chart detected
            self.assertEqual(vis["vector_diagram_candidate_pages"], [4])

            self.assertEqual(rep.page_stats[0]["orientation"], "landscape")
            self.assertEqual(rep.page_stats[0]["aspect_ratio_label"], "16:9")

            portrait = _make_portrait_pdf(tmp_p / "portrait.pdf", ["Chapter 1\nNormal text page."])
            p_rep = PDFParser().inspect(portrait)
            self.assertFalse(p_rep.metadata["slide_detection"]["is_slide_deck"])
            self.assertEqual(p_rep.page_stats[0]["orientation"], "portrait")

    def test_layout_mode_askback_gate_plan_hash_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "workspace"
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            deck = _make_slide_deck_pdf(tmp_p / "slides.pdf")
            out_typ = tmp_p / "slides_mm.typ"
            cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")

            # 1. Pure --intake on slide deck without --layout-mode -> exit 2, slots_ready=False, read-only
            p_missing = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(deck),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--tone", "technical_manual",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_missing.returncode, EXIT_SLOTS_INCOMPLETE, p_missing.stderr)
            missing_json = json.loads(p_missing.stdout)
            self.assertFalse(missing_json["slots_ready"])
            self.assertFalse(missing_json["manifest_written"])
            self.assertFalse(manifest_path.exists())
            lslot = missing_json["slots"]["layout_mode"]
            self.assertEqual(lslot["error"], "layout_mode_confirmation_required")
            self.assertEqual(lslot["suggested_default"], "preserve-slide")
            self.assertTrue(lslot["suggested_only"])
            self.assertFalse(lslot["locked"])
            self.assertTrue(any(c["id"] == "layout_mode_confirmation" for c in missing_json["clarifications"]))

            # 2. inspect_document.py --intake also surfaces layout_mode ask-back read-only
            p_insp = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_document.py"),
                    "--input", str(deck),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--tone", "technical_manual",
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_insp.returncode, EXIT_SLOTS_INCOMPLETE, p_insp.stderr)
            insp_plan = json.loads(p_insp.stdout)["intake_plan"]
            self.assertEqual(insp_plan["slots"]["layout_mode"]["error"], "layout_mode_confirmation_required")

            # 3. Distinct plan_hash per --layout-mode choice & wrong --confirm-plan returns exit 5
            hashes: dict[str, str] = {}
            for lm in ("preserve-slide", "a4-reflow", "images-separate"):
                p_dry = _run_cli(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "translate_book.py"),
                        "--input", str(deck),
                        "--mode", "full-book",
                        "--output", str(out_typ),
                        "--output-format", "typst",
                        "--pdf-mode", "text",
                        "--tone", "technical_manual",
                        "--layout-mode", lm,
                        "--workspace", str(ws),
                        "--manifest", str(manifest_path),
                        "--dry-run",
                        "--json",
                    ]
                )
                self.assertEqual(p_dry.returncode, EXIT_AWAITING_CONFIRMATION, p_dry.stderr)
                dry_json = json.loads(p_dry.stdout)
                self.assertTrue(dry_json["slots_ready"])
                hashes[lm] = dry_json["plan_hash"]
            self.assertEqual(len(set(hashes.values())), 3)

            p_bad = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(deck),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--layout-mode", "a4-reflow",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", hashes["preserve-slide"],
                    "--json",
                ]
            )
            self.assertEqual(p_bad.returncode, EXIT_PLAN_HASH_MISMATCH, p_bad.stderr)

            # 4. Confirmed run with a4-reflow writes layout_mode into db_fingerprints; switching to preserve-slide blocks silent resume
            p_ok = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(deck),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--layout-mode", "a4-reflow",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", hashes["a4-reflow"],
                    "--json",
                ]
            )
            self.assertEqual(p_ok.returncode, 0, f"{p_ok.stdout}\n{p_ok.stderr}")
            ok_json = json.loads(p_ok.stdout)
            m_data = load_manifest(manifest_path)
            self.assertEqual(m_data["db_fingerprints"][ok_json["doc_id"]]["layout_mode"], "a4-reflow")

            p_switch = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(deck),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--layout-mode", "preserve-slide",
                    "--collision", "resume",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_switch.returncode, EXIT_SLOTS_INCOMPLETE, p_switch.stderr)
            sw_json = json.loads(p_switch.stdout)
            self.assertEqual(sw_json["slots"]["collision"]["error"], "cache_fingerprint_mismatch")
            self.assertIn("layout_mode", sw_json["cache_fingerprint"]["mismatched_fields"])

            # 5. Non-slide portrait PDF defaults silently to a4-reflow with no layout prompt
            portrait = _make_portrait_pdf(tmp_p / "book.pdf", ["Chapter 1\nRegular portrait text."])
            p_rep = PDFParser().inspect(portrait).to_dict()
            p_plan = build_intake_plan(
                source_path=str(portrait),
                inspection_report=p_rep,
                output_path=str(tmp_p / "book_mm.typ"),
                output_format="typst",
                explicit_tone="default",
                pdf_mode="text",
                scope="all",
            )
            self.assertTrue(p_rep["metadata"]["slide_detection"]["is_slide_deck"] is False)
            self.assertTrue(p_plan["slots_ready"])
            self.assertEqual(p_plan["slots"]["layout_mode"]["status"], "not_applicable")
            self.assertEqual(p_plan["slots"]["layout_mode"]["value"], "a4-reflow")
            self.assertFalse(
                any(c["id"] == "layout_mode_confirmation" for c in p_plan["clarifications"])
            )


class TestSourceAwareVisualParityQA(unittest.TestCase):
    def test_qa_detects_missing_rasters_icons_vectors_separation_and_orientation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_deck = _make_slide_deck_pdf(
                tmp_p / "src_slides.pdf",
                include_vector_chart=True,
                include_icons=True,
            )
            assets_dir = tmp_p / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            img_file = assets_dir / "fig_p0002_01.png"
            img_file.write_bytes(_png_bytes(400, 600, (120, 145, 160)))

            # Construct DocumentIR matching 1 of 2 rasters (dropped Slide 1 raster, 0 icons, 0 vector crops)
            ir = DocumentIR(
                doc_id="slide_parity_test",
                source_path=str(src_deck),
                source_sha256="deadbeef",
                source_format="pdf",
                pdf_classification="digital",
                title="PhoneSHM — Test Deck",
                page_count=4,
                chapters=[
                    ChapterInfo(chapter_id="ch_001", title="Slide 2", order_index=1, start_page=2, end_page=2)
                ],
                blocks=[
                    ContentBlock(
                        block_id="blk_0001",
                        order_index=0,
                        block_type="heading",
                        chapter_id="ch_001",
                        source_page=2,
                        source_text="PhoneSHM Slide Heading",
                        translated_text="ဖုန်းတုန်ခါမှု စမ်းသပ်ခန်း ခေါင်းစဉ်",
                        translation_status=TranslationStatus.TRANSLATED.value,
                    ),
                    ContentBlock(
                        block_id="blk_0002",
                        order_index=1,
                        block_type="image",
                        chapter_id="ch_001",
                        source_page=2,
                        source_text="",
                        asset_path=str(img_file),
                        formatting={"width": 1200, "height": 1800, "source_type": "raster"},
                        translation_status=TranslationStatus.SKIPPED.value,
                    ),
                    ContentBlock(
                        block_id="blk_0003",
                        order_index=2,
                        block_type="paragraph",
                        chapter_id="ch_001",
                        source_page=2,
                        source_text="Detailed sensor description paragraph.",
                        translated_text="အဆောက်အအုံ တုန်ခါမှုကို တိုင်းတာရန် အာရုံခံကိရိယာ ရှင်းလင်းချက် ဖြစ်ပါသည်။",
                        translation_status=TranslationStatus.TRANSLATED.value,
                    ),
                ],
            )
            out_pdf = tmp_p / "out_mm.pdf"
            TypstPDFExporter().export_pdf(ir, out_pdf, tmp_p / "ws", notes_mode="none")
            rep = check_rendering(out_pdf, doc=ir)

            err_codes = {i["code"] for i in rep.errors}
            warn_codes = {i["code"] for i in rep.warnings}
            info_codes = {i["code"] for i in rep.infos}

            self.assertEqual(rep.status, "failed")
            self.assertIn("missing_source_raster_figures", err_codes)
            self.assertIn("dropped_source_icons", warn_codes)
            self.assertIn("missing_source_vector_diagrams", warn_codes)
            self.assertIn("slide_orientation_mismatch", info_codes)

            # Now test image_text_page_separation explicitly on an A4 PDF where Page 1 has only the image and Page 2 has text
            sep_pdf = tmp_p / "separated.pdf"
            pdoc = fitz.open()
            pg1 = pdoc.new_page(width=595, height=842)
            pg1.insert_image(fitz.Rect(60, 80, 530, 740), filename=str(img_file))
            pg2 = pdoc.new_page(width=595, height=842)
            pg2.insert_text((72, 120), "မြန်မာဘာသာပြန် စာပိုဒ် ရှည်လျားစွာ ဖော်ပြထားပါသည်။ " * 3)
            pdoc.save(str(sep_pdf))
            pdoc.close()

            rep_sep = check_rendering(sep_pdf, doc=ir)
            sep_warns = {i["code"] for i in rep_sep.warnings}
            self.assertIn("image_text_page_separation", sep_warns)


if __name__ == "__main__":
    unittest.main()

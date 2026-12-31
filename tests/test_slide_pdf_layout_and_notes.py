#!/usr/bin/env python3
"""Regression tests for multi-column slide PDF layout, Typst punctuation, citation normalization,
TOC pagination checks, and non-truncated Translation Notes.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

import fitz  # PyMuPDF

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from engine.notes import (
    MODEL_SUSPECTED_DISCLAIMER_MY,
    _safe_truncate_text,
    validate_and_normalize_model_notes,
)
from exporters.pdf_exporter import (
    TypstPDFExporter,
    _render_translation_notes_typst,
    escape_typst_content,
    normalize_citation_punctuation,
    sanitize_prose_backticks,
)
from parsers.pdf import PDFParser, _clean_joined_lines
from qa.rendering import check_rendering
from qa.structure import check_structure


def _build_synthetic_slide_deck(pdf_path: Path) -> None:
    """Create a self-contained 1280x720 multi-column slide deck mimicking PhoneSHM slide geometries."""
    doc = fitz.open()
    card_fill = (0.90, 0.93, 0.92)
    bg_fill = (0.96, 0.97, 0.96)

    def _new_slide(title_txt: str) -> fitz.Page:
        pg = doc.new_page(width=1280, height=720)
        pg.draw_rect(fitz.Rect(0, 0, 1280, 720), fill=bg_fill, color=None)
        if title_txt:
            pg.insert_text((60, 82), title_txt, fontsize=30)
        return pg

    # Page 1: Cover slide sharing prefix with first chapter heading
    p1 = _new_slide("")
    p1.insert_text((140, 165), "PhoneSHM", fontsize=44)
    p1.insert_text((140, 245), "Turning an Android phone into a structural vibration lab", fontsize=24)
    p1.insert_text((140, 305), "Product concept · Android · 2026", fontsize=15)

    # Page 2: 3x2 grid of numbered cards (Slide 3 layout)
    p2 = _new_slide("From placement to interpretable evidence")
    p2.insert_text((60, 125), "Six field steps, each logged so a session can be reproduced.", fontsize=20)
    grid_cards = [
        (60, 176, "01", "Secure the phone", "Tape or strap it to a slab or column."),
        (460, 176, "02", "Declare the setup", "Record device model and sample request."),
        (860, 176, "03", "Calibrate and time-check", "Estimate offsets and event timestamps."),
        (60, 396, "04", "Record at 100 Hz", "Buffer tri-axial acceleration offline."),
        (460, 396, "05", "Screen signal quality", "Detect gaps, drift and clipping."),
        (860, 396, "06", "Save and review", "Store the session locally with plots."),
    ]
    for x0, y0, num, head, body in grid_cards:
        p2.draw_rect(fitz.Rect(x0, y0, x0 + 360, y0 + 196), fill=card_fill, color=None)
        p2.insert_text((x0 + 24, y0 + 36), num, fontsize=18)
        p2.insert_text((x0 + 24, y0 + 68), head, fontsize=20)
        p2.insert_text((x0 + 24, y0 + 104), body, fontsize=16)

    # Page 3: Asymmetric 2-column with tall right sidebar card (Slide 4 layout)
    p3 = _new_slide("Trust the signal before trusting the peak")
    p3.insert_text((60, 140), "A 100 Hz request is a target, not a guarantee.", fontsize=20)
    p3.insert_text((60, 206), "- Sampling: request 100 Hz from event", fontsize=18)
    p3.insert_text((85, 236), "timestamps.", fontsize=18)
    p3.insert_text((60, 278), "- Orientation: log device axes so mode shapes stay", fontsize=18)
    p3.insert_text((85, 308), "interpretable.", fontsize=18)
    p3.draw_rect(fitz.Rect(880, 150, 1220, 660), fill=card_fill, color=None)
    p3.insert_text((904, 190), "QUALITY GATES", fontsize=14)
    p3.insert_text((936, 235), "Clock continuity", fontsize=18)
    p3.insert_text((936, 295), "Offset stability", fontsize=18)
    p3.insert_text((936, 355), "Repeatability", fontsize=18)
    p3.insert_text((904, 545), "A failed gate lowers the confidence label.", fontsize=14)

    # Page 4: 3-column bulleted cards + bottom evidence section (Slide 6 layout)
    p4 = _new_slide("Classify evidence: mode, ambiguous, or artifact")
    p4.insert_text((60, 125), "Every analysis returns one of three labels.", fontsize=20)
    col3_cards = [
        (60, "Credible mode candidate", ["Persists across segments", "Well above noise floor"]),
        (460, "Ambiguous", ["Weak or broad peak", "Resolution too coarse"]),
        (860, "Likely noise or drift", ["Peak wanders in time", "Tracks handling drift"]),
    ]
    for x0, head, bullets in col3_cards:
        p4.draw_rect(fitz.Rect(x0, 160, x0 + 360, 412), fill=card_fill, color=None)
        p4.insert_text((x0 + 24, 208), head, fontsize=20)
        for bi, btxt in enumerate(bullets):
            by = 268 + bi * 38
            p4.insert_text((x0 + 24, by), "-", fontsize=16)
            p4.insert_text((x0 + 48, by), btxt, fontsize=16)
    p4.insert_text((60, 460), "EVIDENCE USED", fontsize=14)
    p4.insert_text((60, 495), "Persistence across windows and repeatability across sessions.", fontsize=18)

    # Page 5: 5-column screen cards + captions (Slide 7 layout)
    p5 = _new_slide("A focused Compose experience for field use")
    p5.insert_text((60, 125), "Five screens, one Material 3 system.", fontsize=20)
    screens = [
        (60, "LIVE", "X · Y · Z at 100 Hz", "Live preview", "Levels, axes and rate"),
        (297, "RECORD", "10:00 target · offline", "Record session", "Duration and notes"),
        (534, "ANALYSIS", "Peak marked on PSD", "Analysis results", "Peaks, damping, QC"),
        (770, "HISTORY", "", "History", "Saved sessions list"),
        (1007, "BASELINE", "Deviation flagged", "Baseline", "Trends vs baseline"),
    ]
    for x0, tag, inside, cap1, cap2 in screens:
        p5.draw_rect(fitz.Rect(x0, 176, x0 + 213, 476), fill=card_fill, color=None)
        p5.insert_text((x0 + 18, 210), tag, fontsize=14)
        if inside:
            p5.insert_text((x0 + 18, 350), inside, fontsize=14)
        p5.insert_text((x0, 514), cap1, fontsize=18)
        p5.insert_text((x0, 548), cap2, fontsize=16)

    # Page 6: Left 5 module cards + right heading & prose sections (Slide 8 layout)
    p6 = _new_slide("")
    p6.insert_text((60, 72), "MODULES", fontsize=14)
    mods = [
        (88, "ui", "Compose screens · Material 3"),
        (196, "presentation", "ViewModels · immutable UI state"),
        (304, "domain", "Analysis core · pure Kotlin"),
        (412, "data", "Room · app-private files"),
        (520, "platform", "SensorManager · accelerometer stream"),
    ]
    for y0, mname, mdesc in mods:
        p6.draw_rect(fitz.Rect(60, y0, 520, y0 + 96), fill=card_fill, color=None)
        p6.insert_text((84, y0 + 34), mname, fontsize=18)
        p6.insert_text((84, y0 + 62), mdesc, fontsize=14)
    p6.insert_text((580, 134), "Offline-first, testable, UI-independent", fontsize=28)
    p6.insert_text((580, 222), "Pure-Kotlin analysis core", fontsize=20)
    p6.insert_text((580, 254), "Windowing, PSD, peak picking and QC run without Android", fontsize=18)
    p6.insert_text((580, 282), "APIs, so they are unit-testable.", fontsize=18)
    p6.insert_text((580, 322), "Unidirectional state flow", fontsize=20)
    p6.insert_text((580, 354), "Compose observes state; events go up to ViewModels.", fontsize=18)

    # Page 7: Left prose + right schematic card (Slide 9 layout)
    p7 = _new_slide("")
    p7.insert_text((60, 120), "BASELINE TRACKING", fontsize=14)
    p7.insert_text((60, 175), "Measurements become context over time", fontsize=30)
    p7.insert_text((60, 275), "A baseline is a set of repeatable sessions from the same building.", fontsize=18)
    p7.insert_text((60, 345), "New sessions are compared with that reference.", fontsize=18)
    p7.draw_rect(fitz.Rect(800, 110, 1220, 580), fill=card_fill, color=None)
    p7.insert_text((824, 145), "f1 (Hz)", fontsize=15)
    for si, sx in enumerate((872, 952, 1032, 1112), start=1):
        p7.insert_text((sx, 446), f"S{si}", fontsize=14)
    p7.insert_text((824, 498), "Schematic of the tracking view — not measured data.", fontsize=14)
    p7.insert_text((824, 545), "Band = expected scatter of the baseline.", fontsize=14)

    doc.set_toc(
        [
            [1, "Slide 1", 1],
            [1, "Slide 2", 2],
            [1, "Slide 3", 3],
            [1, "Slide 4", 4],
            [1, "Slide 5", 5],
            [1, "Slide 6", 6],
            [1, "Slide 7", 7],
        ]
    )
    doc.save(str(pdf_path))
    doc.close()


class TestSlidePdfLayoutAndNotes(unittest.TestCase):
    def test_multicolumn_slide_card_extraction_and_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "slides.pdf"
            _build_synthetic_slide_deck(pdf_path)

            ir = PDFParser().extract(pdf_path, workspace_dir=tmp_path / "ws")
            by_page: dict[int, list[ContentBlock]] = {}
            for blk in ir.blocks:
                by_page.setdefault(blk.source_page, []).append(blk)

            # Page 2 (Slide 3 grid): cards 01..06 in exact left-to-right row order, cols=3
            p2_cards = [b for b in by_page[2] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p2_cards), 6)
            self.assertEqual(
                [b.source_text.split(" — ")[0] for b in p2_cards],
                ["01", "02", "03", "04", "05", "06"],
            )
            self.assertTrue(all((b.formatting or {}).get("card_grid_cols") == 3 for b in p2_cards))

            # Page 3 (Slide 4 asymmetric 2-col): left list continuations merged, right QUALITY GATES card isolated
            p3_texts = [b.source_text for b in by_page[3]]
            self.assertTrue(any("from event timestamps." in t for t in p3_texts))
            self.assertTrue(any("stay interpretable." in t for t in p3_texts))
            p3_cards = [b for b in by_page[3] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p3_cards), 1)
            self.assertIn("QUALITY GATES", p3_cards[0].source_text)
            self.assertIn("Clock continuity", p3_cards[0].source_text)

            # Page 4 (Slide 6 3-col cards + evidence): bullets stay before text, EVIDENCE USED comes after cards
            p4_cards = [b for b in by_page[4] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p4_cards), 3)
            self.assertIn("- Persists across segments", p4_cards[0].source_text)
            self.assertIn("- Weak or broad peak", p4_cards[1].source_text)
            self.assertIn("- Peak wanders in time", p4_cards[2].source_text)
            p4_texts = [b.source_text for b in by_page[4]]
            last_card_idx = max(i for i, b in enumerate(by_page[4]) if (b.formatting or {}).get("is_card"))
            ev_idx = next(i for i, t in enumerate(p4_texts) if "EVIDENCE USED" in t)
            self.assertGreater(ev_idx, last_card_idx)

            # Page 5 (Slide 7 5-screen cards): HISTORY and BASELINE never merge; captions stay unmerged
            p5_cards = [b for b in by_page[5] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p5_cards), 5)
            self.assertEqual(
                [b.source_text.splitlines()[0] for b in p5_cards],
                ["LIVE", "RECORD", "ANALYSIS", "HISTORY", "BASELINE"],
            )
            p5_texts = [b.source_text for b in by_page[5]]
            self.assertNotIn("HISTORY BASELINE", p5_texts)
            self.assertIn("X · Y · Z at 100 Hz", p5_cards[0].source_text)
            self.assertIn("Levels, axes and rate", p5_texts)
            self.assertIn("Duration and notes", p5_texts)
            self.assertIn("Peaks, damping, QC", p5_texts)

            # Page 6 (Slide 8 5 module cards + right heading & distinct sections)
            p6_cards = [b for b in by_page[6] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p6_cards), 5)
            p6_headings = [b for b in by_page[6] if b.block_type == "heading"]
            self.assertTrue(any("Offline-first, testable, UI-independent" in b.source_text for b in p6_headings))
            p6_non_card_texts = [b.source_text for b in by_page[6] if not (b.formatting or {}).get("is_card")]
            self.assertTrue(any("Pure-Kotlin analysis core" in t for t in p6_non_card_texts))
            self.assertTrue(any("Unidirectional state flow" in t for t in p6_non_card_texts))
            self.assertFalse(
                any("Pure-Kotlin analysis core" in t and "Unidirectional state flow" in t for t in p6_non_card_texts)
            )

            # Page 7 (Slide 9 schematic card): left prose before right schematic card with S1 · S2 · S3 · S4
            p7_cards = [b for b in by_page[7] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p7_cards), 1)
            self.assertIn("f1 (Hz)", p7_cards[0].source_text)
            self.assertIn("S1 · S2 · S3 · S4", p7_cards[0].source_text)

    def test_compound_hyphen_backtick_and_citation_normalization(self) -> None:
        self.assertEqual(
            _clean_joined_lines(["transient peaks and low-", "frequency drift are labelled"]),
            "transient peaks and low-frequency drift are labelled",
        )
        self.assertEqual(
            _clean_joined_lines(["calibrated tri-axial accelero-", "meter hardware"]),
            "calibrated tri-axial accelerometer hardware",
        )
        self.assertEqual(
            sanitize_prose_backticks("မူရင်း `စာသား` နှင့် `low-frequency` ကို ကြည့်ပါ။ stray`"),
            "မူရင်း စာသား နှင့် `low-frequency` ကို ကြည့်ပါ။ stray",
        )
        self.assertEqual(
            normalize_citation_punctuation(
                "Android Sensors, developer.android.com )2026( နှင့် )2026) ကို ကြည့်ပါ [[IMATH_001]]။"
            ),
            "Android Sensors, developer.android.com (2026) နှင့် (2026) ကို ကြည့်ပါ [[IMATH_001]]။",
        )
        self.assertEqual(
            normalize_citation_punctuation("Ref: developer.android.com )2026 Dec)."),
            "Ref: developer.android.com (2026 Dec).",
        )

    def test_typst_orphan_punctuation_and_toc_pagination_and_notes_non_truncation(self) -> None:
        long_burmese = (
            "အရည်အသွေး စစ်ဆေးမှု တံခါး (Quality gate) — ဖြစ်နိုင်ခြေရှိသော peak တစ်ခုသည် "
            "အပိုင်းများတစ်လျှောက် ဆက်လက်တည်ရှိနေရမည် ဖြစ်ပြီး ခဏတာပေါ်လာသော peak များနှင့် "
            "ကြိမ်နှုန်းနိမ့် ရွေ့လျားမှု (low-frequency drift) တို့ကိုမူ အတည်ပြုတင်မြှောက်ခြင်း "
            "မပြုဘဲ သီးခြားအမှတ်အသားဖြင့်သာ ဖော်ပြပါသည်။"
        )
        self.assertGreater(len(long_burmese), 260)

        ch1 = ChapterInfo(
            chapter_id="ch_001",
            order_index=0,
            title="Slide 1",
            translated_title="PhoneSHM",
            start_page=1,
            end_page=1,
            detection_source="toc",
            confidence=0.95,
        )
        ch2 = ChapterInfo(
            chapter_id="ch_002",
            order_index=1,
            title="Slide 2",
            translated_title="စစ်ဆေးမှု လုပ်ငန်းစဉ်",
            start_page=2,
            end_page=2,
            detection_source="toc",
            confidence=0.95,
        )
        blocks = [
            ContentBlock(
                block_id="blk_001",
                order_index=0,
                block_type="heading",
                chapter_id="ch_001",
                section_id="sec_001",
                source_page=1,
                source_text="PhoneSHM",
                translated_text="PhoneSHM",
                translation_status="translated",
                formatting={"heading_level": 1},
            ),
            ContentBlock(
                block_id="blk_002",
                order_index=1,
                block_type="paragraph",
                chapter_id="ch_001",
                section_id="sec_001",
                source_page=1,
                source_text="Android Sensors, developer.android.com (2026).",
                translated_text="Android Sensors, developer.android.com )2026( ကို `စာသား` နှင့် `API` ဖြင့် စစ်ဆေးပါသည်။",
                translation_status="translated",
            ),
            ContentBlock(
                block_id="blk_003",
                order_index=2,
                block_type="heading",
                chapter_id="ch_002",
                section_id="sec_002",
                source_page=2,
                source_text="Quality gate",
                translated_text="စစ်ဆေးမှု လုပ်ငန်းစဉ်",
                translation_status="translated",
                formatting={"heading_level": 1},
            ),
            ContentBlock(
                block_id="blk_004",
                order_index=3,
                block_type="paragraph",
                chapter_id="ch_002",
                section_id="sec_002",
                source_page=2,
                source_text="A candidate must persist across segments; lowfrequency drift is labelled. " * 2,
                translated_text=(
                    "စစ်ဆေးမှု တစ်ခုခု ကျရှုံးပါက ယုံကြည်စိတ်ချရမှု အညွှန်း (confidence label) ကို "
                    "လျှော့ချသတ်မှတ်ပါသည်။ မအောင်မြင်သော ဒေတာကို တိတ်တဆိတ် ခွဲခြမ်းစိတ်ဖြာမှု "
                    "အစီရင်ခံစာထဲသို့ ထည့်သွင်းခြင်း လုံးဝ မပြုလုပ်ပါ။ "
                ) + long_burmese,
                translation_status="translated",
            ),
        ]
        ir = DocumentIR(
            doc_id="slide_reg_test",
            source_path="/tmp/slides.pdf",
            source_sha256="b" * 64,
            source_format="pdf",
            pdf_classification="digital",
            title="PhoneSHM — Turning a Phone into a Structural Vibration Lab",
            translated_title="PhoneSHM — Turning a Phone into a Structural Vibration Lab",
            page_count=2,
            metadata={},
            chapters=[ch1, ch2],
            blocks=blocks,
        )

        # Notes validation keeps >260 char Burmese literal_rendering intact without mid-word cut
        notes = validate_and_normalize_model_notes(
            [
                {
                    "block_id": "blk_004",
                    "category": "possible_source_error",
                    "severity": "info",
                    "source_excerpt": "lowfrequency drift",
                    "note_burmese": "မူရင်းတွင် `low-frequency` ကို `စကားလုံး` အဖြစ် ဆက်ရေးထားပါသည်။",
                    "suggested_term": "low-frequency drift",
                }
            ],
            blocks_by_id={b.block_id: b for b in blocks},
            translated_by_id={b.block_id: (b.translated_text or "") for b in blocks},
        )
        self.assertEqual(len(notes), 1)
        self.assertIn("သီးခြားအမှတ်အသားဖြင့်သာ ဖော်ပြပါသည်။", notes[0].literal_rendering)
        self.assertNotIn("အမှတ်အသ\n", notes[0].literal_rendering)

        # Safe truncation never splits Myanmar combining clusters or leaves stray '['
        very_long = "[မူရင်း " + ("မြန်မာစကားလုံး " * 80) + "ပြီးဆုံးပါသည်။"
        trunc = _safe_truncate_text(very_long, 200)
        self.assertLessEqual(len(trunc), 205)
        self.assertTrue(trunc.endswith("…") or trunc.endswith("။"))
        self.assertFalse(trunc.endswith("["))

        # Check stray leading '[' sanitization in _render_translation_notes_typst
        notes_dicts = [notes[0].to_dict()]
        notes_dicts[0]["source_excerpt"] = "[unclosed excerpt"
        typ_notes, n_cnt = _render_translation_notes_typst(notes_dicts)
        self.assertEqual(n_cnt, 1)
        self.assertNotIn("\\[unclosed excerpt", typ_notes)
        self.assertIn(MODEL_SUSPECTED_DISCLAIMER_MY.strip("[]"), typ_notes)

        # Escaped Typst wraps trailing Myanmar punctuation in #box[...] while retaining WJ
        escaped_p = escape_typst_content("လျှော့ချသတ်မှတ်ပါသည်။")
        self.assertIn("\u2060။", escaped_p)
        self.assertIn("#box[", escaped_p)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_pdf = tmp_path / "out.pdf"
            res = TypstPDFExporter().export_pdf(
                ir,
                out_pdf,
                tmp_path / "ws",
                translation_notes=notes_dicts,
                notes_mode="appendix",
                keep_typ=True,
            )
            self.assertTrue(out_pdf.exists())
            self.assertGreater(res.blocks_rendered, 0)

            pdf_doc = fitz.open(str(out_pdf))
            full_text = "\n".join(pg.get_text("text") for pg in pdf_doc)
            for pg_i, pg in enumerate(pdf_doc, start=1):
                for ln in (pg.get_text("text") or "").splitlines():
                    self.assertFalse(
                        ln.strip().lstrip("\u2060").startswith(("။", "၊")),
                        f"Orphan punctuation line on page {pg_i}: {ln!r}",
                    )
            pdf_doc.close()

            self.assertIn("developer.android.com (2026)", full_text)
            self.assertNotIn(")2026(", full_text)
            self.assertNotIn("`", full_text)

            st_res = check_structure(ir, output_pdf_path=out_pdf, translation_notes=notes_dicts)
            self.assertEqual(st_res["status"], "passed", st_res.get("issues"))

            rend_res = check_rendering(out_pdf, doc=ir)
            self.assertEqual(rend_res.status, "passed", rend_res.errors + rend_res.warnings)
            self.assertFalse(
                any(
                    i.get("code") == "orphan_myanmar_punctuation_line"
                    for i in (rend_res.errors + rend_res.warnings)
                )
            )


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Comprehensive unit & integration tests for xlate v1.2 MVP capabilities:
- Auto Tone Selection & mixed-register rules (engine/tone.py)
- Strict non-mutation & structured Translation Notes (engine/notes.py, engine/ir.py)
- Interactive Intake & pre-flight clarification (engine/intake.py, CLIs)
- Token & cost guardrails (compact prompt, compact glossary, skips, dedupe, math chunking, targeted retry)
- Typst PDF rendering (--notes-mode appendix|chapter-end|none) & QA validation (completeness + structure)
- SQLite v2 -> v3 migration & cache invalidation backward compatibility (temp copy only!)
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.context_manager import ContextManager, DEFAULT_STYLE_PATH
from engine.glossary import GlossaryManager
from engine.intake import build_intake_plan, format_intake_prompt
from engine.ir import (
    ChapterInfo,
    ContentBlock,
    DocumentIR,
    StateStore,
    compute_sha256,
    compute_source_text_sha256,
)
from engine.model_adapter import ModelAdapter
from engine.notes import (
    MODEL_SUSPECTED_DISCLAIMER_MY,
    analyze_extraction_uncertainty,
    load_note_overrides,
    save_translation_notes_report,
    summarize_translation_notes,
    validate_and_normalize_model_notes,
)
from engine.tone import (
    DEFAULT_LEGACY_REGISTER,
    TONE_PRESETS,
    classify_block_sub_register,
    compute_tone_config_hash,
    detect_document_type,
    resolve_tone_profile,
)
from engine.translator import DocumentTranslator, TranslationConfig
from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import _annotate_extraction_telemetry
from processors.chunking import TranslationChunk, build_chunks, classify_block
from qa.completeness import validate_translation_notes
from qa.structure import check_structure


def _make_doc(
    *,
    doc_id: str = "test_doc_001",
    title: str = "Introduction to Linear Algebra",
    chapters: list[ChapterInfo] | None = None,
    blocks: list[ContentBlock] | None = None,
    source_path: str = "/tmp/fake_source.pdf",
) -> DocumentIR:
    chs = chapters or [
        ChapterInfo(
            chapter_id="ch_001",
            order_index=0,
            title="Chapter 1: Vectors",
            start_page=1,
            end_page=2,
            detection_source="toc",
            confidence=0.95,
            start_block_id="blk_001",
            end_block_id="blk_002",
        )
    ]
    blks = blocks or [
        ContentBlock(
            block_id="blk_001",
            order_index=0,
            block_type="heading",
            chapter_id="ch_001",
            section_id="sec_001",
            source_page=1,
            source_text="Chapter 1: Vectors and Derivatives",
            translated_text="အခန်း ၁ - ဗက်တာများနှင့် ဒယ်ရီဗေးတစ်များ",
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
            source_text="Let x denote a vector with gradient 2 and loss 3.50 in this exercise.",
            translated_text="ဤလေ့ကျင့်ခန်းတွင် x သည် gradient 2 နှင့် loss 3.50 ရှိသော vector ကို ရည်ညွှန်းသည်။",
            translation_status="translated",
        ),
    ]
    return DocumentIR(
        doc_id=doc_id,
        source_path=source_path,
        source_sha256="a" * 64,
        source_format="pdf",
        pdf_classification="digital",
        title=title,
        translated_title="လီနီယာ အယ်လ်ဂျီဘရာ နိဒါန်း",
        page_count=2,
        metadata={},
        chapters=chs,
        blocks=blks,
    )


class TestAutoToneSelection(unittest.TestCase):
    def test_all_presets_present(self) -> None:
        expected = {
            "default",
            "academic_paper",
            "textbook_tutorial",
            "technical_manual",
            "legal_document",
            "business_report",
            "general_article",
            "fiction_narrative",
        }
        self.assertEqual(set(TONE_PRESETS.keys()), expected)

    def test_priority_chain_and_custom_free_text(self) -> None:
        detected_legal = detect_document_type(
            {
                "title": "Master Services Agreement",
                "chapters": [{"title": "Article 1 Definitions"}],
            },
            blocks=[
                ContentBlock(
                    block_id="leg1",
                    order_index=0,
                    block_type="paragraph",
                    chapter_id="ch_001",
                    source_text="Pursuant to Article 1, the Vendor shall indemnify and remain liable for breach hereof.",
                )
            ],
        )
        self.assertEqual(detected_legal.doc_type, "legal_document")
        self.assertGreaterEqual(detected_legal.confidence, 0.55)

        # 1. Explicit custom free-text --tone overrides everything
        custom = resolve_tone_profile(
            explicit_tone="Warm conversational Burmese for high school students",
            detected=detected_legal,
        )
        self.assertEqual(custom.source, "explicit_custom")
        self.assertEqual(custom.preset_id, "custom")
        self.assertIn("Warm conversational Burmese", custom.register)

        # 2. Explicit preset alias overrides auto-detected type
        preset = resolve_tone_profile(explicit_tone="textbook", detected=detected_legal)
        self.assertEqual(preset.source, "explicit_preset")
        self.assertEqual(preset.preset_id, "textbook_tutorial")
        self.assertTrue(preset.mixed_register)

        # 3. Auto-detected wins when no explicit override
        auto_prof = resolve_tone_profile(detected=detected_legal)
        self.assertEqual(auto_prof.source, "auto_detected")
        self.assertEqual(auto_prof.preset_id, "legal_document")
        self.assertFalse(auto_prof.mixed_register)

        # 4. General fallback -> default preset
        low_conf = detect_document_type({"title": "Notes", "chapters": [{"title": "Part A"}]})
        default_prof = resolve_tone_profile(detected=low_conf)
        self.assertEqual(default_prof.source, "default")
        self.assertEqual(default_prof.preset_id, "default")

    def test_heuristic_document_type_signals(self) -> None:
        cases = [
            (
                "Attention Is All You Need",
                [{"title": "Abstract"}, {"title": "1 Introduction"}, {"title": "References"}],
                [ContentBlock(block_id="b1", order_index=0, block_type="paragraph", chapter_id="ch_001", source_text="arXiv:1706.03762 et al. Abstract experiments methodology.")],
                "academic_paper",
            ),
            (
                "Deep Learning Textbook",
                [{"title": "Chapter 1"}, {"title": "Exercises and Theorem 2"}],
                [ContentBlock(block_id="b1", order_index=0, block_type="paragraph", chapter_id="ch_001", source_text="Definition 1.1 Proof Exercise 3 Corollary Learning Objectives")],
                "textbook_tutorial",
            ),
            (
                "CLI User Manual and Installation Guide",
                [{"title": "Installation"}, {"title": "CLI Configuration Reference"}],
                [ContentBlock(block_id="b1", order_index=0, block_type="paragraph", chapter_id="ch_001", source_text="Prerequisites setup troubleshoot warning API CLI")],
                "technical_manual",
            ),
            (
                "Q4 Financial Performance & Revenue Report",
                [{"title": "Executive Summary"}, {"title": "Fiscal Revenue Outlook"}],
                [ContentBlock(block_id="b1", order_index=0, block_type="paragraph", chapter_id="ch_001", source_text="quarterly KPI YoY stakeholders market share")],
                "business_report",
            ),
            (
                "A Mystery Novel",
                [{"title": "Chapter 1: Once Upon a Time"}],
                [ContentBlock(block_id="b1", order_index=0, block_type="paragraph", chapter_id="ch_001", source_text='"Hello," she whispered softly as the protagonist walked through the night.')],
                "fiction_narrative",
            ),
        ]
        for title, chs, blks, expected_dt in cases:
            det = detect_document_type({"title": title, "chapters": chs}, blocks=blks)
            self.assertEqual(det.doc_type, expected_dt, f"Failed for {title}: {det}")

    def test_mixed_register_and_config_hash_compat(self) -> None:
        tp = resolve_tone_profile(explicit_tone="textbook_tutorial")
        blk_prose = ContentBlock(
            block_id="p1", order_index=0, block_type="paragraph", chapter_id="ch_001",
            source_text="Intuitively, a derivative measures how fast a quantity changes.",
        )
        blk_thm = ContentBlock(
            block_id="p2", order_index=1, block_type="paragraph", chapter_id="ch_001",
            source_text="Theorem 2.1: If f is differentiable [[IMATH_001]], then its Jacobian is unique.",
        )
        self.assertEqual(classify_block_sub_register(blk_prose, tp), "body_accessible")
        self.assertEqual(classify_block_sub_register(blk_thm, tp), "formal_technical")

        tp_uniform = resolve_tone_profile(explicit_tone="textbook_tutorial", mixed_register=False)
        self.assertIsNone(classify_block_sub_register(blk_thm, tp_uniform))

        def_prof = resolve_tone_profile()
        h_default, is_leg_def = compute_tone_config_hash(DEFAULT_LEGACY_REGISTER, None, def_prof)
        h_none, is_leg_none = compute_tone_config_hash(DEFAULT_LEGACY_REGISTER, None, None)
        self.assertTrue(is_leg_def)
        self.assertTrue(is_leg_none)
        self.assertEqual(h_default, h_none)

        h_legal, is_leg_legal = compute_tone_config_hash("Strict formal legal/statutory Burmese", None, resolve_tone_profile(explicit_tone="legal_document"))
        self.assertFalse(is_leg_legal)
        self.assertNotEqual(h_legal, h_default)


class TestNotesAndStateStore(unittest.TestCase):
    def test_sqlite_source_text_immutable_and_extraction_uncertainty(self) -> None:
        blk_notdef = ContentBlock(
            block_id="blk_001", order_index=0, block_type="paragraph", chapter_id="ch_001",
            source_page=1, source_text="Corrupted glyph \ufffd and ligature oﬀthe sample",
        )
        blk_split = ContentBlock(
            block_id="blk_002", order_index=1, block_type="paragraph", chapter_id="ch_001",
            source_page=1, source_text="This sentence breaks across the page without ending",
        )
        blk_next = ContentBlock(
            block_id="blk_003", order_index=2, block_type="paragraph", chapter_id="ch_001",
            source_page=2, source_text="cleanly on the next page.",
        )
        blk_ocr = ContentBlock(
            block_id="blk_004", order_index=3, block_type="equation", chapter_id="ch_001",
            source_page=2, source_text="[Equation 2.1 crop]",
            asset_path="/tmp/eq21.png",
            formatting={"is_ocr": True, "manual_review_required": True, "ocr_confidence": 61.5},
        )
        orig_texts = {b.block_id: b.source_text for b in (blk_notdef, blk_split, blk_next, blk_ocr)}
        _annotate_extraction_telemetry([blk_notdef, blk_split, blk_next, blk_ocr])

        # Strictly non-mutating on source_text
        self.assertEqual(blk_notdef.source_text, orig_texts["blk_001"])
        self.assertGreater(blk_notdef.formatting.get("notdef_count", 0), 0)
        self.assertIn("oﬀthe", blk_notdef.formatting.get("ligature_artifacts", []))
        self.assertTrue(blk_split.formatting.get("split_sentence_boundary"))

        ir = _make_doc(blocks=[blk_notdef, blk_split, blk_next, blk_ocr])
        notes = analyze_extraction_uncertainty(ir)
        excerpts = [n.source_excerpt for n in notes]
        self.assertGreaterEqual(len(notes), 4)
        self.assertTrue(any("oﬀthe" in e for e in excerpts))
        self.assertTrue(all(n.category == "extraction_uncertainty" for n in notes))

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with StateStore(db_path) as store:
                store.upsert_document(ir)
                store.upsert_translation_notes(notes)
                # Verify trg_blocks_immutable_source_text still blocks direct source_text mutation
                with self.assertRaises(sqlite3.DatabaseError):
                    store._conn.execute("UPDATE blocks SET source_text = 'hacked' WHERE block_id = 'blk_001'")

                loaded_notes = store.get_translation_notes()
                self.assertEqual(len(loaded_notes), len(notes))

                # Override dismissal works cleanly
                ov_path = Path(tmp) / "overrides.json"
                ov_path.write_text(
                    json.dumps([{"note_id": notes[0].note_id, "status": "dismissed"}]),
                    encoding="utf-8",
                )
                for ov in load_note_overrides(ov_path):
                    self.assertTrue(
                        store.apply_translation_note_override(ov["note_id"], status=ov.get("status"))
                    )
                active_only = store.get_translation_notes(include_dismissed=False)
                self.assertEqual(len(active_only), len(notes) - 1)

                rep_path = Path(tmp) / "notes_report.json"
                save_translation_notes_report(rep_path, ir.doc_id, store.get_translation_notes())
                rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
                self.assertEqual(rep_data["count"], len(notes))
                self.assertEqual(rep_data["summary"]["dismissed"], 1)

    def test_validate_and_normalize_model_notes_anti_hallucination(self) -> None:
        blk = ContentBlock(
            block_id="blk_010", order_index=0, block_type="paragraph", chapter_id="ch_001",
            source_page=3, source_text="In Table 1, 2 + 2 = 5 under rounding error.",
        )
        raw = [
            {
                "block_id": "blk_010",
                "category": "possible_source_error",
                "severity": "warning",
                "source_excerpt": "2 + 2 = 5",
                "note_burmese": "မူရင်းစာသားတွင် 2 + 2 = 5 ဟု ရေးထားသော်လည်း ပုံမှန်အားဖြင့် 4 ဖြစ်နိုင်ပါသည်။",
            },
            {
                # Hallucinated excerpt not present in source_text -> MUST be rejected!
                "block_id": "blk_010",
                "category": "possible_source_error",
                "severity": "warning",
                "source_excerpt": "999 != 123",
                "note_burmese": "ဤအချက် မူရင်းတွင်မရှိပါ။",
            },
            {
                # Unknown category -> rejected
                "block_id": "blk_010",
                "category": "invented_cat",
                "source_excerpt": "rounding error",
                "note_burmese": "စမ်းသပ်ချက်",
            },
        ]
        norm = validate_and_normalize_model_notes(
            raw,
            blocks_by_id={"blk_010": blk},
            translated_by_id={"blk_010": "ဇယား ၁ တွင် 2 + 2 = 5 ဖြစ်သည်။"},
        )
        self.assertEqual(len(norm), 1)
        n = norm[0]
        self.assertEqual(n.origin, "model_suspected")
        self.assertFalse(n.confirmed)
        self.assertTrue(n.needs_review)
        self.assertEqual(n.source_excerpt, "2 + 2 = 5")
        self.assertIn("ဇယား ၁", n.literal_rendering)

    def test_v2_db_migration_and_config_invalidation_on_temp_copy(self) -> None:
        src_db = REPO_ROOT / "workspace" / "progress" / "1802_01528v3_5ec0f6fc.db"
        if not src_db.exists():
            self.skipTest("Sample v2 DB 1802_01528v3_5ec0f6fc.db not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_db = Path(tmp) / src_db.name
            shutil.copy2(src_db, tmp_db)

            with StateStore(tmp_db) as store:
                self.assertEqual(store.get_schema_version(), 3)
                backfilled = store.backfill_source_text_hashes()
                self.assertGreaterEqual(backfilled, 0)
                blocks_before = store.get_blocks()
                translated_before = sum(1 for b in blocks_before if b.translation_status == "translated")
                self.assertGreater(translated_before, 0)

                # Legacy default must NOT invalidate migrated Phase 1/2 cache!
                h_def, is_leg = compute_tone_config_hash(DEFAULT_LEGACY_REGISTER, None, resolve_tone_profile())
                inv1 = store.invalidate_for_config_change(h_def, is_legacy_default=is_leg)
                self.assertEqual(inv1["invalidated_block_ids"], [])

                # Switching to a non-default preset (legal_document) invalidates cached translated blocks
                h_legal, is_leg2 = compute_tone_config_hash(
                    "Strict formal legal/statutory Burmese", None, resolve_tone_profile(explicit_tone="legal_document")
                )
                inv2 = store.invalidate_for_config_change(h_legal, is_legacy_default=is_leg2)
                self.assertGreater(len(inv2["invalidated_block_ids"]), 0)


class TestIntakeAndTokenGuardrails(unittest.TestCase):
    def test_intake_plan_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample_textbook.pdf"
            doc = fitz.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Deep Learning Textbook\nChapter 1: Vectors\nTheorem 1: Definition and Proof.")
            p2 = doc.new_page()
            p2.insert_text((72, 72), "Chapter 2: Gradients\nExercise 1: Compute gradient.")
            doc.set_toc([[1, "Chapter 1: Vectors", 1], [1, "Chapter 2: Gradients", 2]])
            doc.save(str(pdf_path))
            doc.close()

            ws_ro = Path(tmp) / "ro_ws"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_document.py"),
                    "--input", str(pdf_path),
                    "--workspace", str(ws_ro),
                    "--intake",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            out = json.loads(proc.stdout)
            plan = out["intake_plan"]
            self.assertFalse(plan.get("manifest_written", False))
            self.assertFalse((ws_ro / ".mmxlate" / "manifest.json").exists())
            ids = {c["id"] for c in plan["clarifications"]}
            self.assertIn("output_target", ids)
            self.assertIn("tone_confirmation", ids)
            self.assertIn("chapter_scope", ids)
            self.assertFalse(plan["ready"])
            self.assertFalse(plan["slots_ready"])
            self.assertIn("tone", format_intake_prompt(plan).lower())

            # Providing explicit args reduces clarifications
            clear_plan = build_intake_plan(
                source_path=str(pdf_path),
                inspection_report=out["inspection"],
                output_path=str(Path(tmp) / "out_mm.pdf"),
                output_format="pdf",
                mode="chapter",
                chapter="2",
                explicit_tone="textbook_tutorial",
            )
            self.assertTrue(clear_plan["ready"])

    def test_compact_prompt_skips_math_chunking_and_mock_translator(self) -> None:
        # 1. Code-level skips (URL-only, number-only, placeholder-only)
        self.assertFalse(classify_block(ContentBlock(block_id="s1", order_index=0, block_type="paragraph", chapter_id="c1", source_text="https://example.org/paper")).is_translatable)
        self.assertFalse(classify_block(ContentBlock(block_id="s2", order_index=1, block_type="paragraph", chapter_id="c1", source_text="123.45 - 67%")).is_translatable)
        self.assertFalse(classify_block(ContentBlock(block_id="s3", order_index=2, block_type="paragraph", chapter_id="c1", source_text="[[IMATH_001]]")).is_translatable)

        # 2. Math-weighted chunking breaks heavy IMATH paragraphs smaller
        heavy = ContentBlock(
            block_id="m1", order_index=0, block_type="paragraph", chapter_id="c1",
            source_text="See " + " ".join(f"[[IMATH_{i:03d}]]" for i in range(1, 20)),
        )
        other = ContentBlock(
            block_id="m2", order_index=1, block_type="paragraph", chapter_id="c1",
            source_text="Short follow-up prose.",
        )
        chunks = build_chunks([heavy, other], all_blocks=[heavy, other], max_chars=1200, max_blocks=10, imath_weight=80)
        self.assertEqual(len(chunks), 2)

        # 3. Compact prompt size vs full STYLE.md while preserving exact style_sha256
        tp = resolve_tone_profile(explicit_tone="textbook_tutorial")
        cm_full = ContextManager(DEFAULT_STYLE_PATH, document_title="Test", tone_profile=tp, compact_prompt=False)
        cm_compact = ContextManager(DEFAULT_STYLE_PATH, document_title="Test", tone_profile=tp, compact_prompt=True)
        self.assertEqual(cm_full.style_sha256, compute_sha256(DEFAULT_STYLE_PATH))
        self.assertEqual(cm_compact.style_sha256, cm_full.style_sha256)

        gm = GlossaryManager.load(REPO_ROOT / "config" / "glossary.json")
        sample_blk = ContentBlock(
            block_id="b1", order_index=0, block_type="paragraph", chapter_id="c1",
            source_text="The gradient and Jacobian of a vector function measure sensitivity.",
        )
        ch = TranslationChunk(
            chunk_id="chunk_0001",
            chapter_id="c1",
            section_id="s1",
            section_heading="Section 1",
            blocks=[sample_blk],
        )
        matched = gm.match_blocks(ch.blocks)
        p_compact = cm_compact.build_chunk_prompt(ch, cm_compact.protect_chunk(ch), matched)
        p_full = cm_full.build_chunk_prompt(ch, cm_full.protect_chunk(ch), matched)
        self.assertLess(len(p_compact), len(p_full) * 0.55)
        self.assertIn("formal_technical", p_compact)

        # 4. End-to-end mock translator test: dedupe + targeted single-block retry + notes persistence
        calls: list[list[str]] = []

        class MockAdapter(ModelAdapter):
            def translate_chunk(self, prompt: str, schema_path: Path, *, chunk_id: str) -> dict[str, Any]:
                # Extract block IDs appearing in chunk JSON input
                ids = []
                for bid in ("b_ok", "b_bad", "b_dup"):
                    if f'"block_id": "{bid}"' in prompt:
                        ids.append(bid)
                calls.append(ids)
                # First call has b_ok clean + b_bad contaminated with Zawgyi -> forces targeted retry of ONLY b_bad!
                if len(calls) == 1:
                    return {
                        "chunk_id": chunk_id,
                        "translations": [
                            {"block_id": "b_ok", "translated_text": "ဗက်တာများသည် အခြေခံ သဘောတရား ဖြစ်သည်။", "notes": None},
                            {"block_id": "b_bad", "translated_text": "ေဇာ္ဂ်ီ အမွား 2 + 2 = 5", "notes": None},
                        ],
                        "translation_notes": [
                            {
                                "block_id": "b_bad",
                                "category": "possible_source_error",
                                "severity": "warning",
                                "source_excerpt": "2 + 2 = 5",
                                "note_burmese": "မူရင်းစာပိုဒ်တွင် 2 + 2 = 5 ဟု ဖော်ပြထားပါသည်။",
                            }
                        ],
                        "unresolved_terms": [],
                        "warnings": [],
                    }
                return {
                    "chunk_id": chunk_id,
                    "translations": [
                        {"block_id": "b_bad", "translated_text": "ဤနေရာတွင် 2 + 2 = 5 ဟု ရေးသားထားသည်။", "notes": None},
                    ],
                    "translation_notes": [
                        {
                            "block_id": "b_bad",
                            "category": "possible_source_error",
                            "severity": "warning",
                            "source_excerpt": "2 + 2 = 5",
                            "note_burmese": "မူရင်းစာပိုဒ်တွင် 2 + 2 = 5 ဟု ဖော်ပြထားပါသည်။",
                        }
                    ],
                    "unresolved_terms": [],
                    "warnings": [],
                }

        b1 = ContentBlock(block_id="b_ok", order_index=0, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="Vectors are fundamental concepts in linear algebra.")
        b2 = ContentBlock(block_id="b_bad", order_index=1, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="Consider the claim 2 + 2 = 5 for illustration.")
        b3 = ContentBlock(block_id="b_dup", order_index=2, block_type="paragraph", chapter_id="ch_002", source_page=2, source_text="Vectors are fundamental concepts in linear algebra.")
        chs = [
            ChapterInfo(chapter_id="ch_001", order_index=0, title="Chapter 1", start_page=1, end_page=1, start_block_id="b_ok", end_block_id="b_bad"),
            ChapterInfo(chapter_id="ch_002", order_index=1, title="Chapter 2", start_page=2, end_page=2, start_block_id="b_dup", end_block_id="b_dup"),
        ]
        doc_ir = _make_doc(doc_id="mock_doc", title="Linear Algebra", chapters=chs, blocks=[b1, b2, b3])

        with tempfile.TemporaryDirectory() as tmp:
            dbp = Path(tmp) / "mock.db"
            rdir = Path(tmp) / "reports"
            with StateStore(dbp) as store:
                store.upsert_document(doc_ir, style_sha256=compute_sha256(DEFAULT_STYLE_PATH))

            cfg = TranslationConfig(
                db_path=dbp,
                reports_dir=rdir,
                tone="textbook_tutorial",
                compact_prompt=True,
                deduplicate_blocks=True,
                max_chunk_attempts=2,
            )
            tr = DocumentTranslator(cfg, adapter=MockAdapter())
            summary = tr.run()

            self.assertEqual(len(calls), 2)
            # Call 2 MUST retry ONLY the single failing block b_bad (not b_ok)!
            self.assertEqual(calls[1], ["b_bad"])
            # ch_002's b_dup MUST be deduplicated without a 3rd model call!
            self.assertEqual(summary.deduped_blocks, 1)
            self.assertEqual(summary.failed_blocks, 0)
            self.assertEqual(summary.translation_notes_count, 1)
            self.assertTrue(Path(summary.translation_notes_path).exists())


class TestExporterAndQA(unittest.TestCase):
    def test_typst_notes_rendering_and_qa_validation(self) -> None:
        doc_ir = _make_doc(
            doc_id="typst_notes_test",
            chapters=[
                ChapterInfo(chapter_id="ch_001", order_index=0, title="Chapter 1: Basics", start_page=1, end_page=1, start_block_id="blk_001", end_block_id="blk_002"),
                ChapterInfo(chapter_id="ch_002", order_index=1, title="Chapter 2: Advanced", start_page=2, end_page=2, start_block_id="blk_003", end_block_id="blk_003"),
            ],
            blocks=[
                ContentBlock(block_id="blk_001", order_index=0, block_type="heading", chapter_id="ch_001", source_page=1, source_text="Chapter 1: Basics", translated_text="အခန်း ၁ - အခြေခံ", translation_status="translated", formatting={"heading_level": 1}),
                ContentBlock(block_id="blk_002", order_index=1, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="Suppose x = 5 and y = 10.", translated_text="x = 5 နှင့် y = 10 ဟု ယူဆပါ။", translation_status="translated"),
                ContentBlock(block_id="blk_003", order_index=2, block_type="paragraph", chapter_id="ch_002", source_page=2, source_text="The tensor gradient is unique.", translated_text="tensor gradient သည် တစ်ခုတည်းသာ ဖြစ်သည်။", translation_status="translated"),
            ],
        )
        notes = [
            {
                "note_id": "note_active_model",
                "category": "possible_source_error",
                "severity": "warning",
                "needs_review": True,
                "origin": "model_suspected",
                "confirmed": False,
                "status": "open",
                "chapter_id": "ch_001",
                "block_id": "blk_002",
                "source_page": 1,
                "source_excerpt": "x = 5 [test]",
                "literal_rendering": "x = 5",
                "note_burmese": "မူရင်းတန်ဖိုးကို မပြင်ဆင်ဘဲ မှတ်သားထားပါသည်။",
            },
            {
                "note_id": "note_dismissed_1",
                "category": "terminology_ambiguity",
                "severity": "info",
                "needs_review": False,
                "origin": "model_suspected",
                "confirmed": False,
                "status": "dismissed",
                "chapter_id": "ch_002",
                "block_id": "blk_003",
                "source_page": 2,
                "source_excerpt": "tensor",
                "note_burmese": "ပယ်ဖျက်ပြီး မှတ်ချက် DISMISSED_MARKER_XYZ။",
            },
        ]

        # QA note validation
        val_ok = validate_translation_notes(notes, doc_ir.blocks)
        self.assertEqual(val_ok["status"], "passed")
        self.assertEqual(val_ok["active_notes"], 1)

        # Silent mutation check in qa/structure.py
        mutated_ir = _make_doc(
            blocks=[
                ContentBlock(block_id="blk_002", order_index=0, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="Suppose x = 5 and y = 10.", translated_text="x = 6 နှင့် y = 10 ဟု ယူဆပါ။", translation_status="translated"),
            ]
        )
        st_mut = check_structure(mutated_ir, translation_notes=[notes[0]])
        self.assertEqual(st_mut["status"], "failed")
        self.assertTrue(any(i["code"] == "possible_silent_mutation" for i in st_mut["issues"]))

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            exporter = TypstPDFExporter()

            # 1. Appendix mode (default)
            out_app = Path(tmp) / "book_appendix.pdf"
            res_app = exporter.export_pdf(doc_ir, out_app, ws, translation_notes=notes, notes_mode="appendix")
            self.assertEqual(res_app.translation_notes_rendered, 1)
            pdf_app = fitz.open(str(out_app))
            txt_app = "\n".join(pg.get_text("text") for pg in pdf_app)
            pdf_app.close()
            txt_app_flat = re.sub(r"\s+", "", txt_app)
            disc_flat = re.sub(r"\s+", "", MODEL_SUSPECTED_DISCLAIMER_MY)
            self.assertIn("Translation Notes", txt_app)
            self.assertIn(disc_flat, txt_app_flat)
            self.assertEqual(txt_app_flat.count(disc_flat), 1)
            self.assertNotIn("DISMISSED_MARKER_XYZ", txt_app)

            # Check Typst source has first-line-indent & linebreaks: "optimized"
            typ_src = res_app.typ_path.read_text(encoding="utf-8")
            self.assertIn("first-line-indent: (amount: 1.8em, all: true)", typ_src)
            self.assertIn('linebreaks: "optimized"', typ_src)

            # 2. Chapter-end mode
            out_che = Path(tmp) / "book_che.pdf"
            res_che = exporter.export_pdf(doc_ir, out_che, ws, translation_notes=notes, notes_mode="chapter-end")
            self.assertEqual(res_che.translation_notes_rendered, 1)

            # 3. None mode
            out_none = Path(tmp) / "book_none.pdf"
            res_none = exporter.export_pdf(doc_ir, out_none, ws, translation_notes=notes, notes_mode="none")
            self.assertEqual(res_none.translation_notes_rendered, 0)
            pdf_none = fitz.open(str(out_none))
            txt_none = "\n".join(pg.get_text("text") for pg in pdf_none)
            pdf_none.close()
            self.assertNotIn("Translation Notes", txt_none)

            # 4. Translation Notes containing [[IMATH_NNN]] render math instead of leaking raw tokens
            imath_doc = _make_doc(
                doc_id="notes_imath_render_test",
                blocks=[
                    ContentBlock(
                        block_id="blk_m1",
                        order_index=0,
                        block_type="paragraph",
                        chapter_id="ch_001",
                        source_page=1,
                        source_text="Consider function [[IMATH_001]] carefully.",
                        translated_text="ဖန်ရှင် [[IMATH_001]] ကို သေချာစွာ စဉ်းစားပါ။",
                        translation_status="translated",
                        formatting={
                            "inline_math": [
                                {"token": "[[IMATH_001]]", "text": "f(x)", "typst": "f(x)"}
                            ]
                        },
                    ),
                ],
            )
            imath_notes = [
                {
                    "note_id": "note_imath_1",
                    "category": "possible_source_error",
                    "severity": "info",
                    "needs_review": True,
                    "origin": "model_suspected",
                    "confirmed": False,
                    "status": "open",
                    "chapter_id": "ch_001",
                    "block_id": "blk_m1",
                    "source_page": 1,
                    "source_excerpt": "Consider function [[IMATH_001]]",
                    "literal_rendering": "ဖန်ရှင် [[IMATH_001]] ကို စဉ်းစားပါ။",
                    "note_burmese": "[[IMATH_001]] ကို မူရင်းအတိုင်း ထိန်းသိမ်းထားသည်။",
                }
            ]
            out_imath_pdf = Path(tmp) / "notes_imath.pdf"
            res_im = exporter.export_pdf(
                imath_doc, out_imath_pdf, ws, translation_notes=imath_notes, notes_mode="appendix"
            )
            self.assertEqual(res_im.translation_notes_rendered, 1)
            pdf_im = fitz.open(str(out_imath_pdf))
            txt_im = "\n".join(pg.get_text("text") for pg in pdf_im)
            pdf_im.close()
            self.assertNotIn("[[IMATH_", txt_im)
            self.assertIn("Translation Notes", txt_im)
            self.assertNotIn("Translation Notes", txt_none)

    def test_modern_pdf_tables_cards_code_inline_guardrails_and_typst_layout(self) -> None:
        from parsers.pdf import PDFParser

        sample_pdf = Path("/storage/emulated/0/Download/building-agent-swarms-gemini-4-neon.pdf")
        if not sample_pdf.exists():
            self.skipTest("building-agent-swarms-gemini-4-neon.pdf not present")

        with tempfile.TemporaryDirectory() as tmp:
            ir = PDFParser().extract(source_path=sample_pdf, workspace_dir=tmp)
            by_page: dict[int, list[ContentBlock]] = {}
            for b in ir.blocks:
                by_page.setdefault(int(b.source_page or 0), []).append(b)

            # 1. Page 1 subtitle & footer not mangled into [[IMATH_NNN]], cover title tagged cleanly
            p1_texts = " ".join(b.source_text or "" for b in by_page.get(1, []))
            self.assertIn("Full Course From Scratch", p1_texts)
            self.assertNotIn("[[IMATH_", p1_texts)
            self.assertTrue(any((b.formatting or {}).get("is_document_title") for b in by_page.get(1, [])))

            # 2. Horizontal-rule tables on pages 2, 3, 6, 7, 12, 15 with clean word spacing
            for pno in (2, 3, 6, 7, 12, 15):
                tbls = [b for b in by_page.get(pno, []) if b.block_type == "table"]
                self.assertGreaterEqual(len(tbls), 1, f"Expected table block on page {pno}")
            p2_tbl = next(b for b in by_page[2] if b.block_type == "table")
            self.assertIn("What Gemini 4 Neon is", p2_tbl.source_text)
            p12_imgs = [b for b in by_page[12] if b.block_type in ("image", "figure")]
            self.assertEqual(p12_imgs, [])
            p12_tbl = next(b for b in by_page[12] if b.block_type == "table")
            self.assertIn("ADK piece", p12_tbl.source_text)

            # 3. Page 3 stat cards (1M, 4, $3 / $15, $0.15) are is_card paragraphs (never headings), intact subtext & prose merges
            p3_cards = [b for b in by_page[3] if (b.formatting or {}).get("is_card")]
            self.assertEqual(len(p3_cards), 4)
            self.assertTrue(all(b.block_type == "paragraph" for b in p3_cards))
            p3_card_txt = "\n".join(b.source_text or "" for b in p3_cards)
            self.assertIn("95% discount", p3_card_txt)
            self.assertIn("token context window", p3_card_txt)
            self.assertTrue(any("gemini-4-neon" in (b.source_text or "") for b in by_page[3]))
            p3_prose = [b for b in by_page[3] if b.block_type == "paragraph" and not (b.formatting or {}).get("is_card")]
            self.assertTrue(any("Google released Gemini 4 Neon" in (b.source_text or "") and "long-horizon work." in (b.source_text or "") for b in p3_prose))

            # 4. Page 9, 10, 11, 12 code boxes preserve =, +, variables, id: str, return r.parsed, and ])
            p9_codes = [b for b in by_page[9] if b.block_type == "code"]
            self.assertEqual(len(p9_codes), 1)
            self.assertIn("id: str", p9_codes[0].source_text)
            self.assertIn("return r.parsed", p9_codes[0].source_text)
            p10_codes = [b for b in by_page[10] if b.block_type == "code"]
            self.assertEqual(len(p10_codes), 1)
            self.assertIn("tasks = await plan(goal)", p10_codes[0].source_text)
            self.assertIn("results = await asyncio.gather(", p10_codes[0].source_text)
            self.assertIn("merged = await ask(", p10_codes[0].source_text)
            p11_codes = [b for b in by_page[11] if b.block_type == "code"]
            self.assertEqual(len(p11_codes), 1)
            self.assertIn("rounds=2", p11_codes[0].source_text)
            p12_codes = [b for b in by_page[12] if b.block_type == "code"]
            self.assertEqual(len(p12_codes), 1)
            self.assertIn("])", p12_codes[0].source_text)

            # 4b. Page 17 Launch checklist extracts as 12 separate ☐ list items (not collapsed paragraph)
            p17_cb = [
                b for b in by_page[17]
                if b.block_type == "list" and (b.source_text or "").startswith("☐ ")
            ]
            self.assertEqual(len(p17_cb), 12)

            # 5. Card grid, callout & coalesced ☐ checklist compile cleanly via Typst
            card_doc = _make_doc(
                doc_id="card_grid_compile_test",
                blocks=[
                    ContentBlock(block_id="h1", order_index=0, block_type="heading", chapter_id="ch_001", source_page=1, source_text="Overview", translated_text="ခြုံငုံသုံးသပ်ချက်", translation_status="translated", formatting={"heading_level": 1}),
                    ContentBlock(block_id="c1", order_index=1, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="1M\ntoken context", translated_text="1M\ntoken context ပြတင်းပေါက်", translation_status="translated", formatting={"is_card": True, "card_grid_cols": 2}),
                    ContentBlock(block_id="c2", order_index=2, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="4\nlevels", translated_text="4\nတွေးခေါ်မှုအဆင့်များ", translation_status="translated", formatting={"is_card": True, "card_grid_cols": 2}),
                    ContentBlock(block_id="co1", order_index=3, block_type="paragraph", chapter_id="ch_001", source_page=1, source_text="Important note.", translated_text="အရေးကြီးမှတ်ချက် ဖြစ်သည်။", translation_status="translated", formatting={"is_callout": True}),
                    ContentBlock(block_id="cb1", order_index=4, block_type="list", chapter_id="ch_001", source_page=1, source_text="☐ First item", translated_text="☐ ပထမအချက်", translation_status="translated"),
                    ContentBlock(block_id="cb2", order_index=5, block_type="list", chapter_id="ch_001", source_page=1, source_text="☐ Second item", translated_text="☐ ဒုတိယအချက်", translation_status="translated"),
                ],
            )
            out_card_pdf = Path(tmp) / "cards.pdf"
            res_cards = TypstPDFExporter().export_pdf(
                card_doc, out_card_pdf, Path(tmp) / "ws_cards", notes_mode="none", keep_typ=True
            )
            self.assertTrue(out_card_pdf.exists())
            self.assertGreater(res_cards.blocks_rendered, 0)
            ch_typ = (res_cards.typ_path.parent / "chapters" / "ch_001.typ").read_text(encoding="utf-8")
            self.assertIn("#list(marker: [☐]", ch_typ)
            self.assertIn("\u2060။", ch_typ)

    def test_myanmar_canonical_currency_exemption_pua_and_punct_binding(self) -> None:
        from exporters.pdf_exporter import _bind_myanmar_punctuation
        from parsers.pdf import _clean_joined_lines
        from qa.completeness import (
            check_completeness,
            detect_zawgyi,
            normalize_myanmar_unicode_canonical,
        )

        # 1. Canonical reordering fixes swapped vowels/medials/asat+dot (true NFC: U+1037 before U+103A) and ZWSP-split marks
        swapped = "\u1000\u102F\u102D \u1010\u103A\u1037 \u1001\u103E\u103D \u1000\u200B\u102D \u1000\u102D\u102D"
        fixed = normalize_myanmar_unicode_canonical(swapped)
        self.assertEqual(fixed, "\u1000\u102D\u102F \u1010\u1037\u103A \u1001\u103D\u103E \u1000\u102D \u1000\u102D")

        # 2. Protected tokens, backtick inline code, and code blocks stay verbatim
        with_tok = "[[IMATH_001]] \u1000\u102F\u102D [[CODE_002]] `\u1000\u102F\u102D`"
        self.assertEqual(
            normalize_myanmar_unicode_canonical(with_tok),
            "[[IMATH_001]] \u1000\u102D\u102F [[CODE_002]] `\u1000\u102F\u102D`",
        )
        self.assertEqual(normalize_myanmar_unicode_canonical(swapped, block_type="code"), swapped)

        # 2b. NFC contraction ဂရေဒီယန့် (\u1037\u103A) stays NFC after normalization
        nfc_grad = "ဂရေဒီယန့်"
        self.assertEqual(normalize_myanmar_unicode_canonical(nfc_grad), nfc_grad)

        # 3. Zawgyi sequences are NOT masked and canonical contraction ကျွန်ုပ် stays intact
        zawgyi_sample = "\u1031\u1007\u102C\u103A\u1002\u1039 \u1000\u1031\u103B\u102C\u1004\u103A\u1038 \u101B\u103A\u102D"
        norm_z = normalize_myanmar_unicode_canonical(zawgyi_sample)
        self.assertTrue(len(detect_zawgyi(norm_z)) > 0)
        contraction = "\u1000\u103B\u103D\u1014\u103A\u102F\u1015\u103A"
        self.assertEqual(normalize_myanmar_unicode_canonical(contraction), contraction)
        self.assertEqual(detect_zawgyi(contraction), [])
        yauk_kya = "ယောက်ျားဝတ် ဂျာကင်"
        self.assertEqual(normalize_myanmar_unicode_canonical(yauk_kya), yauk_kya)
        self.assertEqual(detect_zawgyi(yauk_kya), [])
        self.assertTrue(len(detect_zawgyi("\u1000\u103A\u103B")) > 0)
        self.assertTrue(len(detect_zawgyi("\u1000\u103A\u103C")) > 0)

        # 4. PUA icon ligatures scrubbed in prose clean joiner (not when preserve_newlines=True)
        self.assertEqual(_clean_joined_lines(["Check\ue001 item", "next\ue005"]), "Check item next")
        self.assertEqual(_clean_joined_lines(["a\ue001 = 1"], preserve_newlines=True), "a\ue001 = 1")

        # 5. Punctuation binding removes stray spaces and inserts WJ (U+2060) before ။ and ၊
        self.assertEqual(_bind_myanmar_punctuation("ပြီးပြီ ။ နောက်တစ်ခု ၊"), "ပြီးပြီ\u2060။ နောက်တစ်ခု\u2060၊")

        # 6. Currency pair exemption eliminates false numeric_math_mismatch warnings
        cur_doc = _make_doc(
            doc_id="currency_pair_qa_test",
            blocks=[
                ContentBlock(
                    block_id="b_cur1",
                    order_index=0,
                    block_type="paragraph",
                    chapter_id="ch_001",
                    source_page=6,
                    source_text="Cached input costs $0.15 per million instead of $3 (or $0.15 vs $3).",
                    translated_text="cache လုပ်ထားသော input သည် တစ်သန်းလျှင် $3 အစား $0.15 သာ ကျသင့်သည် ($0.15 နှင့် $3 ကွာခြားသည်)။",
                    translation_status="translated",
                ),
            ],
        )
        rep = check_completeness(cur_doc)
        self.assertEqual(rep.numeric_math_mismatches, [])
        self.assertEqual(rep.status, "passed")

    def test_epub_exporter_and_epub_qa_validation(self) -> None:
        import xml.etree.ElementTree as ET
        import zipfile
        from exporters.epub_exporter import EPUBExporter
        from qa.rendering import check_epub_rendering

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            assets_dir = ws / "temp" / "epub_test_doc" / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            cov_img = assets_dir / "cover.png"
            # Minimal valid 1x1 PNG bytes
            cov_img.write_bytes(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc``\xf8\xcf\xc0"
                b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
            )

            ch1 = ChapterInfo(chapter_id="ch_001", title="Cover", translated_title="မျက်နှာဖုံး", order_index=0, start_page=1, end_page=1)
            ch2 = ChapterInfo(chapter_id="ch_002", title="Chapter 1", translated_title="အခန်း ၁ — ဒီရေစီးကြောင်း", order_index=1, start_page=2, end_page=2)
            blocks = [
                ContentBlock(
                    block_id="b1",
                    order_index=0,
                    block_type="image",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="",
                    asset_path=str(cov_img),
                    translation_status="skipped",
                    formatting={"source_href": "xhtml/cover.xhtml", "alt_text": "Cover image"},
                ),
                ContentBlock(
                    block_id="b2",
                    order_index=1,
                    block_type="heading",
                    chapter_id="ch_002",
                    source_page=2,
                    source_text="Tidelines",
                    translated_text="ဒီရေစီးကြောင်းများ",
                    translation_status="translated",
                    formatting={"heading_level": 1},
                ),
                ContentBlock(
                    block_id="b3",
                    order_index=2,
                    block_type="paragraph",
                    chapter_id="ch_002",
                    source_page=2,
                    source_text="She walked by the water; see [archive](https://example.org).",
                    translated_text="သူမသည် ရေစပ်တစ်လျှောက် လမ်းလျှောက်သွားခဲ့သည်။ [မှတ်တမ်း](https://example.org) တွင် ကြည့်ပါ။",
                    translation_status="translated",
                ),
                ContentBlock(
                    block_id="b4",
                    order_index=3,
                    block_type="list",
                    chapter_id="ch_002",
                    source_page=2,
                    source_text="• Salt air\n• Grey pebbles",
                    translated_text="• ဆားငန်လေ\n• ကျောက်စရစ်ခဲများ",
                    translation_status="translated",
                ),
            ]
            doc = DocumentIR(
                doc_id="epub_test_doc",
                source_path=str(Path(tmp) / "src.epub"),
                source_sha256="c" * 64,
                source_format="epub",
                title="The End of Everything",
                translated_title="အရာရာ၏ အဆုံးသတ်",
                page_count=2,
                chapters=[ch1, ch2],
                blocks=blocks,
                metadata={"epub_metadata": {"author": "M. John Harrison", "publisher": "Profile Books", "identifier": "9781800812949"}},
            )
            notes = [
                {
                    "note_id": "n_ep_1",
                    "category": "terminology_ambiguity",
                    "severity": "info",
                    "needs_review": True,
                    "origin": "model_suspected",
                    "confirmed": False,
                    "status": "open",
                    "chapter_id": "ch_002",
                    "block_id": "b3",
                    "source_page": 2,
                    "source_excerpt": "water",
                    "literal_rendering": "",
                    "note_burmese": "စကားလုံးရွေးချယ်မှု မှတ်ချက် EPUB_NOTE_MARKER။",
                }
            ]

            exporter = EPUBExporter()
            # 1. notes_mode="none" keeps notes out of EPUB
            out_clean = Path(tmp) / "novel_mm.epub"
            res_clean = exporter.export_epub(doc, out_clean, ws, translation_notes=notes, notes_mode="none")
            self.assertTrue(out_clean.exists())
            self.assertEqual(res_clean.translation_notes_rendered, 0)
            self.assertEqual(res_clean.images_embedded, 1)

            with zipfile.ZipFile(out_clean, "r") as zf:
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "mimetype")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(zf.read("mimetype"), b"application/epub+zip")
                opf_txt = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn('properties="cover-image"', opf_txt)
                self.assertIn("<dc:language>my</dc:language>", opf_txt)
                ch2_txt = zf.read("OEBPS/xhtml/ch_002.xhtml").decode("utf-8")
                self.assertIn('xml:lang="my"', ch2_txt)
                self.assertIn('<a href="https://example.org">', ch2_txt)
                self.assertNotIn("EPUB_NOTE_MARKER", ch2_txt)
                self.assertNotIn("OEBPS/xhtml/appendix_notes.xhtml", zf.namelist())
                for xml_name in ("META-INF/container.xml", "OEBPS/content.opf", "OEBPS/nav.xhtml", "OEBPS/toc.ncx", "OEBPS/xhtml/ch_001.xhtml", "OEBPS/xhtml/ch_002.xhtml"):
                    ET.fromstring(zf.read(xml_name))

            qa_clean = check_epub_rendering(out_clean, doc)
            self.assertEqual(qa_clean["status"], "passed")
            self.assertEqual(qa_clean["errors"], [])

            # 2. notes_mode="appendix" emits appendix_notes.xhtml cleanly
            out_app = Path(tmp) / "novel_app.epub"
            res_app = exporter.export_epub(doc, out_app, ws, translation_notes=notes, notes_mode="appendix")
            self.assertEqual(res_app.translation_notes_rendered, 1)
            with zipfile.ZipFile(out_app, "r") as zf:
                self.assertIn("OEBPS/xhtml/appendix_notes.xhtml", zf.namelist())
                app_txt = zf.read("OEBPS/xhtml/appendix_notes.xhtml").decode("utf-8")
                self.assertIn("EPUB_NOTE_MARKER", app_txt)
                ET.fromstring(zf.read("OEBPS/xhtml/appendix_notes.xhtml"))

    def test_single_source_toc_and_outline_qa(self) -> None:
        from exporters.pdf_exporter import TypstPDFExporter, _drop_printed_toc_blocks
        from qa.structure import check_pdf_toc_and_outline
        import pymupdf as fitz

        ch1 = ChapterInfo(chapter_id="ch_001", title="Sec 1", translated_title="အပိုင်း ၁", order_index=0, start_page=1, end_page=2)
        blocks = [
            ContentBlock(
                block_id="blk_0010",
                order_index=0,
                block_type="heading",
                chapter_id="ch_001",
                source_page=1,
                source_text="Contents",
                translated_text="မာတိကာ",
                translation_status="translated",
                formatting={"heading_level": 1},
            ),
            ContentBlock(
                block_id="blk_0011",
                order_index=1,
                block_type="paragraph",
                chapter_id="ch_001",
                source_page=1,
                source_text="1 Introduction ........ 2",
                translated_text="၁ နိဒါန်း ........ ၂",
                translation_status="translated",
            ),
            ContentBlock(
                block_id="blk_0025",
                order_index=2,
                block_type="heading",
                chapter_id="ch_001",
                source_page=2,
                source_text="1 Introduction",
                translated_text="၁ နိဒါန်း",
                translation_status="translated",
                formatting={"heading_level": 1},
            ),
            ContentBlock(
                block_id="blk_0026",
                order_index=3,
                block_type="heading",
                chapter_id="ch_001",
                source_page=2,
                source_text="1.1 Background",
                translated_text="၁.၁ နောက်ခံအကြောင်း",
                translation_status="translated",
                formatting={"heading_level": 2},
            ),
            ContentBlock(
                block_id="blk_0027",
                order_index=4,
                block_type="paragraph",
                chapter_id="ch_001",
                source_page=2,
                source_text="Calculus basics.",
                translated_text="ကဲကုလပ် အခြေခံများ။",
                translation_status="translated",
            ),
        ]
        filtered = _drop_printed_toc_blocks(blocks)
        self.assertEqual([b.block_id for b in filtered], ["blk_0025", "blk_0026", "blk_0027"])

        doc = DocumentIR(
            doc_id="toc_test_doc",
            source_path="/tmp/toc_test.pdf",
            source_sha256="d" * 64,
            source_format="pdf",
            pdf_classification="digital",
            title="Test Book",
            translated_title="စမ်းသပ်စာအုပ်",
            page_count=2,
            chapters=[ch1],
            blocks=blocks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            out_pdf = Path(tmp) / "toc_out.pdf"
            exporter = TypstPDFExporter()
            exporter.export_pdf(doc, out_pdf, ws, notes_mode="none")
            res = check_pdf_toc_and_outline(out_pdf)
            self.assertEqual(res["status"], "passed", res)

            # Mutate PDF bookmarks to include "မာတိကာ" itself -> must fail
            bad_pdf = Path(tmp) / "toc_bad.pdf"
            with fitz.open(str(out_pdf)) as pd:
                pd.set_toc([[1, "မာတိကာ", 1], [1, "၁ နိဒါန်း", 2]])
                pd.save(str(bad_pdf))
            res_bad = check_pdf_toc_and_outline(bad_pdf)
            self.assertEqual(res_bad["status"], "failed")
            self.assertTrue(any(i["code"] == "outline_contains_toc_itself" for i in res_bad["issues"]))

    def test_matrix_calculus_borderless_tables_and_completeness_qa(self) -> None:
        from qa.completeness import check_completeness

        # Synthetic completeness failure checks: table_rows_missing + cropped_equation_image_on_digital_pdf
        bad_tbl_doc = DocumentIR(
            doc_id="comp_tbl_test",
            source_path="/tmp/comp.pdf",
            source_sha256="e" * 64,
            source_format="pdf",
            pdf_classification="digital",
            title="Doc",
            page_count=1,
            chapters=[ChapterInfo(chapter_id="ch_001", title="C1", order_index=0, start_page=1, end_page=1)],
            blocks=[
                ContentBlock(
                    block_id="t1",
                    order_index=0,
                    block_type="table",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="| Op | W | X |\n| --- | --- | --- |\n| + | I | I |\n| - | I | -I |",
                    translated_text="| Op | W | X |\n| --- | --- | --- |",
                    translation_status="translated",
                    formatting={"source_row_count": 3, "source_col_count": 3},
                ),
                ContentBlock(
                    block_id="eq1",
                    order_index=1,
                    block_type="equation",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="[[MATH_001]]",
                    translated_text="[[MATH_001]]",
                    translation_status="skipped",
                    asset_path="/tmp/missing_eq.png",
                    formatting={"math_mode": "image_fallback"},
                ),
            ],
        )
        comp = check_completeness(bad_tbl_doc)
        codes = {i["code"] for i in (comp.errors + comp.warnings)}
        self.assertIn("table_rows_missing", codes)
        self.assertIn("cropped_equation_image_on_digital_pdf", codes)

        pdf_src = Path("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf")
        if pdf_src.exists():
            from parsers.pdf import PDFParser
            with tempfile.TemporaryDirectory() as tmp:
                parsed = PDFParser().extract(str(pdf_src), Path(tmp))
                tables = [b for b in parsed.blocks if b.block_type == "table"]
                by_page = {}
                for tb in tables:
                    by_page.setdefault(tb.source_page, []).append(tb)
                self.assertNotIn(20, by_page)
                self.assertEqual(len(by_page.get(8, [])), 1)
                self.assertEqual((by_page[8][0].formatting or {}).get("source_row_count"), 3)
                self.assertEqual((by_page[8][0].formatting or {}).get("source_col_count"), 3)
                self.assertEqual(len(by_page.get(23, [])), 1)
                self.assertEqual((by_page[23][0].formatting or {}).get("source_row_count"), 4)
                self.assertEqual((by_page[23][0].formatting or {}).get("source_col_count"), 4)
                self.assertEqual((by_page[30][0].formatting or {}).get("source_row_count"), 5)
                self.assertEqual((by_page[30][0].formatting or {}).get("source_col_count"), 3)
                self.assertEqual(
                    sum(1 for b in parsed.blocks if b.block_type == "equation" and (b.formatting or {}).get("math_mode") == "image_fallback"),
                    0,
                )
                self.assertEqual(
                    sum(1 for b in parsed.blocks if any(im.get("use_image") for im in ((b.formatting or {}).get("inline_math") or []))),
                    0,
                )

    def test_native_typst_math_font_isolation_and_rendering_qa(self) -> None:
        from exporters.pdf_exporter import TypstPDFExporter
        from qa.rendering import check_rendering
        import pymupdf as fitz

        ch1 = ChapterInfo(chapter_id="ch_001", title="Matrix Calculus", translated_title="မက်ထရစ် (matrix) ကဲကုလပ်", order_index=0, start_page=1, end_page=1)
        blocks = [
            ContentBlock(
                block_id="h1",
                order_index=0,
                block_type="heading",
                chapter_id="ch_001",
                source_page=1,
                source_text="Matrix Calculus",
                translated_text="မက်ထရစ် (matrix) ကဲကုလပ်",
                translation_status="translated",
                formatting={"heading_level": 1},
            ),
            ContentBlock(
                block_id="p1",
                order_index=1,
                block_type="paragraph",
                chapter_id="ch_001",
                source_page=1,
                source_text="Scalar expansion uses [[IMATH_001]] and gradient.",
                translated_text="စကေလာ ချဲ့ထွင်ခြင်းသည် [[IMATH_001]] နှင့် ဂရေဒီယန့်ကို အသုံးပြုသည်။",
                translation_status="translated",
                formatting={
                    "inline_math": [
                        {"token": "[[IMATH_001]]", "typst": "partial(bold(w) times.o bold(x)) / partial bold(w) = sum_(i=1)^n x_i", "fallback_text": "∂(w⊗x)/∂w"}
                    ]
                },
            ),
            ContentBlock(
                block_id="t1",
                order_index=2,
                block_type="table",
                chapter_id="ch_001",
                source_page=1,
                source_text="| Op | Partial |\n| --- | --- |\n| ⊗ | ∂/∂w |",
                translated_text="| အော်ပရေတာ | တစ်စိတ်တစ်ပိုင်း |\n| --- | --- |\n| ⊗ | ∂/∂w |",
                translation_status="translated",
                formatting={
                    "source_row_count": 2,
                    "source_col_count": 2,
                    "math_cell_typst": {"1,1": {"typst": "frac(partial (bold(w) times.o bold(x)), partial bold(w))", "fallback_text": "∂(w⊗x)/∂w"}},
                },
            ),
            ContentBlock(
                block_id="eq1",
                order_index=3,
                block_type="equation",
                chapter_id="ch_001",
                source_page=1,
                source_text="[[MATH_001]]",
                translated_text="[[MATH_001]]",
                translation_status="skipped",
                formatting={
                    "math_mode": "typst",
                    "math_typst": 'nabla f(bold(x)) in RR^n arrow.r J_(bold(w)) quad ( "မှတ်ချက်" )',
                },
            ),
        ]
        doc = DocumentIR(
            doc_id="math_font_test",
            source_path="/tmp/math_font_test.pdf",
            source_sha256="f" * 64,
            source_format="pdf",
            pdf_classification="digital",
            title="Matrix Calculus",
            translated_title="မက်ထရစ် (matrix) ကဲကုလပ်",
            page_count=1,
            chapters=[ch1],
            blocks=blocks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            out_pdf = Path(tmp) / "math_font_test.pdf"
            TypstPDFExporter().export_pdf(doc, out_pdf, ws, notes_mode="none")
            rep = check_rendering(out_pdf, doc, qa_pages_dir=Path(tmp) / "qa_pages")
            self.assertEqual(rep.status, "passed", rep.errors)
            with fitz.open(str(out_pdf)) as pd:
                txt = "\n".join(p.get_text("text") or "" for p in pd)
                self.assertIn("ကဲကုလပ်", txt)
                self.assertIn("ချဲ့ထွင်ခြင်း", txt)
                self.assertNotIn("ကဲကဲ", txt)
                self.assertNotIn("ချဲ့ချဲ့", txt)
                self.assertTrue("∂" in txt or "𝜕" in txt)
                self.assertIn("∇", txt)
                self.assertNotIn("□", txt)

    def test_ocr_guardrail_and_terminology_repeated_syllable_qa(self) -> None:
        from processors.ocr import segment_and_ocr_page
        from processors.ocr_guardrail import page_ocr_signal
        from qa.terminology import check_terminology

        pdf_src = Path("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf")
        if pdf_src.exists():
            import pymupdf as fitz
            with fitz.open(str(pdf_src)) as pd:
                ocr_pages = [i + 1 for i in range(len(pd)) if page_ocr_signal(pd, i)["should_ocr"]]
                self.assertEqual(ocr_pages, [])
                with tempfile.TemporaryDirectory() as tmp:
                    res = segment_and_ocr_page(pd[0], 1, Path(tmp), force=False)
                    self.assertTrue(res.get("ocr_skipped_guardrail"))

        bad_doc = DocumentIR(
            doc_id="term_dup_test",
            source_path="/tmp/term.pdf",
            source_sha256="a" * 64,
            source_format="pdf",
            title="Matrix Calculus",
            translated_title="မက်ထရစ် ကဲကဲကုလပ်",
            page_count=1,
            chapters=[ChapterInfo(chapter_id="ch_001", title="Scalar Expansion", translated_title="စကေလာ ချဲ့ချဲ့ချဲ့ထွင်ခြင်း", order_index=0, start_page=1, end_page=1)],
            blocks=[
                ContentBlock(
                    block_id="h1",
                    order_index=0,
                    block_type="heading",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="Scalar Expansion",
                    translated_text="စကေလာ ချဲ့ချဲ့ချဲ့ထွင်ခြင်း",
                    translation_status="translated",
                    formatting={"heading_level": 1},
                ),
            ],
        )
        rep = check_terminology(bad_doc)
        self.assertEqual(rep["status"], "failed")
        rep_errs = [i for i in rep["issues"] if i["code"] == "repeated_syllable_in_heading"]
        self.assertGreaterEqual(len(rep_errs), 2)

        good_doc = DocumentIR(
            doc_id="term_clean_test",
            source_path="/tmp/term.pdf",
            source_sha256="b" * 64,
            source_format="pdf",
            title="Matrix Calculus",
            translated_title="မက်ထရစ် (matrix) ကဲကုလပ်",
            page_count=1,
            chapters=[ChapterInfo(chapter_id="ch_001", title="Scalar Expansion", translated_title="စကေလာ ချဲ့ထွင်ခြင်း", order_index=0, start_page=1, end_page=1)],
            blocks=[
                ContentBlock(
                    block_id="h1",
                    order_index=0,
                    block_type="heading",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="Scalar Expansion",
                    translated_text="စကေလာ ချဲ့ထွင်ခြင်း",
                    translation_status="translated",
                    formatting={"heading_level": 1},
                ),
            ],
        )
        rep_good = check_terminology(good_doc)
        self.assertEqual([i for i in rep_good["issues"] if i["code"] == "repeated_syllable_in_heading"], [])

    def test_table_alignment_cases_sum_and_prose_duplication_fixes(self) -> None:
        from exporters.pdf_exporter import TypstPDFExporter
        from processors.mathematics import reconstruct_region_to_typst_math, filter_fraction_bar_drawings
        from qa.terminology import check_terminology
        import pymupdf as fitz

        # 1. Verify Typst #table alignment, proportional weights, breakable: false, and display math cells
        ch1 = ChapterInfo(chapter_id="ch_001", title="8.5 Chain rules", translated_title="၈.၅ ကွင်းဆက်စည်းမျဉ်းများ (Chain rules)", order_index=0, start_page=1, end_page=1)
        tbl_blk = ContentBlock(
            block_id="t_align",
            order_index=0,
            block_type="table",
            chapter_id="ch_001",
            source_page=1,
            source_text="| Op | Partial |\n| --- | --- |\n| + | I |",
            translated_text="| အော်ပရေတာ (Op) | w အပေါ် တစ်စိတ်တစ်ပိုင်း ဒယ်ရီဗေးတစ် |\n| --- | --- |\n| + | I |",
            translation_status="translated",
            formatting={
                "source_row_count": 2,
                "source_col_count": 2,
                "math_cell_typst": {"1,1": {"typst": "frac(partial (bold(w) + bold(x)), partial bold(w)) = I", "fallback_text": "∂(w+x)/∂w = I"}},
            },
        )
        doc = DocumentIR(
            doc_id="tbl_align_test",
            source_path="/tmp/tbl_align.pdf",
            source_sha256="1" * 64,
            source_format="pdf",
            pdf_classification="digital",
            title="Test",
            translated_title="စမ်းသပ်ချက်",
            page_count=1,
            chapters=[ch1],
            blocks=[tbl_blk],
        )
        with tempfile.TemporaryDirectory() as tmp:
            typ_src, _ = TypstPDFExporter().render_typst_source(doc, Path(tmp))
            self.assertIn("breakable: false", typ_src)
            self.assertIn("align: left + horizon", typ_src)
            self.assertIn("#show math.equation.where(block: true): set align(left)", typ_src)
            self.assertIn("[#box($ ", typ_src)
            self.assertIn("table.cell(align: left + horizon)", typ_src)
            out_pdf = Path(tmp) / "tbl_align.pdf"
            TypstPDFExporter().export_pdf(doc, out_pdf, Path(tmp), notes_mode="none")
            with fitz.open(str(out_pdf)) as pd:
                spans_col1 = [
                    sp
                    for b in pd[0].get_text("dict")["blocks"]
                    if b.get("type") == 0
                    for ln in b["lines"]
                    for sp in ln["spans"]
                    if sp["text"].strip()
                ]
                hdr_x0 = next(sp["bbox"][0] for sp in spans_col1 if "w အပေါ်" in sp["text"] or "w" == sp["text"].strip())
                math_x0 = next(sp["bbox"][0] for sp in spans_col1 if "\U0001d498" in sp["text"] or "\U0001d464" in sp["text"] or "𝜕" in sp["text"])
                self.assertLessEqual(abs(math_x0 - hdr_x0), 4.0)

        # 2. Verify prose duplication detector
        dup_doc = DocumentIR(
            doc_id="prose_dup_test",
            source_path="/tmp/dup.pdf",
            source_sha256="2" * 64,
            source_format="pdf",
            title="Test",
            page_count=1,
            chapters=[ch1],
            blocks=[
                ContentBlock(
                    block_id="p_dup_1",
                    order_index=0,
                    block_type="paragraph",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="If you really want to understand.",
                    translated_text="သင် အမှန်တကယ်ပင် အမှန်တကယ် နားလည်လိုပါက။",
                    translation_status="translated",
                ),
                ContentBlock(
                    block_id="p_dup_2",
                    order_index=1,
                    block_type="paragraph",
                    chapter_id="ch_001",
                    source_page=1,
                    source_text="Divide and conquer strategy.",
                    translated_text="ခွဲခြင် ခွဲခြမ်းပေးသော နည်းဗျူဟာဖြစ်သည်။",
                    translation_status="translated",
                ),
            ],
        )
        t_rep = check_terminology(dup_doc)
        dup_issues = [i for i in t_rep["issues"] if i["code"] == "prose_word_duplication"]
        self.assertEqual(len(dup_issues), 2)

        # 3. Verify source PDF real equations on p5 (2/x), p26 (arrow), and p32 (cases spacing)
        pdf_src = Path("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf")
        if pdf_src.exists():
            with fitz.open(str(pdf_src)) as pd:
                p5 = pd[4]
                h5 = filter_fraction_bar_drawings(p5.get_drawings())
                t5, _ = reconstruct_region_to_typst_math(p5, [438.0, 198.0, 485.0, 218.0], prefiltered_hbars=h5, body_font_size=10.95)
                self.assertIn("frac(2, x)", t5)

                p32 = pd[31]
                h32 = filter_fraction_bar_drawings(p32.get_drawings())
                t32, _ = reconstruct_region_to_typst_math(p32, [97.0, 427.0, 197.0, 463.0], prefiltered_hbars=h32, body_font_size=10.95)
                self.assertIn("& quad", t32)


if __name__ == "__main__":
    unittest.main()

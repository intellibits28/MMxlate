"""Regression tests for Core 4 Sagar-adapted Burmese style profiles (OD-S1..OD-S4)."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from engine.context_manager import ContextManager, DEFAULT_STYLE_PATH, restore_spans
from engine.glossary import GlossaryManager
from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from engine.style_profiles import (
    CORE_MAX_TOKENS,
    DEFAULT_STYLE_PROFILES_DIR,
    TONE_MAX_TOKENS,
    estimate_tokens,
    has_attribution_header,
    load_style_profiles,
)
from engine.tone import TONE_PRESETS, resolve_tone_profile
from processors.chunking import TranslationChunk
from qa.terminology import check_terminology

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestStyleProfilesBudgetsAndMapping(unittest.TestCase):
    def test_core4_profiles_exist_and_stay_within_token_budgets(self) -> None:
        manifest_path = DEFAULT_STYLE_PROFILES_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        core_file = DEFAULT_STYLE_PROFILES_DIR / manifest["core_profile"]["file"]
        core_raw = core_file.read_text(encoding="utf-8")
        self.assertTrue(has_attribution_header(core_raw))
        self.assertLessEqual(estimate_tokens(core_raw), CORE_MAX_TOKENS)

        for tid, cfg in manifest["tone_profiles"].items():
            tf = DEFAULT_STYLE_PROFILES_DIR / cfg["file"]
            raw = tf.read_text(encoding="utf-8")
            self.assertTrue(has_attribution_header(raw), f"Missing attribution header in {tid}")
            self.assertLessEqual(
                estimate_tokens(raw),
                TONE_MAX_TOKENS,
                f"Tone overlay {tid} exceeded {TONE_MAX_TOKENS} tokens",
            )

        attrib = (DEFAULT_STYLE_PROFILES_DIR / "ATTRIBUTION.md").read_text(encoding="utf-8")
        self.assertIn("Saturngod", attrib)
        self.assertIn("Zero", attrib)
        self.assertIn("sagar.myanmars.app/skills", attrib)

    def test_all_tone_presets_map_cleanly_and_skip_skills_absent_from_repo(self) -> None:
        expected_overlays = {
            "default": "nonfiction",
            "academic_paper": "academic_paper",
            "general_article": "nonfiction",
            "business_report": "nonfiction",
            "technical_manual": "craft_career",
            "textbook_tutorial": "craft_career",
            "legal_document": None,
            "fiction_narrative": None,
        }
        self.assertEqual(set(expected_overlays.keys()), set(TONE_PRESETS.keys()))

        for preset_id, expected_overlay in expected_overlays.items():
            bundle = load_style_profiles(preset_id)
            self.assertIsNotNone(bundle)
            assert bundle is not None
            self.assertEqual(bundle.tone_overlay_id, expected_overlay)
            self.assertLessEqual(bundle.core.estimated_tokens, CORE_MAX_TOKENS)
            if bundle.tone_overlay is not None:
                self.assertLessEqual(bundle.tone_overlay.estimated_tokens, TONE_MAX_TOKENS)

        skipped_names = [
            "sagar-translated-lit",
            "sagar-children-ya",
            "sagar-style-mya-than-tint",
            "sagar-wuxia",
            "sagar-xianxia",
            "sagar-xuanhuan",
            "sagar-danmei",
        ]
        for sk in skipped_names:
            self.assertFalse((DEFAULT_STYLE_PROFILES_DIR / f"{sk}.md").exists())
            self.assertFalse((REPO_ROOT / ".agents" / "skills" / sk).exists())

    def test_fail_closed_budget_overflow_and_missing_attribution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "style_profiles"
            shutil.copytree(DEFAULT_STYLE_PROFILES_DIR, tmp)

            # 1. Missing attribution fails closed
            core_path = tmp / "burmese_craft_core.md"
            core_path.write_text("# Unattributed Profile\n- Test rule.\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_style_profiles("default", profiles_dir=tmp)

            # 2. Core > 400 tokens fails closed
            shutil.copy2(DEFAULT_STYLE_PROFILES_DIR / "burmese_craft_core.md", core_path)
            big_words = " ".join(["word"] * 450)
            core_path.write_text(core_path.read_text(encoding="utf-8") + f"\n{big_words}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_style_profiles("default", profiles_dir=tmp)

            # 3. Tone overlay > 200 tokens fails closed
            shutil.copy2(DEFAULT_STYLE_PROFILES_DIR / "burmese_craft_core.md", core_path)
            acad_path = tmp / "academic_paper.md"
            acad_path.write_text(acad_path.read_text(encoding="utf-8") + f"\n{'term ' * 210}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_style_profiles("academic_paper", profiles_dir=tmp)


class TestContextManagerStyleProfilesInvariants(unittest.TestCase):
    def test_context_manager_injects_profiles_without_breaking_compact_ratio(self) -> None:
        gm = GlossaryManager.load(REPO_ROOT / "config" / "glossary.json")
        blk = ContentBlock(
            block_id="b1",
            order_index=0,
            block_type="paragraph",
            chapter_id="c1",
            source_text="The Jacobian matrix $J$ and gradient $\\nabla f$ are computed with `step = 0.01`.",
        )
        ch = TranslationChunk(
            chunk_id="chunk_0001",
            chapter_id="c1",
            section_id="s1",
            section_heading="1.1 Introduction",
            blocks=[blk],
        )
        matched = gm.match_blocks(ch.blocks)

        for tone_id in ("default", "academic_paper", "technical_manual", "textbook_tutorial", "legal_document"):
            tp = resolve_tone_profile(explicit_tone=tone_id)
            cm_full = ContextManager(DEFAULT_STYLE_PATH, document_title="Test", tone_profile=tp, compact_prompt=False)
            cm_compact = ContextManager(DEFAULT_STYLE_PATH, document_title="Test", tone_profile=tp, compact_prompt=True)

            pb_full = cm_full.protect_chunk(ch)
            pb_compact = cm_compact.protect_chunk(ch)
            p_full = cm_full.build_chunk_prompt(ch, pb_full, matched)
            p_compact = cm_compact.build_chunk_prompt(ch, pb_compact, matched)

            self.assertIn("BURMESE CRAFT & TONE PROFILE", p_full)
            self.assertIn("BURMESE CRAFT & TONE PROFILE", p_compact)
            self.assertNotIn("Adapted from Saturngod", p_compact)
            self.assertLess(
                len(p_compact),
                len(p_full) * 0.55,
                f"Compact ratio failed for tone={tone_id}: {len(p_compact)}/{len(p_full)}",
            )

    def test_placeholder_glossary_post_qa_western_digits_and_immutability(self) -> None:
        style_before = _sha256(DEFAULT_STYLE_PATH)
        glossary_path = REPO_ROOT / "config" / "glossary.json"
        glossary_before = _sha256(glossary_path)

        gm = GlossaryManager.load(glossary_path)
        src_text = (
            "Compute the derivative [[IMATH_001]] of Jacobian $J$ using `norm()` with loss 0.0295 in 2026."
        )
        blk = ContentBlock(
            block_id="b_math",
            order_index=0,
            block_type="paragraph",
            chapter_id="c1",
            source_text=src_text,
        )
        ch = TranslationChunk(
            chunk_id="chunk_0001",
            chapter_id="c1",
            section_id="s1",
            section_heading="1.1 Derivatives",
            blocks=[blk],
        )
        tp = resolve_tone_profile(explicit_tone="academic_paper")
        cm = ContextManager(DEFAULT_STYLE_PATH, document_title="Math Test", tone_profile=tp, compact_prompt=True)
        protected = cm.protect_chunk(ch)

        # Glossary post-replacement only: source text is NEVER pre-replaced before LLM translation
        self.assertIn("derivative", protected[0].protected_text)
        self.assertIn("Jacobian", protected[0].protected_text)
        self.assertIn("[[IMATH_001]]", protected[0].protected_text)
        self.assertTrue(any(s.placeholder.startswith("[[MATH_") for s in protected[0].spans))
        self.assertTrue(any(s.placeholder.startswith("[[CODE_") for s in protected[0].spans))

        prompt = cm.build_chunk_prompt(ch, protected, gm.match_blocks(ch.blocks))
        self.assertIn("[[IMATH_NNN]]", prompt)
        self.assertIn("Western digits", prompt)
        self.assertIn("post-QA only", prompt)
        self.assertIn("translation_notes", prompt)

        # Simulate translated response preserving placeholders & Western digits, then restore + QA post-check
        by_orig = {s.original: s.placeholder for s in protected[0].spans}
        fake_translated = (
            f"2026 တွင် loss 0.0295 ဖြင့် {by_orig['`norm()`']} ကို သုံး၍ "
            f"Jacobian {by_orig['$J$']} ၏ derivative {by_orig['[[IMATH_001]]']} ကို တွက်ချက်ပါ။"
        )
        restored, errs = restore_spans(fake_translated, protected[0].spans)
        self.assertEqual(errs, [])
        self.assertIn("`norm()`", restored)
        self.assertIn("$J$", restored)
        self.assertIn("[[IMATH_001]]", restored)
        self.assertIn("0.0295", restored)

        blk.translated_text = restored
        ir = DocumentIR(
            doc_id="test_doc",
            title="Math Test",
            source_path="/tmp/test.pdf",
            source_format="pdf",
            source_sha256="0" * 64,
            chapters=[ChapterInfo(chapter_id="c1", title="Ch 1", order_index=0)],
            blocks=[blk],
        )
        term_qa = check_terminology(ir, glossary_path=glossary_path)
        self.assertEqual(term_qa["glossary_violations"], [])

        # STYLE.md and config/glossary.json remain byte-identical
        self.assertEqual(_sha256(DEFAULT_STYLE_PATH), style_before)
        self.assertEqual(_sha256(glossary_path), glossary_before)


if __name__ == "__main__":
    unittest.main()

"""Tests for Phase 1-3 Intent & 6-Slot Check + HITL Dry-Run Gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.glossary import GlossaryManager
from engine.intake import (
    EXIT_AWAITING_CONFIRMATION,
    EXIT_PLAN_HASH_MISMATCH,
    EXIT_SLOTS_INCOMPLETE,
    build_intake_plan,
    format_intake_prompt,
    get_default_output_dir,
    load_manifest,
    save_manifest_run,
)
from exporters.epub_exporter import deliver_epub_atomically
from exporters.pdf_exporter import deliver_pdf_atomically, deliver_typst_atomically


def _make_pdf(path: Path, pages: list[str], toc: list[list] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages:
        pg = doc.new_page()
        pg.insert_text((72, 72), text)
    if toc:
        doc.set_toc(toc)
    doc.save(str(path))
    doc.close()
    return path


def _norm_path(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _run_cli(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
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
        {"block_id": bid, "translated_text": f"မြန်မာဘာသာပြန် စာပိုဒ် ({bid}) ဖြစ်ပါသည်။"}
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


class TestGlossaryMissingAndFictionWarning(unittest.TestCase):
    def test_missing_glossary_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_base = Path(tmp) / "does_not_exist.json"
            with self.assertRaises(FileNotFoundError):
                GlossaryManager.load(base_path=missing_base)

            missing_override = Path(tmp) / "missing_override.json"
            with self.assertRaises(FileNotFoundError):
                GlossaryManager.load(
                    base_path=REPO_ROOT / "config" / "glossary.json",
                    override_path=missing_override,
                )

    def test_fiction_narrative_warning_and_resolution(self) -> None:
        gm_warn = GlossaryManager.load(
            base_path=REPO_ROOT / "config" / "glossary.json",
            doc_type="fiction_narrative",
        )
        self.assertTrue(
            any(w.get("code") == "fiction_glossary_recommended" for w in gm_warn.warnings)
        )

        gm_ok = GlossaryManager.load(
            base_path=REPO_ROOT / "config" / "glossary_fiction.json",
            doc_type="fiction_narrative",
        )
        self.assertEqual(gm_ok.warnings, [])


class TestSixSlotIntakeValidation(unittest.TestCase):
    def test_source_slot_missing_dir_unsupported_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            candidate_pdf = _make_pdf(tmp_p / "candidate_book.pdf", ["Chapter 1\nHello world."])

            # Missing source triggers discover_documents() disambiguation
            plan_missing = build_intake_plan(
                source_path=None,
                output_path=str(tmp_p / "out.pdf"),
                search_dirs=[tmp_p],
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_missing["slots_ready"])
            self.assertEqual(plan_missing["exit_code"], EXIT_SLOTS_INCOMPLETE)
            src_slot = plan_missing["slots"]["source_path"]
            self.assertEqual(src_slot["status"], "missing")
            self.assertTrue(
                any(_norm_path(c["path"]) == _norm_path(candidate_pdf) for c in src_slot["candidates"])
            )

            # Directory passed as --input -> ambiguous with candidate list
            plan_dir = build_intake_plan(
                source_path=str(tmp_p),
                output_path=str(tmp_p / "out.pdf"),
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertEqual(plan_dir["slots"]["source_path"]["status"], "ambiguous")
            self.assertEqual(plan_dir["exit_code"], EXIT_SLOTS_INCOMPLETE)

            # Unsupported extension
            bad_ext = tmp_p / "notes.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            plan_ext = build_intake_plan(
                source_path=str(bad_ext),
                output_path=str(tmp_p / "out.pdf"),
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertEqual(plan_ext["slots"]["source_path"]["error"], "unsupported_source_format")
            self.assertEqual(plan_ext["exit_code"], EXIT_SLOTS_INCOMPLETE)

            # Unreadable source (mock os.access=False for deterministic cross-UID check)
            with mock.patch("engine.intake.os.access", return_value=False):
                plan_unread = build_intake_plan(
                    source_path=str(candidate_pdf),
                    output_path=str(tmp_p / "out.pdf"),
                    glossary_path=REPO_ROOT / "config" / "glossary.json",
                )
            self.assertEqual(plan_unread["slots"]["source_path"]["error"], "source_unreadable")
            self.assertEqual(plan_unread["exit_code"], EXIT_SLOTS_INCOMPLETE)

    def test_output_format_inference_typ_mismatch_and_source_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = _make_pdf(tmp_p / "paper.pdf", ["Introduction\nBody prose."])

            # .typ + --output-format pdf MUST be rejected (no silent binary write to .typ)
            plan_typ_mismatch = build_intake_plan(
                source_path=str(src),
                output_path=str(tmp_p / "out.typ"),
                output_format="pdf",
                mode="full-book",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_typ_mismatch["slots_ready"])
            self.assertEqual(plan_typ_mismatch["exit_code"], EXIT_SLOTS_INCOMPLETE)
            self.assertEqual(
                plan_typ_mismatch["slots"]["output_path"]["error"],
                "output_format_mismatch",
            )

            # Valid .typ with inferred typst format
            plan_typ_ok = build_intake_plan(
                source_path=str(src),
                output_path=str(tmp_p / "out.typ"),
                mode="full-book",
                explicit_tone="default",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan_typ_ok["slots_ready"])
            self.assertEqual(plan_typ_ok["slots"]["output_path"]["output_format"], "typst")

            # Valid .epub with inferred epub format
            plan_epub_ok = build_intake_plan(
                source_path=str(src),
                output_path=str(tmp_p / "out.epub"),
                mode="full-book",
                explicit_tone="default",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan_epub_ok["slots_ready"])
            self.assertEqual(plan_epub_ok["slots"]["output_path"]["output_format"], "epub")

            # Output matches source -> rejected
            plan_same = build_intake_plan(
                source_path=str(src),
                output_path=str(src),
                mode="full-book",
                collision="overwrite",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_same["slots_ready"])
            self.assertEqual(plan_same["slots"]["output_path"]["error"], "output_matches_source")

    def test_pdf_mode_mapping_and_ocr_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = _make_pdf(tmp_p / "mixed.pdf", ["Page 1 text", ""])
            report = {
                "source_path": str(src),
                "source_format": "pdf",
                "page_count": 2,
                "ocr_dependent_pages": [2],
                "chapters": [{"chapter_id": "ch_001", "title": "Ch 1", "start_page": 1, "end_page": 2}],
            }

            plan_text = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                pdf_mode="text",
                mode="full-book",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertEqual(plan_text["slots"]["pdf_mode"]["parser_ocr_mode"], "off")
            self.assertTrue(plan_text["slots"]["pdf_mode"]["warnings"])

            plan_ocr = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                pdf_mode="ocr",
                mode="full-book",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertEqual(plan_ocr["slots"]["pdf_mode"]["parser_ocr_mode"], "force")

            plan_conflict = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                pdf_mode="text",
                ocr_mode="force",
                mode="full-book",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_conflict["slots_ready"])
            self.assertEqual(plan_conflict["slots"]["pdf_mode"]["error"], "pdf_mode_ocr_conflict")

    def test_scope_conflicts_range_and_no_silent_fullbook_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = _make_pdf(
                tmp_p / "multi.pdf",
                ["Ch 1: Intro", "Ch 2: Methods Alpha", "Ch 3: Methods Beta"],
                toc=[[1, "Chapter 1: Intro", 1], [1, "Chapter 2: Methods Alpha", 2], [1, "Chapter 3: Methods Beta", 3]],
            )
            chapters = [
                {"chapter_id": "ch_001", "title": "Chapter 1: Intro", "start_page": 1, "end_page": 1},
                {"chapter_id": "ch_002", "title": "Chapter 2: Methods Alpha", "start_page": 2, "end_page": 2},
                {"chapter_id": "ch_003", "title": "Chapter 3: Methods Beta", "start_page": 3, "end_page": 3},
            ]
            report = {"source_path": str(src), "source_format": "pdf", "page_count": 3, "chapters": chapters}

            # Multi-chapter doc without scope/mode must NOT fall back to full-book
            plan_unspec = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_unspec["slots_ready"])
            self.assertEqual(plan_unspec["slots"]["scope"]["status"], "ambiguous")
            self.assertEqual(plan_unspec["slots"]["scope"]["error"], "multi_chapter_scope_unspecified")

            # --pages vs --chapter conflict
            plan_pg_ch = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                chapter="1",
                pages="1-2",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_pg_ch["slots_ready"])
            self.assertEqual(plan_pg_ch["slots"]["scope"]["error"], "pages_chapter_conflict")

            # Pre-extraction ambiguous chapter selector ("Methods" matches ch_002 & ch_003)
            plan_ambig = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                mode="chapter",
                chapter="Methods",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_ambig["slots_ready"])
            self.assertEqual(plan_ambig["slots"]["scope"]["status"], "ambiguous")
            self.assertEqual(len(plan_ambig["slots"]["scope"]["candidates"]), 2)

            # Chapter range ("1-2") resolves cleanly
            plan_range = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "out.pdf"),
                scope="1-2",
                explicit_tone="default",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan_range["slots_ready"])
            self.assertEqual(plan_range["slots"]["scope"]["chapter_ids"], ["ch_001", "ch_002"])

    def test_collision_slot_checks_both_output_and_progress_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "ws"
            (ws / "progress").mkdir(parents=True)
            src = _make_pdf(tmp_p / "book.pdf", ["Chapter 1\nContent."])
            out_file = tmp_p / "out.pdf"
            out_file.write_bytes(b"%PDF-1.4\n")
            db_file = ws / "progress" / "doc_abc.db"
            db_file.write_bytes(b"sqlite")

            plan_col = build_intake_plan(
                source_path=str(src),
                output_path=str(out_file),
                mode="full-book",
                workspace_dir=ws,
                doc_id="doc_abc",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertFalse(plan_col["slots_ready"])
            self.assertEqual(plan_col["slots"]["collision"]["error"], "collision_policy_required")
            self.assertEqual(
                set(plan_col["slots"]["collision"]["collision_targets"]),
                {"output", "progress_db"},
            )

            plan_res = build_intake_plan(
                source_path=str(src),
                output_path=str(out_file),
                mode="full-book",
                workspace_dir=ws,
                doc_id="doc_abc",
                collision="resume",
                explicit_tone="default",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan_res["slots_ready"])
            self.assertEqual(plan_res["slots"]["collision"]["value"], "resume")

    def test_fiction_suggestion_in_intake_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = _make_pdf(
                tmp_p / "novel.pdf",
                ["Chapter One\n“Come with me,” she whispered softly into the night. He smiled and nodded."],
            )
            report = {
                "source_path": str(src),
                "source_format": "pdf",
                "title": "A Quiet Novel",
                "page_count": 1,
                "chapters": [{"chapter_id": "ch_001", "title": "Chapter One", "start_page": 1, "end_page": 1}],
                "metadata": {"sample_text": "“Come with me,” she whispered. He smiled as the protagonist walked away."},
            }
            plan = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(tmp_p / "novel_mm.pdf"),
                mode="full-book",
                explicit_doc_type="fiction_narrative",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan["slots_ready"])
            self.assertTrue(any("glossary_fiction.json" in w for w in plan["warnings"]))

    def test_tone_confirmation_gate_never_locks_academic_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "workspace"
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            src = _make_pdf(
                tmp_p / "matrix_calculus_paper.pdf",
                [
                    "The Matrix Calculus You Need For Deep Learning\n"
                    "Abstract: We derive gradients using Theorem 1, Proof, Corollary, and arXiv References."
                ],
            )
            out_typ = tmp_p / "matrix_mm.typ"
            report = {
                "source_path": str(src),
                "source_format": "pdf",
                "title": "The Matrix Calculus You Need For Deep Learning",
                "page_count": 5,
                "equation_count": 10,
                "chapters": [
                    {"chapter_id": "ch_001", "title": "Abstract", "start_page": 1, "end_page": 1},
                    {"chapter_id": "ch_002", "title": "Introduction", "start_page": 2, "end_page": 3},
                    {"chapter_id": "ch_003", "title": "References", "start_page": 4, "end_page": 5},
                ],
                "metadata": {
                    "sample_text": "Abstract Theorem Proof Corollary Lemma arXiv References doi:10.1000/test"
                },
            }

            # 1. Without explicit --tone, academic_paper is ONLY a suggestion -> slots_ready=False, exit 2
            plan_unconfirmed = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(out_typ),
                mode="full-book",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertEqual(plan_unconfirmed["detected_document_type"]["doc_type"], "academic_paper")
            self.assertEqual(plan_unconfirmed["resolved_tone"]["preset_id"], "academic_paper")
            self.assertEqual(plan_unconfirmed["resolved_tone"]["source"], "auto_detected")
            self.assertFalse(plan_unconfirmed["slots_ready"])
            self.assertEqual(plan_unconfirmed["exit_code"], EXIT_SLOTS_INCOMPLETE)
            tone_slot = plan_unconfirmed["slots"]["tone"]
            self.assertEqual(tone_slot["status"], "ambiguous")
            self.assertEqual(tone_slot["error"], "tone_confirmation_required")
            self.assertEqual(tone_slot["suggested_tone"], "academic_paper")
            self.assertFalse(tone_slot["locked"])
            self.assertTrue(tone_slot["suggested_only"])
            self.assertTrue(any(c["id"] == "tone_confirmation" for c in plan_unconfirmed["clarifications"]))

            # 2. Custom tone always wins (e.g., light self-study Burmese for Matrix Calculus)
            plan_custom = build_intake_plan(
                source_path=str(src),
                inspection_report=report,
                output_path=str(out_typ),
                mode="full-book",
                explicit_tone="light self-study Burmese",
                glossary_path=REPO_ROOT / "config" / "glossary.json",
            )
            self.assertTrue(plan_custom["slots_ready"])
            self.assertEqual(plan_custom["exit_code"], EXIT_AWAITING_CONFIRMATION)
            self.assertEqual(plan_custom["resolved_tone"]["source"], "explicit_custom")
            self.assertIn("light self-study Burmese", plan_custom["resolved_tone"]["register"])
            self.assertEqual(plan_custom["slots"]["tone"]["status"], "resolved")

            # 3. CLI `--yes` without `--tone` MUST STILL stop with exit 2 (`tone_confirmation_required`)
            p_yes_no_tone = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ]
            )
            self.assertEqual(p_yes_no_tone.returncode, EXIT_SLOTS_INCOMPLETE, p_yes_no_tone.stderr)
            self.assertEqual(
                json.loads(p_yes_no_tone.stdout)["slots"]["tone"]["error"],
                "tone_confirmation_required",
            )

    def test_pure_intake_is_strictly_readonly_while_dry_run_intake_persists_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "workspace"
            ws.mkdir(parents=True)
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            src = _make_pdf(tmp_p / "sample_ro.pdf", ["Chapter 1\nSimple paragraph for read-only check."])
            out_typ = tmp_p / "sample_ro_mm.typ"
            cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")

            # 1. Pure `--intake` (without `--dry-run`) on inspect_document.py & translate_book.py writes NO manifest
            p_insp_ro = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_document.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--tone", "default",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_insp_ro.returncode, EXIT_AWAITING_CONFIRMATION, p_insp_ro.stderr)
            self.assertFalse(json.loads(p_insp_ro.stdout)["intake_plan"]["manifest_written"])
            self.assertFalse(manifest_path.exists())

            p_tb_ro = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--tone", "default",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_tb_ro.returncode, EXIT_AWAITING_CONFIRMATION, p_tb_ro.stderr)
            self.assertFalse(json.loads(p_tb_ro.stdout)["manifest_written"])
            self.assertFalse(manifest_path.exists())
            self.assertFalse(list((ws / "progress").glob("*.db")) if (ws / "progress").exists() else False)

            # 2. `--dry-run --intake` DOES persist `.mmxlate/manifest.json` (schema_version 1.0)
            p_tb_dry_intake = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--tone", "default",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_tb_dry_intake.returncode, EXIT_AWAITING_CONFIRMATION, p_tb_dry_intake.stderr)
            self.assertTrue(manifest_path.exists())
            m_data = load_manifest(manifest_path)
            self.assertEqual(m_data["schema_version"], "1.0")
            plan_hash = json.loads(p_tb_dry_intake.stdout)["plan_hash"]

            # 3. Execute to create DB, then verify translate_document.py --intake is also read-only
            p_exec = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--tone", "default",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", plan_hash,
                    "--json",
                ]
            )
            self.assertEqual(p_exec.returncode, 0, p_exec.stderr)
            db_path = json.loads(p_exec.stdout)["db_path"]

            ro_manifest = tmp_p / ".mmxlate" / "td_ro_manifest.json"
            p_td_ro = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_document.py"),
                    "--db", db_path,
                    "--mode", "full-book",
                    "--collision", "resume",
                    "--tone", "default",
                    "--manifest", str(ro_manifest),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_td_ro.returncode, EXIT_AWAITING_CONFIRMATION, p_td_ro.stderr)
            self.assertFalse(json.loads(p_td_ro.stdout)["manifest_written"])
            self.assertFalse(ro_manifest.exists())


class TestExporterAtomicCollisionGuards(unittest.TestCase):
    def test_pdf_epub_typst_collision_skip_overwrite_and_source_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            temp_pdf = tmp_p / "build.pdf"
            temp_pdf.write_bytes(b"%PDF-1.4\nNEW_PDF_CONTENT\n")
            dest_pdf = tmp_p / "dest.pdf"
            dest_pdf.write_bytes(b"%PDF-1.4\nORIGINAL_PDF\n")

            # Source-overwrite is NEVER allowed even under collision="overwrite"
            with self.assertRaises(ValueError):
                deliver_pdf_atomically(temp_pdf, dest_pdf, source_path=dest_pdf, collision="overwrite")

            # .typ destination rejected by deliver_pdf_atomically
            with self.assertRaises(ValueError):
                deliver_pdf_atomically(temp_pdf, tmp_p / "bad.typ", collision="overwrite")

            # `skip` must not touch existing file and must NOT call os.replace
            with mock.patch("exporters.pdf_exporter.os.replace") as mock_rep:
                path_out, _ = deliver_pdf_atomically(temp_pdf, dest_pdf, collision="skip")
                self.assertEqual(path_out, dest_pdf.resolve())
                mock_rep.assert_not_called()
            self.assertEqual(dest_pdf.read_bytes(), b"%PDF-1.4\nORIGINAL_PDF\n")

            # `overwrite` replaces atomically
            deliver_pdf_atomically(temp_pdf, dest_pdf, collision="overwrite")
            self.assertEqual(dest_pdf.read_bytes(), b"%PDF-1.4\nNEW_PDF_CONTENT\n")

            # EPUB `skip` vs `overwrite` + source-overwrite protection
            temp_epub = tmp_p / "build.epub"
            temp_epub.write_bytes(b"PK_NEW_EPUB")
            dest_epub = tmp_p / "dest.epub"
            dest_epub.write_bytes(b"PK_OLD_EPUB")
            with self.assertRaises(ValueError):
                deliver_epub_atomically(temp_epub, dest_epub, source_path=dest_epub, collision="overwrite")
            with mock.patch("exporters.epub_exporter.os.replace") as mock_epub_rep:
                deliver_epub_atomically(temp_epub, dest_epub, collision="skip")
                mock_epub_rep.assert_not_called()
            self.assertEqual(dest_epub.read_bytes(), b"PK_OLD_EPUB")
            deliver_epub_atomically(temp_epub, dest_epub, collision="resume")
            self.assertEqual(dest_epub.read_bytes(), b"PK_NEW_EPUB")

            # Typst `.typ` atomic delivery `skip` vs `overwrite`
            dest_typ = tmp_p / "dest.typ"
            dest_typ.write_text("// old typst", encoding="utf-8")
            with mock.patch("exporters.pdf_exporter.os.replace") as mock_typ_rep:
                deliver_typst_atomically("// new typst", dest_typ, collision="skip")
                mock_typ_rep.assert_not_called()
            self.assertEqual(dest_typ.read_text(encoding="utf-8"), "// old typst")
            deliver_typst_atomically("// new typst", dest_typ, collision="overwrite")
            self.assertEqual(dest_typ.read_text(encoding="utf-8"), "// new typst")


class TestCliExitCodesManifestAndEndToEnd(unittest.TestCase):
    def test_aligned_output_format_choices_on_inspect_and_translate_book(self) -> None:
        for script in ("inspect_document.py", "translate_book.py"):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / script), "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("{pdf,epub,typst}", proc.stdout)

    def test_dry_run_manifest_roundtrip_exit_codes_and_collision_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "workspace"
            ws.mkdir(parents=True)
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            src = _make_pdf(
                tmp_p / "sample_guide.pdf",
                [
                    "Chapter 1: Alpha\nVectors and gradients describe change in functions.",
                    "Chapter 2: Beta\nJacobian matrices generalize derivatives cleanly.",
                ],
                toc=[[1, "Chapter 1: Alpha", 1], [1, "Chapter 2: Beta", 2]],
            )
            cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")
            out_typ = tmp_p / "sample_ch1_mm.typ"

            # 1. Missing --glossary -> exit 2 (and no DB created)
            p_missing_glos = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--glossary", str(tmp_p / "nonexistent_glossary.json"),
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_missing_glos.returncode, EXIT_SLOTS_INCOMPLETE, p_missing_glos.stderr)
            self.assertFalse(list((ws / "progress").glob("*.db")) if (ws / "progress").exists() else False)

            # 2. Ambiguous chapter selector -> exit 2 pre-extraction (0 DB created)
            p_ambig = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "Chapter",
                    "--output", str(out_typ),
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_ambig.returncode, EXIT_SLOTS_INCOMPLETE, p_ambig.stderr)
            self.assertFalse(list((ws / "progress").glob("*.db")) if (ws / "progress").exists() else False)

            # 3. .typ + --output-format pdf mismatch -> exit 2
            p_mismatch = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "pdf",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_mismatch.returncode, EXIT_SLOTS_INCOMPLETE, p_mismatch.stderr)

            # 4. Valid --dry-run -> exit 4 + manifest persisted with plan_hash & db_path link
            p_dry = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_dry.returncode, EXIT_AWAITING_CONFIRMATION, p_dry.stderr)
            dry_json = json.loads(p_dry.stdout)
            plan_hash = dry_json["plan_hash"]
            expected_db = dry_json["db_path"]
            self.assertTrue(manifest_path.exists())
            manifest_data = load_manifest(manifest_path)
            latest_run = manifest_data["runs"][manifest_data["latest_run_id"]]
            self.assertEqual(latest_run["plan_hash"], plan_hash)
            self.assertEqual(_norm_path(latest_run["db_path"]), _norm_path(expected_db))
            self.assertEqual(latest_run["status"], "awaiting_confirmation")

            # 5. Executing without --confirm-plan / --yes -> exit 4
            p_no_confirm = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_no_confirm.returncode, EXIT_AWAITING_CONFIRMATION, p_no_confirm.stderr)

            # 6. Wrong --confirm-plan hash -> exit 5
            p_bad_hash = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", "deadbeefcafebabe",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_bad_hash.returncode, EXIT_PLAN_HASH_MISMATCH, p_bad_hash.stderr)

            # 7. Confirmed execution -> exit 0, creates DB + .typ output + manifest updated
            p_exec = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", plan_hash,
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_exec.returncode, 0, p_exec.stderr)
            exec_json = json.loads(p_exec.stdout)
            self.assertTrue(out_typ.exists())
            self.assertTrue(Path(expected_db).exists())
            self.assertEqual(_norm_path(exec_json["db_path"]), _norm_path(expected_db))

            manifest_after = load_manifest(manifest_path)
            latest_after = manifest_after["runs"][manifest_after["latest_run_id"]]
            self.assertTrue(latest_after["confirmed"])
            self.assertEqual(latest_after["status"], "typst_exported")
            self.assertEqual(latest_after["output_sha256"], exec_json["output_sha256"])

            # 8. Re-run without --collision when DB & output exist -> exit 2 (collision_policy_required)
            p_col_req = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_col_req.returncode, EXIT_SLOTS_INCOMPLETE, p_col_req.stderr)
            self.assertEqual(
                json.loads(p_col_req.stdout)["slots"]["collision"]["error"],
                "collision_policy_required",
            )

            # 9. Re-run with --collision skip -> sentinel preserved untouched
            out_typ.write_text("// SENTINEL_KEEP", encoding="utf-8")
            p_skip_dry = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "skip",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_skip_dry.returncode, EXIT_AWAITING_CONFIRMATION)
            skip_hash = json.loads(p_skip_dry.stdout)["plan_hash"]
            p_skip_exec = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "skip",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--confirm-plan", skip_hash,
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_skip_exec.returncode, 0, p_skip_exec.stderr)
            self.assertEqual(json.loads(p_skip_exec.stdout)["delivery_action"], "skipped")
            self.assertEqual(out_typ.read_text(encoding="utf-8"), "// SENTINEL_KEEP")

            # 10. Re-run with --collision resume -> reuses cached DB (0 model calls) and writes output
            p_resume = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "resume",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_resume.returncode, 0, p_resume.stderr)
            res_json = json.loads(p_resume.stdout)
            self.assertEqual(res_json["translation"]["model_calls"], 0)
            self.assertNotEqual(out_typ.read_text(encoding="utf-8"), "// SENTINEL_KEEP")

            # 11. Re-run with --collision overwrite -> forces re-translation (>0 model calls)
            p_over = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "chapter",
                    "--chapter", "1",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "overwrite",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_over.returncode, 0, p_over.stderr)
            over_json = json.loads(p_over.stdout)
            self.assertGreater(over_json["translation"]["model_calls"], 0)

    def test_translate_document_intake_and_confirm_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ws = tmp_p / "workspace"
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            src = _make_pdf(tmp_p / "single.pdf", ["Chapter 1\nSimple text block."])
            out_typ = tmp_p / "single_mm.typ"
            cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")

            # Seed DB via translate_book --yes
            p_seed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(out_typ),
                    "--output-format", "typst",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_seed.returncode, 0, p_seed.stderr)
            db_path = json.loads(p_seed.stdout)["db_path"]

            # translate_document.py --dry-run returns exit 4 and persists manifest
            p_td_dry = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_document.py"),
                    "--db", db_path,
                    "--mode", "full-book",
                    "--collision", "resume",
                    "--tone", "technical_manual",
                    "--dry-run",
                    "--manifest", str(manifest_path),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_td_dry.returncode, EXIT_AWAITING_CONFIRMATION, p_td_dry.stderr)
            td_hash = json.loads(p_td_dry.stdout)["plan_hash"]

            # Bad confirm hash on translate_document.py -> exit 5
            p_td_bad = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_document.py"),
                    "--db", db_path,
                    "--mode", "full-book",
                    "--collision", "resume",
                    "--tone", "technical_manual",
                    "--confirm-plan", "000000000000",
                    "--manifest", str(manifest_path),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_td_bad.returncode, EXIT_PLAN_HASH_MISMATCH, p_td_bad.stderr)

            # Matching confirm hash -> exit 0
            p_td_ok = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_document.py"),
                    "--db", db_path,
                    "--mode", "full-book",
                    "--collision", "resume",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--confirm-plan", td_hash,
                    "--manifest", str(manifest_path),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p_td_ok.returncode, 0, p_td_ok.stderr)

    def test_default_android_output_dir_spaces_manifest_and_source_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spaced_default_dir = tmp_p / "Download" / "MMxlate translated documents"
            ws = tmp_p / "workspace"
            manifest_path = tmp_p / ".mmxlate" / "manifest.json"
            src = _make_pdf(
                spaced_default_dir / "source_doc.pdf",
                ["Chapter 1\nSpace-containing directory test paragraph."],
            )
            self.assertTrue(src.exists())

            # 1. Android /storage/emulated/0/Download detection returns Download/MMxlate translated documents
            orig_exists = Path.exists

            def fake_exists(self_path: Path) -> bool:
                if self_path.as_posix().rstrip("/") == "/storage/emulated/0/Download":
                    return True
                return orig_exists(self_path)

            with mock.patch.dict(os.environ, {"MMXLATE_OUTPUT_DIR": ""}, clear=False):
                with mock.patch.object(Path, "exists", fake_exists):
                    self.assertEqual(
                        get_default_output_dir(),
                        Path("/storage/emulated/0/Download") / "MMxlate translated documents",
                    )

            # 2. MMXLATE_OUTPUT_DIR override with spaces appears intact in dry-run preview & manifest.json
            env = {**os.environ, "MMXLATE_OUTPUT_DIR": str(spaced_default_dir)}
            p_dry = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--dry-run",
                    "--json",
                ],
                env=env,
            )
            self.assertEqual(p_dry.returncode, EXIT_SLOTS_INCOMPLETE, p_dry.stderr)
            dry_json = json.loads(p_dry.stdout)
            expected_default_out = str(spaced_default_dir / "source_doc_mm.pdf")
            self.assertEqual(
                _norm_path(dry_json["proposed_defaults"]["output_path"]),
                _norm_path(expected_default_out),
            )
            self.assertEqual(
                _norm_path(dry_json["slots"]["output_path"]["proposed_default"]["output_path"]),
                _norm_path(expected_default_out),
            )
            self.assertIn(
                "Download/MMxlate translated documents",
                format_intake_prompt(dry_json).replace("\\", "/"),
            )

            manifest_data = load_manifest(manifest_path)
            latest_run = manifest_data["runs"][manifest_data["latest_run_id"]]
            self.assertEqual(_norm_path(latest_run["default_output_dir"]), _norm_path(spaced_default_dir))
            self.assertEqual(
                _norm_path(latest_run["proposed_defaults"]["output_path"]),
                _norm_path(expected_default_out),
            )

            # 3. Explicit --output in space-containing path works end-to-end without splitting on spaces
            cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")
            explicit_out = spaced_default_dir / "explicit custom output_mm.typ"
            p_exec = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(explicit_out),
                    "--output-format", "typst",
                    "--tone", "technical_manual",
                    "--adapter", "cli",
                    "--cli-cmd", cli_cmd,
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ],
                env=env,
            )
            self.assertEqual(p_exec.returncode, 0, p_exec.stderr)
            self.assertTrue(explicit_out.exists())
            self.assertEqual(
                _norm_path(json.loads(p_exec.stdout)["output_path"]),
                _norm_path(explicit_out),
            )

            # 4. Source-overwrite protection still blocks overwriting source in space-containing dir
            p_overwrite_src = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(src),
                    "--mode", "full-book",
                    "--output", str(src),
                    "--collision", "overwrite",
                    "--workspace", str(ws),
                    "--manifest", str(manifest_path),
                    "--yes",
                    "--json",
                ],
                env=env,
            )
            self.assertEqual(p_overwrite_src.returncode, EXIT_SLOTS_INCOMPLETE, p_overwrite_src.stderr)
            self.assertEqual(
                json.loads(p_overwrite_src.stdout)["slots"]["output_path"]["error"],
                "output_matches_source",
            )
            temp_pdf = tmp_p / "temp_build.pdf"
            temp_pdf.write_bytes(b"%PDF-1.4\nTEST\n")
            with self.assertRaises(ValueError):
                deliver_pdf_atomically(temp_pdf, src, source_path=src, collision="overwrite")


if __name__ == "__main__":
    unittest.main()

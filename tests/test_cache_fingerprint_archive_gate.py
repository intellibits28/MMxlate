"""Unit and CLI regression tests for cache fingerprint guard & archive-first lifecycle."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.cache_guard import (
    archive_progress_db,
    compare_cache_fingerprints,
    compute_block_map_hash,
    compute_current_fingerprint,
    get_current_extractor_version,
    inspect_existing_db_state,
    normalize_tone_fingerprint,
    reset_progress_db,
)
from engine.intake import (
    EXIT_AWAITING_CONFIRMATION,
    EXIT_PLAN_HASH_MISMATCH,
    EXIT_SLOTS_INCOMPLETE,
    build_intake_plan,
    load_manifest,
)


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


def _make_override_glossary(path: Path, target: str = "ဗက်တာ") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "glossary_version": "9.9",
        "entries": [
            {
                "source_term": "vector",
                "target_term": target,
                "case_sensitive": False,
                "notes": "test override",
            }
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


class TestCacheGuardHelpers(unittest.TestCase):
    def test_gitignore_explicitly_ignores_mmxlate_archive(self) -> None:
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        lines = [ln.strip() for ln in gitignore_text.splitlines()]
        self.assertIn(".mmxlate/", lines)
        self.assertIn(".mmxlate/archive/", lines)

    def test_block_map_hash_and_compare_dimensions(self) -> None:
        blocks_a = [
            {"order_index": 0, "block_id": "blk_1", "chapter_id": "ch_001", "block_type": "heading", "source_page": 1, "source_text": "Intro"},
            {"order_index": 1, "block_id": "blk_2", "chapter_id": "ch_001", "block_type": "paragraph", "source_page": 1, "source_text": "Vectors in R^n."},
        ]
        blocks_b = [
            {"order_index": 0, "block_id": "blk_1", "chapter_id": "ch_001", "block_type": "heading", "source_page": 1, "source_text": "Intro"},
            {"order_index": 1, "block_id": "blk_2", "chapter_id": "ch_001", "block_type": "paragraph", "source_page": 2, "source_text": "Vectors in R^n."},
        ]
        h_a = compute_block_map_hash(blocks_a)
        h_b = compute_block_map_hash(blocks_b)
        self.assertTrue(h_a)
        self.assertEqual(h_a, compute_block_map_hash(list(reversed(blocks_a))))
        self.assertNotEqual(h_a, h_b)

        base_fp = {
            "source_sha256": "abc123",
            "extractor_version": get_current_extractor_version("pdf"),
            "glossary_hash": "glo_1",
            "tone_profile": normalize_tone_fingerprint(
                {"preset_id": "technical_manual", "register": "Tech", "doc_type": "technical_manual", "mixed_register": True}
            ),
            "block_map_hash": h_a,
        }
        existing_exact = {
            "has_existing_state": True,
            "stored_fingerprint": dict(base_fp),
            "db_block_map_hash": h_a,
            "sidecar_block_map_hash": h_a,
            "post_export_or_qa": True,
            "lifecycle_state": "exported",
        }
        cmp_ok = compare_cache_fingerprints(base_fp, existing_exact)
        self.assertTrue(cmp_ok["exact_match"])
        self.assertEqual(cmp_ok["mismatched_fields"], [])
        self.assertTrue(cmp_ok["post_export_or_qa"])

        # Alter every single fingerprint dimension independently
        mutated = [
            ("source_sha256", {**base_fp, "source_sha256": "different_src"}),
            ("extractor_version", {**base_fp, "extractor_version": "pdf:9.9.9"}),
            ("glossary_hash", {**base_fp, "glossary_hash": "glo_other"}),
            ("tone_profile", {**base_fp, "tone_profile": {**base_fp["tone_profile"], "preset_id": "academic_paper"}}),
            ("block_map_hash", {**base_fp, "block_map_hash": h_b}),
        ]
        for field_name, cand in mutated:
            cmp_bad = compare_cache_fingerprints(cand, existing_exact)
            self.assertFalse(cmp_bad["exact_match"])
            self.assertEqual(cmp_bad["mismatched_fields"], [field_name])

        # Sidecar vs DB block_map_hash drift check even when current block_map_hash is None (pre-extract)
        drift_state = {
            **existing_exact,
            "sidecar_block_map_hash": h_b,
        }
        cmp_drift = compare_cache_fingerprints({**base_fp, "block_map_hash": None}, drift_state)
        self.assertFalse(cmp_drift["exact_match"])
        self.assertIn("block_map_hash", cmp_drift["mismatched_fields"])

    def test_tone_fingerprint_ignores_volatile_doc_type_but_catches_real_tone_changes(self) -> None:
        base_tone = {
            "preset_id": "default",
            "register": "Clear, informative, natural Burmese",
            "doc_type": "default",
            "mixed_register": False,
        }
        body_detected_tone = {
            "preset_id": "default",
            "register": "Clear, informative, natural Burmese",
            "doc_type": "legal_document",
            "mixed_register": False,
        }
        stored_state = {
            "has_existing_state": True,
            "stored_fingerprint": {
                "source_sha256": "abc123",
                "extractor_version": "pdf:1.3.0",
                "glossary_hash": "glo_1",
                "tone_profile": body_detected_tone,
                "block_map_hash": "bmap_1",
            },
            "db_block_map_hash": "bmap_1",
            "sidecar_block_map_hash": "bmap_1",
            "post_export_or_qa": True,
            "lifecycle_state": "qa_passed",
        }
        current_fp = {
            "source_sha256": "abc123",
            "extractor_version": "pdf:1.3.0",
            "glossary_hash": "glo_1",
            "tone_profile": base_tone,
            "block_map_hash": None,
        }
        cmp_ok = compare_cache_fingerprints(current_fp, stored_state)
        self.assertTrue(cmp_ok["exact_match"])
        self.assertEqual(cmp_ok["mismatched_fields"], [])

        for altered in (
            {**base_tone, "preset_id": "academic_paper"},
            {**base_tone, "preset_id": "custom", "register": "light self-study Burmese"},
            {**base_tone, "mixed_register": True},
        ):
            cmp_bad = compare_cache_fingerprints({**current_fp, "tone_profile": altered}, stored_state)
            self.assertFalse(cmp_bad["exact_match"])
            self.assertEqual(cmp_bad["mismatched_fields"], ["tone_profile"])


class TestCliCacheFingerprintAndArchiveLifecycle(unittest.TestCase):
    def _seed_typst_project(
        self,
        tmp_p: Path,
        *,
        tone: str = "technical_manual",
        override_glossary: Path | None = None,
        doc_id: str | None = None,
        pdf_pages: list[str] | None = None,
    ) -> dict[str, object]:
        ws = tmp_p / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        manifest_path = tmp_p / ".mmxlate" / "manifest.json"
        src = _make_pdf(
            tmp_p / "slide_notes.pdf",
            pdf_pages or ["Chapter 1: Vectors\nA vector describes direction and magnitude clearly."],
        )
        out_typ = tmp_p / "slide_notes_mm.typ"
        cli_cmd = _make_mock_cli_translator(tmp_p / "mock_cli.py")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "translate_book.py"),
            "--input", str(src),
            "--mode", "full-book",
            "--output", str(out_typ),
            "--output-format", "typst",
            "--pdf-mode", "text",
            "--tone", tone,
            "--adapter", "cli",
            "--cli-cmd", cli_cmd,
            "--workspace", str(ws),
            "--manifest", str(manifest_path),
            "--yes",
            "--json",
        ]
        if override_glossary:
            cmd.extend(["--override-glossary", str(override_glossary)])
        if doc_id:
            cmd.extend(["--doc-id", doc_id])
        proc = _run_cli(cmd)
        self.assertEqual(proc.returncode, 0, f"Seed failed: {proc.stdout}\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        return {
            "ws": ws,
            "manifest": manifest_path,
            "src": src,
            "out_typ": out_typ,
            "cli_cmd": cli_cmd,
            "db_path": Path(payload["db_path"]),
            "doc_id": payload["doc_id"],
            "payload": payload,
        }

    def test_exact_match_resumes_and_surfaces_post_export_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._seed_typst_project(Path(tmp), tone="technical_manual")
            manifest_data = load_manifest(ctx["manifest"])
            self.assertEqual(manifest_data["schema_version"], "1.0")
            self.assertIn(ctx["doc_id"], manifest_data.get("db_fingerprints", {}))

            # Pure --intake stays read-only and reports exact match + post_export_or_qa
            p_intake = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "resume",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_intake.returncode, EXIT_AWAITING_CONFIRMATION, p_intake.stderr)
            intake_json = json.loads(p_intake.stdout)
            self.assertFalse(intake_json["manifest_written"])
            self.assertTrue(intake_json["slots_ready"])
            self.assertTrue(intake_json["cache_fingerprint"]["exact_match"])
            self.assertTrue(intake_json["cache_fingerprint"]["post_export_or_qa"])
            self.assertTrue(
                any("completed export/QA" in w for w in intake_json.get("warnings") or [])
            )

            # Confirm with --cache-action continue -> 0 model calls
            p_dry = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "resume",
                    "--cache-action", "continue",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(p_dry.returncode, EXIT_AWAITING_CONFIRMATION, p_dry.stderr)
            plan_hash = json.loads(p_dry.stdout)["plan_hash"]

            p_exec = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--collision", "resume",
                    "--cache-action", "continue",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--confirm-plan", plan_hash,
                    "--json",
                ]
            )
            self.assertEqual(p_exec.returncode, 0, p_exec.stderr)
            exec_json = json.loads(p_exec.stdout)
            self.assertEqual(exec_json["translation"]["model_calls"], 0)
            self.assertEqual(exec_json["cache_action"], "continue")

    def test_mismatches_block_silent_resume_and_block_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            gloss_a = _make_override_glossary(tmp_p / "gloss_a.json", target="ဗက်တာ-A")
            gloss_b = _make_override_glossary(tmp_p / "gloss_b.json", target="ဗက်တာ-B")
            ctx = self._seed_typst_project(
                tmp_p,
                tone="technical_manual",
                override_glossary=gloss_a,
                doc_id="fixed_doc",
            )
            db_path = Path(ctx["db_path"])
            orig_bytes = db_path.read_bytes()

            # 1. Tone mismatch blocks silent `--collision resume` AND rejects `--cache-action continue`
            for extra_flags, expected_err in [
                ([], "cache_fingerprint_mismatch"),
                (["--cache-action", "continue"], "cache_continue_requires_exact_fingerprint_match"),
            ]:
                p_tone = _run_cli(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "translate_book.py"),
                        "--input", str(ctx["src"]),
                        "--doc-id", "fixed_doc",
                        "--mode", "full-book",
                        "--output", str(ctx["out_typ"]),
                        "--output-format", "typst",
                        "--pdf-mode", "text",
                        "--tone", "light self-study Burmese",
                        "--override-glossary", str(gloss_a),
                        "--collision", "resume",
                        *extra_flags,
                        "--workspace", str(ctx["ws"]),
                        "--manifest", str(ctx["manifest"]),
                        "--dry-run",
                        "--json",
                    ]
                )
                self.assertEqual(p_tone.returncode, EXIT_SLOTS_INCOMPLETE, p_tone.stderr)
                tone_json = json.loads(p_tone.stdout)
                self.assertFalse(tone_json["slots_ready"])
                self.assertEqual(tone_json["slots"]["collision"]["error"], expected_err)
                self.assertIn("tone_profile", tone_json["cache_fingerprint"]["mismatched_fields"])
            self.assertEqual(db_path.read_bytes(), orig_bytes)

            # 2. Glossary hash mismatch
            p_glos = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--doc-id", "fixed_doc",
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--override-glossary", str(gloss_b),
                    "--collision", "resume",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_glos.returncode, EXIT_SLOTS_INCOMPLETE, p_glos.stderr)
            glos_json = json.loads(p_glos.stdout)
            self.assertIn("glossary_hash", glos_json["cache_fingerprint"]["mismatched_fields"])
            self.assertEqual(glos_json["slots"]["collision"]["error"], "cache_fingerprint_mismatch")

            # 3. Source SHA-256 mismatch (updated PDF content under same doc-id)
            alt_src = _make_pdf(
                tmp_p / "slide_notes_v2.pdf",
                ["Chapter 1: Vectors v2\nUpdated manuscript sentence with new content."],
            )
            p_src = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(alt_src),
                    "--doc-id", "fixed_doc",
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--override-glossary", str(gloss_a),
                    "--collision", "resume",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(p_src.returncode, EXIT_SLOTS_INCOMPLETE, p_src.stderr)
            self.assertIn("source_sha256", json.loads(p_src.stdout)["cache_fingerprint"]["mismatched_fields"])

            # 4. Extractor version mismatch (older parser_version in DB metadata_json)
            conn = sqlite3.connect(str(db_path))
            try:
                row = conn.execute("SELECT metadata_json FROM project_meta LIMIT 1").fetchone()
                meta_obj = json.loads(row[0] or "{}")
                orig_ver = meta_obj.get("parser_version")
                meta_obj["parser_version"] = "0.9.0"
                conn.execute("UPDATE project_meta SET metadata_json = ?", (json.dumps(meta_obj),))
                conn.commit()
            finally:
                conn.close()

            p_ext = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "inspect_document.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--override-glossary", str(gloss_a),
                    "--collision", "resume",
                    "--db", str(db_path),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_ext.returncode, EXIT_SLOTS_INCOMPLETE, p_ext.stderr)
            ext_plan = json.loads(p_ext.stdout)["intake_plan"]
            self.assertFalse(ext_plan["manifest_written"])
            self.assertIn("extractor_version", ext_plan["cache_fingerprint"]["mismatched_fields"])

            # Restore parser_version & test post-extract live block_map_hash drift guard in translate_book.py
            conn = sqlite3.connect(str(db_path))
            try:
                row = conn.execute("SELECT metadata_json FROM project_meta LIMIT 1").fetchone()
                meta_obj = json.loads(row[0] or "{}")
                if orig_ver is not None:
                    meta_obj["parser_version"] = orig_ver
                else:
                    meta_obj.pop("parser_version", None)
                conn.execute("UPDATE project_meta SET metadata_json = ?", (json.dumps(meta_obj),))
                # Shift order_index on one block so DB block_map_hash differs from newly extracted IR blocks
                conn.execute("UPDATE blocks SET order_index = order_index + 50 WHERE order_index = 0")
                conn.commit()
            finally:
                conn.close()

            p_bmap = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--doc-id", "fixed_doc",
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--override-glossary", str(gloss_a),
                    "--collision", "resume",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--yes",
                    "--json",
                ]
            )
            self.assertEqual(p_bmap.returncode, EXIT_SLOTS_INCOMPLETE, p_bmap.stderr)
            bmap_json = json.loads(p_bmap.stdout)
            self.assertEqual(bmap_json["slots"]["collision"]["error"], "cache_fingerprint_mismatch")
            self.assertIn("block_map_hash", bmap_json["cache_fingerprint"]["mismatched_fields"])

            # Without sidecar manifest, post-extract live block_map_hash guard still catches drift before DB upsert
            fresh_manifest = tmp_p / ".mmxlate" / "fresh_manifest.json"
            p_bmap_live = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--doc-id", "fixed_doc",
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "technical_manual",
                    "--override-glossary", str(gloss_a),
                    "--collision", "resume",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(fresh_manifest),
                    "--yes",
                    "--json",
                ]
            )
            self.assertEqual(p_bmap_live.returncode, EXIT_SLOTS_INCOMPLETE, p_bmap_live.stderr)
            bmap_live_json = json.loads(p_bmap_live.stdout)
            self.assertEqual(bmap_live_json["status"], "cache_fingerprint_mismatch")
            self.assertIn("block_map_hash", bmap_live_json["cache_fingerprint"]["mismatched_fields"])

    def test_archive_and_fresh_and_reset_flows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ctx = self._seed_typst_project(tmp_p, tone="technical_manual")
            db_path = Path(ctx["db_path"])
            archive_dir = ctx["manifest"].parent / "archive"
            old_state = inspect_existing_db_state(db_path)
            old_bmap = old_state["db_block_map_hash"]

            # 1. Dry-run with `--cache-action archive-and-fresh` under tone change -> exit 4, does NOT archive yet
            p_dry = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "light self-study Burmese",
                    "--collision", "resume",
                    "--cache-action", "archive-and-fresh",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(p_dry.returncode, EXIT_AWAITING_CONFIRMATION, p_dry.stderr)
            dry_json = json.loads(p_dry.stdout)
            self.assertTrue(dry_json["slots_ready"])
            self.assertEqual(dry_json["slots"]["collision"]["cache_action"], "archive-and-fresh")
            self.assertFalse(archive_dir.exists() and any(archive_dir.glob("*.db")))
            plan_hash = dry_json["plan_hash"]

            # 2. Wrong --confirm-plan still returns exit 5 and leaves DB unarchived
            p_bad = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "light self-study Burmese",
                    "--collision", "resume",
                    "--cache-action", "archive-and-fresh",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--confirm-plan", "badbadbadbad1234",
                    "--json",
                ]
            )
            self.assertEqual(p_bad.returncode, EXIT_PLAN_HASH_MISMATCH, p_bad.stderr)
            self.assertFalse(archive_dir.exists() and any(archive_dir.glob("*.db")))

            # 3. Confirmed execution archives old DB into .mmxlate/archive/ and freshly translates
            p_exec = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "light self-study Burmese",
                    "--collision", "resume",
                    "--cache-action", "archive-and-fresh",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--confirm-plan", plan_hash,
                    "--json",
                ]
            )
            self.assertEqual(p_exec.returncode, 0, f"{p_exec.stdout}\n{p_exec.stderr}")
            exec_json = json.loads(p_exec.stdout)
            self.assertEqual(exec_json["cache_action"], "archive-and-fresh")
            self.assertGreater(exec_json["translation"]["newly_translated"], 0)
            self.assertGreater(exec_json["translation"]["model_calls"], 0)

            archived_path = Path(exec_json["archived_db"])
            self.assertTrue(archived_path.exists())
            self.assertEqual(archived_path.parent, archive_dir.resolve())
            self.assertTrue(archived_path.with_suffix(".json").exists())

            # Verify archived DB is a readable SQLite snapshot with old block map intact
            arch_state = inspect_existing_db_state(archived_path)
            self.assertTrue(arch_state["is_valid_sqlite"])
            self.assertEqual(arch_state["db_block_map_hash"], old_bmap)

            m_after = load_manifest(ctx["manifest"])
            self.assertEqual(m_after["schema_version"], "1.0")
            self.assertTrue(m_after.get("archives"))
            fp_rec = m_after["db_fingerprints"][ctx["doc_id"]]
            self.assertEqual(fp_rec["tone_profile"]["preset_id"], "custom")

            # 4. `--cache-action reset` clears & rebuilds DB without creating another archive file
            archives_before_reset = list(archive_dir.glob("*.db"))
            p_reset = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "academic_paper",
                    "--collision", "resume",
                    "--cache-action", "reset",
                    "--adapter", "cli",
                    "--cli-cmd", str(ctx["cli_cmd"]),
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--yes",
                    "--json",
                ]
            )
            self.assertEqual(p_reset.returncode, 0, p_reset.stderr)
            reset_json = json.loads(p_reset.stdout)
            self.assertIsNone(reset_json.get("archived_db"))
            self.assertGreater(reset_json["translation"]["model_calls"], 0)
            self.assertEqual(list(archive_dir.glob("*.db")), archives_before_reset)

    def test_translate_document_cache_action_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._seed_typst_project(Path(tmp), tone="technical_manual")
            # Changing tone on translate_document.py --db --collision resume blocks silent resume (exit 2)
            p_td = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_document.py"),
                    "--db", str(ctx["db_path"]),
                    "--mode", "full-book",
                    "--collision", "resume",
                    "--tone", "academic_paper",
                    "--manifest", str(ctx["manifest"]),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_td.returncode, EXIT_SLOTS_INCOMPLETE, p_td.stderr)
            td_json = json.loads(p_td.stdout)
            self.assertFalse(td_json["manifest_written"])
            self.assertEqual(td_json["slots"]["collision"]["error"], "cache_fingerprint_mismatch")
            self.assertIn("tone_profile", td_json["cache_fingerprint"]["mismatched_fields"])

            # Direct helper tests for archive/reset cleanup
            fake_db = Path(tmp) / "dummy_state.db"
            fake_db.write_bytes(b"non-sqlite-stub")
            rec = archive_progress_db(fake_db, archive_dir=Path(tmp) / "arch", doc_id="stub")
            self.assertTrue(Path(rec["archived_db_path"]).exists())
            self.assertFalse(fake_db.exists())
            res = reset_progress_db(fake_db)
            self.assertEqual(res["removed_paths"], [])

    def test_doc_type_drift_between_inspect_and_db_allows_exact_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._seed_typst_project(Path(tmp), tone="default")
            db_path = Path(ctx["db_path"])
            # Simulate body-detected doc_type stored in DB while pre-extract inspect sees "default"
            conn = sqlite3.connect(str(db_path))
            try:
                row = conn.execute("SELECT tone_profile_json FROM project_meta LIMIT 1").fetchone()
                tp = json.loads(row[0] or "{}")
                tp["doc_type"] = "legal_document"
                conn.execute("UPDATE project_meta SET tone_profile_json = ?", (json.dumps(tp),))
                conn.commit()
            finally:
                conn.close()

            # Same preset/register/mixed_register resumes cleanly (exit 4, exact_match=True)
            p_same = _run_cli(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "translate_book.py"),
                    "--input", str(ctx["src"]),
                    "--mode", "full-book",
                    "--output", str(ctx["out_typ"]),
                    "--output-format", "typst",
                    "--pdf-mode", "text",
                    "--tone", "default",
                    "--collision", "resume",
                    "--workspace", str(ctx["ws"]),
                    "--manifest", str(ctx["manifest"]),
                    "--intake",
                    "--json",
                ]
            )
            self.assertEqual(p_same.returncode, EXIT_AWAITING_CONFIRMATION, p_same.stderr)
            same_json = json.loads(p_same.stdout)
            self.assertTrue(same_json["slots_ready"])
            self.assertFalse(same_json["manifest_written"])
            self.assertTrue(same_json["cache_fingerprint"]["exact_match"])
            self.assertTrue(same_json["cache_fingerprint"]["post_export_or_qa"])
            self.assertTrue(same_json["slots"]["collision"].get("ask_back_recommended"))

            # Real preset, custom-tone, or mixed_register changes still block silent resume (exit 2)
            for flags in (
                ["--tone", "academic_paper"],
                ["--tone", "light self-study Burmese"],
                ["--tone", "default", "--mixed-register"],
            ):
                p_diff = _run_cli(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "translate_book.py"),
                        "--input", str(ctx["src"]),
                        "--mode", "full-book",
                        "--output", str(ctx["out_typ"]),
                        "--output-format", "typst",
                        "--pdf-mode", "text",
                        *flags,
                        "--collision", "resume",
                        "--workspace", str(ctx["ws"]),
                        "--manifest", str(ctx["manifest"]),
                        "--intake",
                        "--json",
                    ]
                )
                self.assertEqual(p_diff.returncode, EXIT_SLOTS_INCOMPLETE, f"{flags}: {p_diff.stderr}")
                diff_json = json.loads(p_diff.stdout)
                self.assertEqual(diff_json["slots"]["collision"]["error"], "cache_fingerprint_mismatch")
                self.assertIn("tone_profile", diff_json["cache_fingerprint"]["mismatched_fields"])


if __name__ == "__main__":
    unittest.main()

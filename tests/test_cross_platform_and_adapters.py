"""Tests for cross-platform path resolution, multi-CLI adapters, and scripts/doctor.py."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.context_manager import DEFAULT_STYLE_PATH
from engine.intake import get_default_output_dir
from engine.model_adapter import (
    ClaudeCliAdapter,
    CodexCliAdapter,
    GeminiCliAdapter,
    GenericCliAdapter,
    ModelAdapterError,
)
from exporters.pdf_exporter import get_default_font_paths
from parsers.base import get_default_search_dirs


REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "translation_chunk_response.json"


class TestCrossPlatformPaths(unittest.TestCase):
    def test_default_style_path_is_repo_relative(self) -> None:
        self.assertEqual(DEFAULT_STYLE_PATH.resolve(), (REPO_ROOT / "STYLE.md").resolve())
        self.assertTrue(DEFAULT_STYLE_PATH.exists())

    def test_get_default_output_dir_env_override_and_desktop_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom_dir = Path(td) / "custom_out"
            with mock.patch.dict(os.environ, {"MMXLATE_OUTPUT_DIR": str(custom_dir)}, clear=False):
                self.assertEqual(get_default_output_dir(), custom_dir)

            # Simulate non-Termux desktop when /storage/emulated/0 does not exist
            orig_exists = Path.exists

            def fake_exists(self_path: Path) -> bool:
                if str(self_path).startswith("/storage/emulated/0"):
                    return False
                return orig_exists(self_path)

            with mock.patch.dict(os.environ, {"MMXLATE_OUTPUT_DIR": "", "TERMUX_VERSION": ""}, clear=False):
                with mock.patch.object(Path, "exists", fake_exists):
                    self.assertEqual(get_default_output_dir(), Path.home() / "Documents" / "MMxlate")

    def test_get_default_search_dirs_desktop_fallback(self) -> None:
        orig_exists = Path.exists

        def fake_exists(self_path: Path) -> bool:
            if str(self_path) == "/storage/emulated/0":
                return False
            return orig_exists(self_path)

        with mock.patch.dict(os.environ, {"TERMUX_VERSION": ""}, clear=False):
            with mock.patch.object(Path, "exists", fake_exists):
                dirs = get_default_search_dirs()
                self.assertEqual(dirs, ("~/Downloads", "~/Documents", "."))

    def test_get_default_font_paths_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            real_font_dir = Path(td) / "fonts_ok"
            real_font_dir.mkdir()
            missing_font_dir = Path(td) / "fonts_missing"
            env_val = f"{real_font_dir}{os.pathsep}{missing_font_dir}"
            with mock.patch.dict(os.environ, {"MMXLATE_FONT_PATHS": env_val}, clear=False):
                paths = get_default_font_paths()
                self.assertIn(os.path.normpath(str(real_font_dir)), paths)
                self.assertNotIn(os.path.normpath(str(missing_font_dir)), paths)


class TestMultiCliAdapters(unittest.TestCase):
    def _mock_proc(self, stdout_obj: object, returncode: int = 0) -> subprocess.CompletedProcess[str]:
        stdout_text = stdout_obj if isinstance(stdout_obj, str) else json.dumps(stdout_obj)
        return subprocess.CompletedProcess(
            args=["mock"],
            returncode=returncode,
            stdout=stdout_text,
            stderr="",
        )

    def test_claude_cli_adapter_unwraps_result_envelope(self) -> None:
        payload = {"translations": [{"block_id": "blk_0001", "translated_text": "မင်္ဂလာပါ"}]}
        envelope = {"type": "result", "is_error": False, "result": f"```json\n{json.dumps(payload)}\n```"}
        adapter = ClaudeCliAdapter(claude_bin="/usr/bin/claude", model="sonnet")
        with mock.patch("subprocess.run", return_value=self._mock_proc(envelope)) as m_run:
            res = adapter.translate_chunk("Translate hello", SCHEMA_PATH, chunk_id="ch1")
        self.assertEqual(res["translations"][0]["translated_text"], "မင်္ဂလာပါ")
        called_cmd = m_run.call_args.args[0]
        self.assertEqual(called_cmd[:4], ["/usr/bin/claude", "-p", "--output-format", "json"])
        self.assertIn("--model", called_cmd)
        self.assertEqual(m_run.call_args.kwargs["input"], "Translate hello")

    def test_codex_cli_adapter_command_and_parse(self) -> None:
        payload = {"translations": [{"block_id": "blk_0001", "translated_text": "နမူနာ"}]}
        adapter = CodexCliAdapter(codex_bin="/usr/bin/codex", model="gpt-5")
        with mock.patch("subprocess.run", return_value=self._mock_proc(payload)) as m_run:
            res = adapter.translate_chunk("Prompt", SCHEMA_PATH, chunk_id="ch1")
        self.assertEqual(res["translations"][0]["block_id"], "blk_0001")
        called_cmd = m_run.call_args.args[0]
        self.assertEqual(called_cmd, ["/usr/bin/codex", "exec", "-m", "gpt-5", "-"])

    def test_gemini_cli_adapter_command_and_parse(self) -> None:
        payload = {"translations": [{"block_id": "blk_0001", "translated_text": "စမ်းသပ်"}]}
        envelope = {"response": json.dumps(payload)}
        adapter = GeminiCliAdapter(gemini_bin="/usr/bin/gemini", model="gemini-2.5-pro")
        with mock.patch("subprocess.run", return_value=self._mock_proc(envelope)) as m_run:
            res = adapter.translate_chunk("Prompt", SCHEMA_PATH, chunk_id="ch1")
        self.assertEqual(res["translations"][0]["translated_text"], "စမ်းသပ်")
        called_cmd = m_run.call_args.args[0]
        self.assertEqual(called_cmd[:4], ["/usr/bin/gemini", "-p", "", "--output-format"])

    def test_generic_cli_adapter_placeholders_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            GenericCliAdapter(command="")

        payload = {"translations": [{"block_id": "blk_0001", "translated_text": "ပြီးပြီ"}]}
        adapter = GenericCliAdapter(
            command="my-agent --schema {schema} --model {model} -",
            model="custom-v1",
        )
        with mock.patch("subprocess.run", return_value=self._mock_proc(payload)) as m_run:
            res = adapter.translate_chunk("Prompt", SCHEMA_PATH, chunk_id="ch1")
        self.assertEqual(res["translations"][0]["translated_text"], "ပြီးပြီ")
        called_cmd = m_run.call_args.args[0]
        self.assertEqual(called_cmd[1:5], ["--schema", str(SCHEMA_PATH.resolve()), "--model", "custom-v1"])

    def test_cli_adapter_error_status_raises(self) -> None:
        adapter = ClaudeCliAdapter(claude_bin="/usr/bin/claude", max_retries=1)
        bad_env = {"is_error": True, "result": "rate limit"}
        with mock.patch("subprocess.run", return_value=self._mock_proc(bad_env)):
            with self.assertRaises(ModelAdapterError):
                adapter.translate_chunk("Prompt", SCHEMA_PATH, chunk_id="ch1")


class TestDoctorScript(unittest.TestCase):
    def test_doctor_json_output_keys(self) -> None:
        from scripts.doctor import run_diagnostics

        report = run_diagnostics()
        for key in ("platform", "python", "paths", "packages", "tools", "fonts", "agents", "python_ready", "ready"):
            self.assertIn(key, report)
        self.assertTrue(report["paths"]["style_exists"])
        self.assertIn("openai_api_key_set", report["agents"])

    def test_doctor_check_python_only_flag(self) -> None:
        import io
        from contextlib import redirect_stdout
        from scripts.doctor import main as doctor_main, run_diagnostics

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = doctor_main(["--check-python-only", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["python_ready"])

        fake_fail = dict(run_diagnostics())
        fake_fail["python_ready"] = False
        with mock.patch("scripts.doctor.run_diagnostics", return_value=fake_fail):
            with redirect_stdout(io.StringIO()):
                rc_fail = doctor_main(["--check-python-only", "--json"])
        self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()

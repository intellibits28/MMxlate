#!/usr/bin/env python3
"""Environment diagnostic checker for MMxlate across Termux/Android, Linux, macOS, and Windows."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def detect_platform_tag() -> str:
    """Return normalized platform identifier (`termux-android`, `linux`, `macos`, `windows`)."""
    if os.environ.get("TERMUX_VERSION") or Path("/data/data/com.termux").exists():
        return "termux-android"
    if sys.platform == "darwin":
        return "macos"
    if os.name == "nt" or sys.platform.startswith("win"):
        return "windows"
    return "linux"


def _probe_package(import_name: str, pip_name: str, *, required: bool) -> dict[str, Any]:
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", None)
        return {
            "import": import_name,
            "pip": pip_name,
            "required": required,
            "installed": True,
            "version": str(ver) if ver else "unknown",
        }
    except Exception as exc:
        return {
            "import": import_name,
            "pip": pip_name,
            "required": required,
            "installed": False,
            "error": str(exc),
        }


def _probe_binary(name: str, *, required: bool, version_args: tuple[str, ...] = ("--version",)) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"name": name, "required": required, "installed": False, "path": None, "version": None}
    version_line: str | None = None
    try:
        proc = subprocess.run(
            [path, *version_args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = (proc.stdout or proc.stderr or "").strip().splitlines()
        if raw:
            version_line = raw[0].strip()[:120]
    except Exception:
        version_line = None
    return {
        "name": name,
        "required": required,
        "installed": True,
        "path": path,
        "version": version_line,
    }


def _scan_fonts(font_dirs: tuple[str, ...]) -> dict[str, Any]:
    """Check font directories for Myanmar and Math fonts (using `typst fonts` if available, else filename match)."""
    myanmar_targets = ["Pyidaungsu", "Noto Serif Myanmar", "Noto Sans Myanmar", "Padauk"]
    math_targets = ["New Computer Modern Math", "STIX Two Math", "DejaVu Math TeX Gyre"]

    typst_bin = shutil.which("typst")
    typst_families: set[str] = set()
    if typst_bin:
        cmd = [typst_bin, "fonts"]
        for d in font_dirs:
            cmd.extend(["--font-path", d])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    fam = line.strip()
                    if fam:
                        typst_families.add(fam.lower())
        except Exception:
            pass

    font_files_lower: list[str] = []
    if not typst_families:
        for d in font_dirs:
            dp = Path(d)
            if not dp.is_dir():
                continue
            try:
                for p in dp.rglob("*"):
                    if p.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                        font_files_lower.append(p.stem.lower())
            except OSError:
                continue

    def _has_family(target: str) -> bool:
        tl = target.lower()
        if typst_families:
            return tl in typst_families
        compact = tl.replace(" ", "")
        return any(compact in fn.replace("-", "").replace("_", "").replace(" ", "") for fn in font_files_lower)

    myanmar_found = [f for f in myanmar_targets if _has_family(f)]
    math_found = [f for f in math_targets if _has_family(f)]
    return {
        "dirs": list(font_dirs),
        "probe_method": "typst_fonts" if typst_families else "filename_scan",
        "myanmar_found": myanmar_found,
        "myanmar_missing": [f for f in myanmar_targets if f not in myanmar_found],
        "math_found": math_found,
        "math_missing": [f for f in math_targets if f not in math_found],
    }


def _install_hints(platform_tag: str) -> dict[str, str]:
    hints = {
        "termux-android": (
            "pkg install python typst tesseract qpdf poppler && "
            "pip install -r requirements.txt"
        ),
        "linux": (
            "sudo apt install -y python3-pip tesseract-ocr qpdf poppler-utils fonts-noto-core && "
            "pip install -r requirements.txt  # + install typst via cargo/binary release"
        ),
        "macos": (
            "brew install typst tesseract qpdf poppler && "
            "pip install -r requirements.txt"
        ),
        "windows": (
            "winget install Typst.Typst UB-Mannheim.TesseractOCR qpdf.qpdf && "
            "pip install -r requirements.txt"
        ),
    }
    return {"platform_command": hints.get(platform_tag, hints["linux"])}


def run_diagnostics() -> dict[str, Any]:
    """Run full environment diagnostics and return structured status dictionary."""
    from exporters.pdf_exporter import get_default_font_paths
    from engine.intake import get_default_output_dir
    from engine.context_manager import DEFAULT_STYLE_PATH

    plat = detect_platform_tag()
    py_ok = sys.version_info >= (3, 10)

    packages = [
        _probe_package("fitz", "PyMuPDF", required=True),
        _probe_package("PIL", "Pillow", required=True),
        _probe_package("numpy", "numpy", required=True),
        _probe_package("ebooklib", "ebooklib", required=True),
        _probe_package("bs4", "beautifulsoup4", required=True),
        _probe_package("lxml", "lxml", required=True),
        _probe_package("docx", "python-docx", required=True),
        _probe_package("httpx", "httpx", required=False),
    ]

    tools = [
        _probe_binary("typst", required=True),
        _probe_binary("tesseract", required=False),
        _probe_binary("qpdf", required=False),
        _probe_binary("pdfinfo", required=False, version_args=("-v",)),
        _probe_binary("pdffonts", required=False, version_args=("-v",)),
    ]

    font_dirs = get_default_font_paths()
    fonts = _scan_fonts(font_dirs)

    agents = {
        "claude": bool(shutil.which("claude")),
        "codex": bool(shutil.which("codex")),
        "gemini": bool(shutil.which("gemini")),
        "agy": bool(shutil.which("agy")),
        "openai_api_key_set": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
        "mmxlate_cli_cmd_set": bool(os.environ.get("MMXLATE_CLI_CMD", "").strip()),
    }

    missing_req_pkgs = [p["pip"] for p in packages if p["required"] and not p["installed"]]
    missing_req_tools = [t["name"] for t in tools if t["required"] and not t["installed"]]
    python_ready = bool(py_ok and not missing_req_pkgs and DEFAULT_STYLE_PATH.exists())
    ready = bool(python_ready and not missing_req_tools)

    return {
        "platform": plat,
        "system": platform.platform(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "ok": py_ok,
        },
        "paths": {
            "repo_root": str(REPO_ROOT),
            "style_path": str(DEFAULT_STYLE_PATH),
            "style_exists": DEFAULT_STYLE_PATH.exists(),
            "default_output_dir": str(get_default_output_dir()),
        },
        "packages": packages,
        "tools": tools,
        "fonts": fonts,
        "agents": agents,
        "missing_required_packages": missing_req_pkgs,
        "missing_required_tools": missing_req_tools,
        "install_hints": _install_hints(plat),
        "python_ready": python_ready,
        "ready": ready,
    }


def _print_human_report(report: dict[str, Any]) -> None:
    print(f"MMxlate Environment Doctor ({report['platform']})")
    print("=" * 56)
    py = report["python"]
    print(f"Python:   {py['version']} ({'OK' if py['ok'] else 'NEED >=3.10'}) -> {py['executable']}")
    print(f"STYLE.md: {'OK' if report['paths']['style_exists'] else 'MISSING'} -> {report['paths']['style_path']}")
    print(f"Out dir:  {report['paths']['default_output_dir']}")

    print("\nPython Packages:")
    for pkg in report["packages"]:
        tag = "req" if pkg["required"] else "opt"
        status = f"OK ({pkg.get('version')})" if pkg["installed"] else "MISSING"
        print(f"  - {pkg['pip']:<16} [{tag}] : {status}")

    print("\nExternal Tools:")
    for tool in report["tools"]:
        tag = "req" if tool["required"] else "opt"
        status = f"OK ({tool.get('version') or tool.get('path')})" if tool["installed"] else "MISSING"
        print(f"  - {tool['name']:<16} [{tag}] : {status}")

    fonts = report["fonts"]
    print(f"\nFonts ({fonts['probe_method']}):")
    print(f"  - Search dirs: {', '.join(fonts['dirs'])}")
    print(f"  - Myanmar OK:  {', '.join(fonts['myanmar_found']) or '(none detected)'}")
    if fonts["myanmar_missing"]:
        print(f"  - Myanmar opt: {', '.join(fonts['myanmar_missing'])}")
    print(f"  - Math OK:     {', '.join(fonts['math_found']) or '(none detected)'}")

    ag = report["agents"]
    print("\nAvailable Translation Backends / CLI Agents:")
    print(
        f"  claude={ag['claude']}  codex={ag['codex']}  gemini={ag['gemini']}  "
        f"agy={ag['agy']}  OPENAI_API_KEY={ag['openai_api_key_set']}  "
        f"MMXLATE_CLI_CMD={ag['mmxlate_cli_cmd_set']}"
    )

    if not report["ready"]:
        print("\n[!] Missing required dependencies:")
        if report["missing_required_packages"]:
            print("    Packages:", ", ".join(report["missing_required_packages"]))
        if report["missing_required_tools"]:
            print("    Tools:   ", ", ".join(report["missing_required_tools"]))
        print(f"    Install hint ({report['platform']}):")
        print(f"      {report['install_hints']['platform_command']}")
    else:
        print("\n[OK] Core MMxlate PDF/EPUB pipeline dependencies are ready.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check MMxlate runtime dependencies, fonts, and CLI agents.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON diagnostics.")
    parser.add_argument(
        "--check-python-only",
        action="store_true",
        help="Exit 0 when Python version, required Python packages, and STYLE.md are valid (ignores optional external tools like Typst).",
    )
    args = parser.parse_args(argv)

    report = run_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human_report(report)
    if args.check_python_only:
        return 0 if report["python_ready"] else 1
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Isolated Stage 14 harness: constants and exclusive-write helpers (reuses earlier-stage harnesses)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.stage10_reliability.harness import (  # noqa: F401
    collect_hashes,
    compile_typst_to_png,
    is_corrupted_typst,
    render_crop_png,
    render_page_png,
    run_dataset_evaluation,
    sha256_file,
)
from tests.stage11_fidelity.harness import PROTECTED_PRODUCTION_FILES, collect_environment_info  # noqa: F401
from tests.stage13_semantic_boundary.harness import (  # noqa: F401
    STAGE12_FROZEN_ARTIFACTS,
    STAGE13_HOLDOUT_DIR,
    STAGE13_REPORT_DIR,
)

STAGE14_TEST_DIR = Path("tests/stage14_publisher_font_glyph")
STAGE14_REPORT_DIR = Path("workspace/reports/stage14_publisher_font_glyph_boundary")
STAGE14_HOLDOUT_DIR = STAGE14_REPORT_DIR / "holdout_stage14"


def write_json_exclusive(path: Path, payload: Any) -> None:
    """Create a JSON file; raise FileExistsError if it already exists (never overwrites)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2, ensure_ascii=False))


def write_text_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)

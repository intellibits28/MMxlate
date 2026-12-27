"""Phase 1: Freeze independent Stage 13 holdout manifest, ground truth, and source crops BEFORE PoC edits."""

from __future__ import annotations

import json
from pathlib import Path

from tests.stage10_reliability.harness import collect_hashes, render_crop_png, sha256_file
from tests.stage13_semantic_boundary.harness import (
    STAGE13_HOLDOUT_DIR,
    build_stage13_integrity_manifest,
)


def main() -> None:
    STAGE13_HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    crops_dir = STAGE13_HOLDOUT_DIR / "source_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    docs = [
        {
            "doc_id": "holdout13_chapter12",
            "title": "Engineering Mechanics Chapter 12",
            "local_path": "/sdcard/Download/Chapter12.pdf",
            "sha256": sha256_file(Path("/sdcard/Download/Chapter12.pdf")),
            "selected_pages": [
                {
                    "page_number": 9,
                    "reason": "Inline physics units (1 g = 9.81 m/s^2, Hz) alongside symbolic equations (F=mk, F=ma)",
                }
            ],
        },
        {
            "doc_id": "holdout13_nature_10053",
            "title": "Nature 2025 (s41586-025-10053-7)",
            "local_path": "/sdcard/Download/s41586-025-10053-7.pdf",
            "sha256": sha256_file(Path("/sdcard/Download/s41586-025-10053-7.pdf")),
            "selected_pages": [
                {
                    "page_number": 3,
                    "reason": "Parenthesized (T approx 100 mK), trailing-period g_0=2., and figure units (a=7.2 nm)",
                },
                {
                    "page_number": 4,
                    "reason": "Inline temperature inequality T < 2 K. in prose",
                },
            ],
        },
        {
            "doc_id": "holdout13_nature_09920",
            "title": "Nature 2025 (s41586-025-09920-0)",
            "local_path": "/sdcard/Download/s41586-025-09920-0.pdf",
            "sha256": sha256_file(Path("/sdcard/Download/s41586-025-09920-0.pdf")),
            "selected_pages": [
                {
                    "page_number": 3,
                    "reason": "Plot inequality |y| < 1 and prose-with-unit control within 60 cm",
                }
            ],
        },
        {
            "doc_id": "holdout13_pnas_block",
            "title": "PNAS 2015 Block et al.",
            "local_path": "/sdcard/Download/PNAS-2015-Block.pdf",
            "sha256": sha256_file(Path("/sdcard/Download/PNAS-2015-Block.pdf")),
            "selected_pages": [
                {
                    "page_number": 9,
                    "reason": "Inline statistical inequality *P < 0.05 in prose",
                }
            ],
        },
    ]

    items = [
        {
            "item_id": "holdout13_ch12_p09_01",
            "doc_id": "holdout13_chapter12",
            "page_number": 9,
            "target_category": "unit_boundary_target",
            "source_bbox": [319.0, 295.0, 403.0, 309.5],
            "math_core_bbox": [319.0, 295.0, 398.0, 309.5],
            "expected_outcome": "unsupported_or_ambiguous",
            "reference_typst": None,
            "adjacent_unit": "g; m/s^2",
            "adjacent_prose": "with a conventional standard value of 1 g = 9.81 m/s^2. A simplistic",
            "unit_belongs_to": "expression",
            "notes": "Compound unit equation 1 g = 9.81 m/s^2. with trailing period; must not accept spurious algebraic multiplication or silently drop units.",
        },
        {
            "item_id": "holdout13_ch12_p09_02",
            "doc_id": "holdout13_chapter12",
            "page_number": 9,
            "target_category": "math_target",
            "source_bbox": [348.5, 359.5, 385.5, 371.5],
            "math_core_bbox": [349.5, 359.5, 384.0, 371.5],
            "expected_outcome": "reconstruct",
            "reference_typst": "F = m k",
            "adjacent_unit": None,
            "adjacent_prose": "according to Hooke’s law (F = mk) and Newton’s",
            "unit_belongs_to": "none",
            "notes": "Parenthesized equation (F = mk) where m and k are mass & spring constant variables.",
        },
        {
            "item_id": "holdout13_ch12_p09_03",
            "doc_id": "holdout13_chapter12",
            "page_number": 9,
            "target_category": "math_target",
            "source_bbox": [212.0, 372.0, 249.0, 384.0],
            "math_core_bbox": [213.0, 372.0, 247.5, 384.0],
            "expected_outcome": "reconstruct",
            "reference_typst": "F = m a",
            "adjacent_unit": None,
            "adjacent_prose": "second law (F = ma), where F denotes",
            "unit_belongs_to": "none",
            "notes": "Parenthesized equation (F = ma) followed by comma and variable prose.",
        },
        {
            "item_id": "holdout13_ch12_p09_04",
            "doc_id": "holdout13_chapter12",
            "page_number": 9,
            "target_category": "prose_control",
            "source_bbox": [158.0, 185.5, 454.5, 197.5],
            "math_core_bbox": None,
            "expected_outcome": "zero_accepted_regions",
            "reference_typst": None,
            "adjacent_unit": None,
            "adjacent_prose": "Accelerometers are sensors used to measure linear acceleration, viz.,",
            "unit_belongs_to": "none",
            "notes": "Pure English prose negative control.",
        },
        {
            "item_id": "holdout13_nat10053_p03_01",
            "doc_id": "holdout13_nature_10053",
            "page_number": 3,
            "target_category": "unit_boundary_target",
            "source_bbox": [305.5, 68.5, 360.5, 80.5],
            "math_core_bbox": [308.5, 68.5, 350.0, 80.0],
            "expected_outcome": "unsupported_or_ambiguous",
            "reference_typst": None,
            "adjacent_unit": "mK",
            "adjacent_prose": "(T ≈ 100 mK), for which we use",
            "unit_belongs_to": "expression",
            "notes": "Parenthesized physical value (T approx 100 mK); must not accept T approx 100 m K multiplication.",
        },
        {
            "item_id": "holdout13_nat10053_p03_02",
            "doc_id": "holdout13_nature_10053",
            "page_number": 3,
            "target_category": "math_target",
            "source_bbox": [356.5, 348.0, 386.0, 360.5],
            "math_core_bbox": [357.0, 348.0, 381.5, 360.5],
            "expected_outcome": "reconstruct",
            "reference_typst": "g_0 = 2",
            "adjacent_unit": None,
            "adjacent_prose": "the bare value g_0 = 2. Using the data",
            "unit_belongs_to": "none",
            "notes": "Inline equation g_0 = 2. ending a sentence with period immediately attached.",
        },
        {
            "item_id": "holdout13_nat10053_p03_03",
            "doc_id": "holdout13_nature_10053",
            "page_number": 3,
            "target_category": "unit_boundary_target",
            "source_bbox": [216.5, 549.8, 252.0, 559.5],
            "math_core_bbox": [217.0, 549.8, 240.0, 559.5],
            "expected_outcome": "unsupported_or_ambiguous",
            "reference_typst": None,
            "adjacent_unit": "nm",
            "adjacent_prose": None,
            "unit_belongs_to": "expression",
            "notes": "Figure label a = 7.2 nm; must not accept a = 7.2 n m.",
        },
        {
            "item_id": "holdout13_nat10053_p03_04",
            "doc_id": "holdout13_nature_10053",
            "page_number": 3,
            "target_category": "prose_control",
            "source_bbox": [305.5, 175.8, 563.5, 187.5],
            "math_core_bbox": None,
            "expected_outcome": "zero_accepted_regions",
            "reference_typst": None,
            "adjacent_unit": None,
            "adjacent_prose": "We attribute the different behaviours of the devices to the weaker",
            "unit_belongs_to": "none",
            "notes": "Pure English prose negative control.",
        },
        {
            "item_id": "holdout13_nat10053_p04_01",
            "doc_id": "holdout13_nature_10053",
            "page_number": 4,
            "target_category": "unit_boundary_target",
            "source_bbox": [513.5, 595.0, 546.5, 606.8],
            "math_core_bbox": [514.0, 595.0, 535.5, 606.8],
            "expected_outcome": "reconstruct_or_fail_closed",
            "reference_typst": "T < 2",
            "adjacent_unit": "K",
            "adjacent_prose": "at a lower T < 2 K. Simi-",
            "unit_belongs_to": "ambiguous",
            "notes": "Inline T < 2 K. in prose: either cleanly exclude external K to emit T < 2 OR fail closed safely, never emit false multiplication T < 2 K.",
        },
        {
            "item_id": "holdout13_nat09920_p03_01",
            "doc_id": "holdout13_nature_09920",
            "page_number": 3,
            "target_category": "math_target",
            "source_bbox": [462.5, 142.5, 480.0, 151.0],
            "math_core_bbox": [463.0, 142.5, 479.5, 151.0],
            "expected_outcome": "reconstruct",
            "reference_typst": "abs(y) < 1",
            "adjacent_unit": None,
            "adjacent_prose": None,
            "unit_belongs_to": "none",
            "notes": "Plot label inequality |y| < 1 with no unit.",
        },
        {
            "item_id": "holdout13_nat09920_p03_02",
            "doc_id": "holdout13_nature_09920",
            "page_number": 3,
            "target_category": "prose_control",
            "source_bbox": [39.0, 100.8, 297.0, 112.2],
            "math_core_bbox": None,
            "expected_outcome": "zero_accepted_regions",
            "reference_typst": None,
            "adjacent_unit": "cm",
            "adjacent_prose": "Only events with a primary vertex within 60 cm from the centre of the",
            "unit_belongs_to": "external_prose",
            "notes": "Prose-with-unit negative control (within 60 cm) without equation.",
        },
        {
            "item_id": "holdout13_pnas_p09_01",
            "doc_id": "holdout13_pnas_block",
            "page_number": 9,
            "target_category": "math_target",
            "source_bbox": [350.0, 422.2, 383.5, 430.8],
            "math_core_bbox": [354.5, 422.2, 382.5, 430.8],
            "expected_outcome": "reconstruct_or_fail_closed",
            "reference_typst": "P < 0.05",
            "adjacent_unit": None,
            "adjacent_prose": "correction and *P < 0.05 after correction.",
            "unit_belongs_to": "none",
            "notes": "Inline statistical inequality *P < 0.05 surrounded by English prose with leading footnote asterisk.",
        },
    ]

    doc_path_map = {d["doc_id"]: Path(d["local_path"]) for d in docs}
    for it in items:
        item_id = it["item_id"]
        crop_path = crops_dir / f"{item_id}.png"
        render_crop_png(
            doc_path_map[it["doc_id"]],
            int(it["page_number"]),
            tuple(it["source_bbox"]),
            crop_path,
            pad=6.0,
        )
        it["source_crop_path"] = str(crop_path)

    manifest_path = STAGE13_HOLDOUT_DIR / "holdout_manifest.json"
    gt_path = STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json"
    manifest_path.write_text(
        json.dumps({"stage": "stage13_holdout", "documents": docs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    gt_path.write_text(
        json.dumps({"stage": "stage13_holdout", "items": items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    frozen_paths = [manifest_path, gt_path] + [Path(it["source_crop_path"]) for it in items]
    frozen_hashes = collect_hashes(frozen_paths)
    build_stage13_integrity_manifest(stage13_holdout_hashes=frozen_hashes)
    print(json.dumps({"crops": len(items), "frozen_holdout_files": len(frozen_hashes)}, indent=2))


if __name__ == "__main__":
    main()

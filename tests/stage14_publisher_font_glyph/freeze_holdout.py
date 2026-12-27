"""Stage 14 Phase 2: freeze the independent Stage 14 publisher-font holdout BEFORE PoC edits."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pymupdf as fitz

from tests.stage10_reliability.harness import render_crop_png, sha256_file
from tests.stage14_publisher_font_glyph.harness import (
    STAGE14_HOLDOUT_DIR,
    write_json_exclusive,
    write_text_exclusive,
)

DOC_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout14_fphy_2018",
        "title": "Frontiers in Physics 2018 (fphy-06-00025 — MinionPro & MTSY)",
        "local_path": "/sdcard/Download/fphy-06-00025.pdf",
        "selected_pages": [
            {"page_number": 3, "reason": "MinionPro-It variables with MinionPro-Regular sub/superscripts and prose controls"},
            {"page_number": 5, "reason": "MTSY math asterisk scientific notation in inline prose"},
        ],
    },
    {
        "doc_id": "holdout14_pccp_tunnelling",
        "title": "RSC PCCP Tunnelling (AdvOT / AdvOT.I / AdvPi2 / AdvOTf9433e2d)",
        "local_path": "/sdcard/Download/PCCP_tunnelling_final.pdf",
        "selected_pages": [
            {"page_number": 3, "reason": "AdvOT.I italic variables + AdvPi2 unmapped kappa symbol equation"},
            {"page_number": 4, "reason": "AdvOTf9433e2d dagger footnote marker"},
            {"page_number": 6, "reason": "AdvOTd168d80a.I italic z with explicit prose space before variable"},
        ],
    },
    {
        "doc_id": "holdout14_kumar_jbuildeng",
        "title": "Kumar et al. JBuildEng 2025 (CharisSIL / STIX / TeX_CM)",
        "local_path": "/sdcard/Download/Kumar-MyShakeSHM-SF-JBuildEng-2025.pdf",
        "selected_pages": [
            {"page_number": 1, "reason": "Leading asterisk footnote marker (* Corresponding author.)"},
            {"page_number": 3, "reason": "Mixed STIX/CharisSIL/TeX_CM equation and inline damping expression"},
            {"page_number": 4, "reason": "CharisSIL-BoldItalic f with CharisSIL-Bold 0 subscript + prose control"},
        ],
    },
    {
        "doc_id": "holdout14_arxiv_2310",
        "title": "arXiv 2310.08560v2 (CMSY6 leading asterisk + prose controls)",
        "local_path": "/sdcard/Download/2310.08560v2.pdf",
        "selected_pages": [
            {"page_number": 4, "reason": "Leading CMSY6 footnote asterisk before bold table header (∗Messages) and prose control"},
        ],
    },
    {
        "doc_id": "holdout14_main_tex",
        "title": "main.pdf (CMSY10 / CMMI10 / NimbusRomNo9L valid math asterisk)",
        "local_path": "/sdcard/Download/main.pdf",
        "selected_pages": [
            {"page_number": 29, "reason": "Valid CMSY10 math multiplication asterisk in inline/display equations"},
        ],
    },
)

RAW_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "item_id": "holdout14_fphy_p03_01",
        "doc_id": "holdout14_fphy_2018",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "numeric_subscript_adjacent_variable",
        "target_category": "math_target",
        "source_bbox": [362.0, 678.0, 405.5, 694.0],
        "math_core_bbox": [394.0, 678.5, 403.0, 693.5],
        "expected_outcome": "reconstruct_or_fail_closed",
        "reference_typst": "q_i^2",
        "adjacent_unit": None,
        "adjacent_prose": "of the partial charge, q_i^2 ,",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "MinionPro-It variable q with numeric superscript 2 and italic subscript i preceded by comma+space after prose.",
    },
    {
        "item_id": "holdout14_fphy_p03_02",
        "doc_id": "holdout14_fphy_2018",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "numeric_subscript_adjacent_variable",
        "target_category": "math_target",
        "source_bbox": [470.0, 667.0, 527.0, 694.0],
        "math_core_bbox": [518.0, 667.0, 526.5, 693.5],
        "expected_outcome": "reconstruct_or_fail_closed",
        "reference_typst": "x_i^2",
        "adjacent_unit": None,
        "adjacent_prose": "coordinate, x_i^2 .",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "MinionPro-It variable x with numeric superscript 2 preceded by explicit space after prose word coordinate.",
    },
    {
        "item_id": "holdout14_fphy_p05_01",
        "doc_id": "holdout14_fphy_2018",
        "page_number": 5,
        "tier": "independent_holdout",
        "pattern_group": "valid_asterisk_operator",
        "target_category": "math_target",
        "source_bbox": [413.0, 403.5, 467.5, 416.5],
        "math_core_bbox": [424.5, 403.5, 465.0, 416.0],
        "expected_outcome": "reconstruct",
        "reference_typst": "7.62 * 10^6",
        "adjacent_unit": None,
        "adjacent_prose": "ranged from 0.109 to 7.62 ∗ 10^6; the",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Valid MTSY mathematical asterisk operator in scientific notation embedded in MinionPro-Regular prose.",
    },
    {
        "item_id": "holdout14_fphy_p05_02",
        "doc_id": "holdout14_fphy_2018",
        "page_number": 5,
        "tier": "independent_holdout",
        "pattern_group": "valid_asterisk_operator",
        "target_category": "math_target",
        "source_bbox": [345.0, 437.5, 395.0, 450.5],
        "math_core_bbox": [349.5, 437.5, 394.0, 450.5],
        "expected_outcome": "reconstruct",
        "reference_typst": "5.9 * 10^(-23)",
        "adjacent_unit": None,
        "adjacent_prose": "found to be 5.9 ∗ 10^-23. In brief",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Valid MTSY mathematical asterisk with signed negative exponent followed by sentence period.",
    },
    {
        "item_id": "holdout14_fphy_p03_03",
        "doc_id": "holdout14_fphy_2018",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "prose_control",
        "target_category": "prose_control",
        "source_bbox": [316.0, 428.0, 550.5, 439.0],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "Within the context of Turin’s theory the odorant binding",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Pure MinionPro-Regular English prose negative control.",
    },
    {
        "item_id": "holdout14_pccp_p03_01",
        "doc_id": "holdout14_pccp_tunnelling",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "numeric_subscript_adjacent_variable",
        "target_category": "math_target",
        "source_bbox": [180.0, 235.5, 217.5, 244.8],
        "math_core_bbox": [205.5, 235.8, 214.0, 244.5],
        "expected_outcome": "reconstruct_or_fail_closed",
        "reference_typst": "V_0",
        "adjacent_unit": None,
        "adjacent_prose": "barrier height (V_0).",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "RSC AdvOT.I italic V with AdvOT numeric subscript 0 in caption prose (flags=4 on .I font, same family as PNAS Failure B).",
    },
    {
        "item_id": "holdout14_pccp_p03_02",
        "doc_id": "holdout14_pccp_tunnelling",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "insufficient_evidence",
        "target_category": "math_target",
        "source_bbox": [135.0, 533.0, 199.5, 544.0],
        "math_core_bbox": [135.0, 533.0, 199.5, 544.0],
        "expected_outcome": "unsupported_or_ambiguous",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "kappa = 1 + k_tun / k_TST",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Insufficient glyph metadata: visually Greek kappa is encoded in AdvPi2 as raw character 'k' without Unicode ToUnicode mapping; must fail closed rather than mis-emit Latin 'k'.",
    },
    {
        "item_id": "holdout14_pccp_p04_01",
        "doc_id": "holdout14_pccp_tunnelling",
        "page_number": 4,
        "tier": "independent_holdout",
        "pattern_group": "footnote_marker",
        "target_category": "prose_control",
        "source_bbox": [303.0, 678.5, 552.8, 686.8],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "† Note that these KIEs were not reported at the enzymes’ optimal temperatures,",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Leading dagger footnote marker (†) in AdvOTf9433e2d before prose note.",
    },
    {
        "item_id": "holdout14_pccp_p06_01",
        "doc_id": "holdout14_pccp_tunnelling",
        "page_number": 6,
        "tier": "independent_holdout",
        "pattern_group": "other_italic_boundary",
        "target_category": "math_target",
        "source_bbox": [240.0, 307.5, 292.2, 315.5],
        "math_core_bbox": [279.5, 307.5, 292.2, 315.5],
        "expected_outcome": "unsupported_or_ambiguous",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "with the reaction coordinate z =",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Line-wrapped incomplete inline equation ('coordinate z =') with AdvOTd168d80a.I italic z following explicit space after 'coordinate'; must not swallow 'coordinatez' or accept dangling '='.",
    },
    {
        "item_id": "holdout14_kumar_p01_01",
        "doc_id": "holdout14_kumar_jbuildeng",
        "page_number": 1,
        "tier": "independent_holdout",
        "pattern_group": "footnote_marker",
        "target_category": "prose_control",
        "source_bbox": [43.8, 612.0, 123.5, 624.5],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "* Corresponding author.",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Leading prose asterisk footnote marker (* Corresponding author.) in CharisSIL.",
    },
    {
        "item_id": "holdout14_kumar_p03_01",
        "doc_id": "holdout14_kumar_jbuildeng",
        "page_number": 3,
        "tier": "independent_holdout",
        "pattern_group": "other_italic_boundary",
        "target_category": "math_target",
        "source_bbox": [350.0, 290.0, 442.0, 308.0],
        "math_core_bbox": [398.0, 293.0, 441.8, 307.8],
        "expected_outcome": "reconstruct_or_fail_closed",
        "reference_typst": "zeta = (Delta omega) / (2 omega_n)",
        "adjacent_unit": None,
        "adjacent_prose": "using the relationship ζ = Δω/2ω_n,",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Cross-publisher mixed fonts (STIX-Italic, TeX_CM_Maths_Symbols, STIX-Regular, CharisSIL, CharisSIL-Italic) inline after English word relationship.",
    },
    {
        "item_id": "holdout14_kumar_p04_01",
        "doc_id": "holdout14_kumar_jbuildeng",
        "page_number": 4,
        "tier": "independent_holdout",
        "pattern_group": "numeric_subscript_adjacent_variable",
        "target_category": "math_target",
        "source_bbox": [299.0, 394.2, 370.5, 409.0],
        "math_core_bbox": [341.5, 394.5, 369.5, 408.8],
        "expected_outcome": "reconstruct_or_fail_closed",
        "reference_typst": "f_(0 X) , f_(0 Y)",
        "adjacent_unit": None,
        "adjacent_prose": "(denoted as f_0X, f_0Y for",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "CharisSIL-BoldItalic variable f followed by CharisSIL-Bold 0 subscript and CharisSIL-BoldItalic X/Y after prose words.",
    },
    {
        "item_id": "holdout14_kumar_p04_02",
        "doc_id": "holdout14_kumar_jbuildeng",
        "page_number": 4,
        "tier": "independent_holdout",
        "pattern_group": "prose_control",
        "target_category": "prose_control",
        "source_bbox": [50.5, 321.0, 507.8, 334.6],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "Smartphones such as the Google Pixel, Samsung Galaxy, and Motorola Razr were arbitrarily positioned on various floors within",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Pure CharisSIL English prose negative control with proper nouns.",
    },
    {
        "item_id": "holdout14_2310_p04_01",
        "doc_id": "holdout14_arxiv_2310",
        "page_number": 4,
        "tier": "independent_holdout",
        "pattern_group": "footnote_marker",
        "target_category": "prose_control",
        "source_bbox": [239.5, 146.5, 281.0, 158.0],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "∗Messages (table column header footnote marker)",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Leading math-font CMSY6 asterisk footnote marker attached to bold prose header Messages.",
    },
    {
        "item_id": "holdout14_2310_p04_02",
        "doc_id": "holdout14_arxiv_2310",
        "page_number": 4,
        "tier": "independent_holdout",
        "pattern_group": "prose_control",
        "target_category": "prose_control",
        "source_bbox": [307.0, 545.0, 476.5, 555.5],
        "math_core_bbox": None,
        "expected_outcome": "zero_accepted_regions",
        "reference_typst": None,
        "adjacent_unit": None,
        "adjacent_prose": "3.1. MemGPT for conversational agents",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Section heading prose negative control.",
    },
    {
        "item_id": "holdout14_main_p29_01",
        "doc_id": "holdout14_main_tex",
        "page_number": 29,
        "tier": "independent_holdout",
        "pattern_group": "valid_asterisk_operator",
        "target_category": "math_target",
        "source_bbox": [130.5, 188.5, 229.0, 200.2],
        "math_core_bbox": [130.5, 188.5, 226.5, 200.0],
        "expected_outcome": "reconstruct",
        "reference_typst": "M F = E F * upright(\"rot\")_z (d e c)",
        "adjacent_unit": None,
        "adjacent_prose": "MF = EF ∗ rot_z(dec),",
        "unit_belongs_to": "none",
        "reason_for_inclusion": "Valid interior CMSY10 binary asterisk multiplication operator in TeX equation that must remain preserved.",
    },
)


def main() -> None:
    STAGE14_HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    crops_dir = STAGE14_HOLDOUT_DIR / "source_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    docs_manifest: list[dict[str, Any]] = []
    pdf_hashes: dict[str, str] = {}
    for spec in DOC_SPECS:
        p = Path(spec["local_path"])
        assert p.exists(), f"Missing PDF: {p}"
        h = sha256_file(p)
        pdf_hashes[str(p)] = h
        with fitz.open(str(p)) as doc:
            pcount = len(doc)
        docs_manifest.append(
            {
                "doc_id": spec["doc_id"],
                "title": spec["title"],
                "local_path": spec["local_path"],
                "sha256": h,
                "page_count": pcount,
                "selected_pages": spec["selected_pages"],
            }
        )

    doc_map = {d["doc_id"]: Path(d["local_path"]) for d in DOC_SPECS}
    items_out: list[dict[str, Any]] = []
    frozen_files: dict[str, str] = {}
    for raw in RAW_ITEMS:
        crop_path = crops_dir / f"{raw['item_id']}.png"
        if crop_path.exists():
            raise FileExistsError(f"Crop already exists: {crop_path}")
        render_crop_png(
            doc_map[raw["doc_id"]],
            int(raw["page_number"]),
            tuple(raw["source_bbox"]),
            crop_path,
            pad=4.0,
            dpi=220,
        )
        frozen_files[str(crop_path)] = sha256_file(crop_path)
        item = dict(raw)
        item["source_crop_path"] = str(crop_path)
        items_out.append(item)

    man_path = STAGE14_HOLDOUT_DIR / "holdout_manifest.json"
    gt_path = STAGE14_HOLDOUT_DIR / "holdout_ground_truth.json"
    write_json_exclusive(man_path, {"stage": "stage14_holdout", "documents": docs_manifest})
    write_json_exclusive(gt_path, {"stage": "stage14_holdout", "items": items_out})
    frozen_files[str(man_path)] = sha256_file(man_path)
    frozen_files[str(gt_path)] = sha256_file(gt_path)

    diag_reg = {
        "stage": "stage14_diagnostic_regression_references",
        "note": "Stage 13 holdout failures referenced here solely as diagnostic regression cases, NOT independent Stage 14 holdout evidence.",
        "source_manifest": "workspace/reports/stage13_semantic_boundary/holdout_stage13/holdout_manifest.json",
        "source_ground_truth": "workspace/reports/stage13_semantic_boundary/holdout_stage13/holdout_ground_truth.json",
        "items": [
            {
                "item_id": "holdout13_nat10053_p03_02",
                "tier": "diagnostic_regression",
                "pattern_group": "failure_a_pattern",
                "reference_typst": "g_0 = 2",
                "stage13_actual": "0 = 2",
            },
            {
                "item_id": "holdout13_pnas_p09_01",
                "tier": "diagnostic_regression",
                "pattern_group": "failure_b_pattern",
                "reference_typst": "P < 0.05",
                "stage13_actual": 'italic("*") P < 0.05',
            },
        ],
    }
    diag_path = STAGE14_HOLDOUT_DIR / "diagnostic_regression_cases.json"
    write_json_exclusive(diag_path, diag_reg)
    frozen_files[str(diag_path)] = sha256_file(diag_path)

    freeze_meta = {
        "stage": "stage14_holdout_freeze",
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "item_count": len(items_out),
        "document_count": len(docs_manifest),
        "pdf_sha256": pdf_hashes,
        "holdout_files_sha256": dict(sorted(frozen_files.items())),
    }
    freeze_json_path = STAGE14_HOLDOUT_DIR / "holdout_freeze.json"
    write_json_exclusive(freeze_json_path, freeze_meta)

    sha_lines = [f"{h}  {p}" for p, h in sorted(frozen_files.items())]
    write_text_exclusive(STAGE14_HOLDOUT_DIR / "holdout_freeze.sha256", "\n".join(sha_lines) + "\n")
    print(f"Froze {len(items_out)} independent holdout items across {len(docs_manifest)} PDFs + 2 diagnostic refs.")


if __name__ == "__main__":
    main()

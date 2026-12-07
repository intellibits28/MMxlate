#!/usr/bin/env python3
"""Validate translated DocumentIR (SQLite) and generated output PDF.

Supports both Full-Book and Chapter-scoped (`--chapter <selector>`) validation.
Integrates all 4 QA modules:
  1. qa.completeness  — block coverage, Myanmar Unicode, Zawgyi, OCR, ordering
  2. qa.terminology   — glossary adherence, cross-chapter consistency, language drift
  3. qa.structure     — numbers, equations, units, citations, tables, figure refs, headings
  4. qa.rendering     — PyMuPDF, qpdf, pdffonts, images, TOC, bbox overflow/clipping

Updates SQLite chapter verification (`mark_chapter_verified`) and `qa_reports`,
writes structured JSON and Markdown QA reports under workspace/reports/, and
exits non-zero on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.ir import StateStore, compute_sha256  # noqa: E402
from engine.notes import summarize_translation_notes  # noqa: E402
from qa.completeness import check_completeness, validate_translation_notes  # noqa: E402
from qa.rendering import check_epub_rendering, check_rendering  # noqa: E402

DEFAULT_GLOSSARY_PATH = PROJECT_ROOT / "config" / "glossary.json"


def _extract_ocr_dependent_pages(doc: Any) -> list[int]:
    meta = getattr(doc, "metadata", None) or {}
    if not isinstance(meta, dict):
        return []
    for key in ("ocr_dependent_pages", "ocr_pages", "scanned_pages"):
        val = meta.get(key)
        if isinstance(val, list):
            return [int(x) for x in val if isinstance(x, (int, str)) and str(x).isdigit()]
    return []


def _find_unresolved_terms_path(
    doc_id: str,
    json_path: Path,
    db_path: Path,
) -> Path | None:
    """Auto-discover <doc_id>_unresolved_terms.json across likely report directories."""
    candidates = [
        json_path.parent / f"{doc_id}_unresolved_terms.json",
        db_path.parent.parent / "reports" / f"{doc_id}_unresolved_terms.json",
        PROJECT_ROOT / "workspace" / "reports" / f"{doc_id}_unresolved_terms.json",
    ]
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.exists() and path.is_file():
            return path
    return None


def _load_unresolved_terms(terms_path: Path | None) -> list[dict[str, Any]]:
    if terms_path is None or not terms_path.exists():
        return []
    try:
        data = json.loads(terms_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("unresolved_terms"), list):
            return data["unresolved_terms"]
    except (OSError, json.JSONDecodeError):
        return []
    return []


def _extract_module_issues(module_name: str, result: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Normalize issues from a QA module dict into a flat list with `module` tags."""
    if not isinstance(result, dict):
        return []
    raw_items: list[dict[str, Any]] = []
    if isinstance(result.get("errors"), list) or isinstance(result.get("warnings"), list):
        for item in result.get("errors") or []:
            if isinstance(item, dict):
                raw_items.append({"severity": "error", **item})
        for item in result.get("warnings") or []:
            if isinstance(item, dict):
                raw_items.append({"severity": "warning", **item})
    elif isinstance(result.get("issues"), list):
        for item in result.get("issues") or []:
            if isinstance(item, dict):
                raw_items.append(dict(item))
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        entry = dict(item)
        entry.setdefault("severity", "warning")
        entry.setdefault("code", f"{module_name}_issue")
        entry.setdefault("message", "")
        entry["module"] = module_name
        normalized.append(entry)
    return normalized


def _count_list_or_int(val: Any) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, (list, tuple, set, dict)):
        return len(val)
    return 0


def _run_terminology_qa(
    doc: Any,
    *,
    glossary_path: Path | None,
    override_glossary_path: Path | None,
    unresolved_terms_path: Path | None,
    chapter_id: str | None,
    output_pdf_path: Path | None = None,
) -> dict[str, Any]:
    try:
        from qa.terminology import check_terminology
    except ImportError:
        return {
            "status": "warning",
            "available": False,
            "glossary_version": None,
            "terms_checked": 0,
            "glossary_matches": 0,
            "glossary_violations": [],
            "consistency_warnings": [],
            "language_drift_issues": [],
            "unresolved_terms": _load_unresolved_terms(unresolved_terms_path),
            "issues": [
                {
                    "severity": "warning",
                    "code": "terminology_module_unavailable",
                    "message": "qa.terminology module is not installed; terminology QA skipped.",
                }
            ],
        }

    g_path = glossary_path if (glossary_path and glossary_path.exists()) else None
    o_path = override_glossary_path if (override_glossary_path and override_glossary_path.exists()) else None
    result = check_terminology(
        doc,
        glossary_path=str(g_path) if g_path else None,
        override_glossary_path=str(o_path) if o_path else None,
        unresolved_terms_path=str(unresolved_terms_path) if unresolved_terms_path else None,
        chapter_id=chapter_id,
        output_pdf_path=output_pdf_path,
    )
    if hasattr(result, "to_dict"):
        result = result.to_dict()
    if not isinstance(result, dict):
        result = {"status": "failed", "issues": [{"severity": "error", "code": "terminology_invalid_result", "message": "qa.terminology returned non-dict result."}]}
    result.setdefault("available", True)
    return result


def _run_structure_qa(
    doc: Any,
    *,
    chapter_id: str | None,
    translation_notes: list[dict[str, Any]] | None = None,
    output_pdf_path: Path | None = None,
) -> dict[str, Any]:
    try:
        from qa.structure import check_structure
    except ImportError:
        return {
            "status": "warning",
            "available": False,
            "numbers_checked": 0,
            "numeric_mismatches": [],
            "equations_checked": 0,
            "equation_issues": [],
            "units_checked": 0,
            "unit_mismatches": [],
            "citations_checked": 0,
            "citation_mismatches": [],
            "tables_checked": 0,
            "table_issues": [],
            "figure_refs_checked": 0,
            "figure_ref_issues": [],
            "heading_hierarchy_issues": [],
            "issues": [
                {
                    "severity": "warning",
                    "code": "structure_module_unavailable",
                    "message": "qa.structure module is not installed; structural QA skipped.",
                }
            ],
        }

    result = check_structure(
        doc,
        chapter_id=chapter_id,
        translation_notes=translation_notes,
        output_pdf_path=output_pdf_path,
    )
    if hasattr(result, "to_dict"):
        result = result.to_dict()
    if not isinstance(result, dict):
        result = {"status": "failed", "issues": [{"severity": "error", "code": "structure_invalid_result", "message": "qa.structure returned non-dict result."}]}
    result.setdefault("available", True)
    return result


def _build_glossary_summary(
    term_dict: dict[str, Any],
    glossary_path: Path | None,
    override_glossary_path: Path | None,
) -> dict[str, Any]:
    return {
        "status": term_dict.get("status", "warning"),
        "glossary_version": term_dict.get("glossary_version"),
        "glossary_path": str(glossary_path) if glossary_path else None,
        "override_glossary_path": str(override_glossary_path) if override_glossary_path else None,
        "terms_checked": int(term_dict.get("terms_checked") or 0),
        "glossary_matches": int(term_dict.get("glossary_matches") or 0),
        "glossary_violations_count": _count_list_or_int(term_dict.get("glossary_violations")),
        "consistency_warnings_count": _count_list_or_int(term_dict.get("consistency_warnings")),
        "language_drift_count": _count_list_or_int(term_dict.get("language_drift_issues")),
        "unresolved_terms_count": _count_list_or_int(term_dict.get("unresolved_terms")),
    }


def _build_technical_structure_summary(struct_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": struct_dict.get("status", "warning"),
        "numbers_checked": int(struct_dict.get("numbers_checked") or 0),
        "numeric_mismatches_count": _count_list_or_int(struct_dict.get("numeric_mismatches")),
        "equations_checked": int(struct_dict.get("equations_checked") or 0),
        "equation_issues_count": _count_list_or_int(struct_dict.get("equation_issues")),
        "units_checked": int(struct_dict.get("units_checked") or 0),
        "unit_mismatches_count": _count_list_or_int(struct_dict.get("unit_mismatches")),
        "citations_checked": int(struct_dict.get("citations_checked") or 0),
        "citation_mismatches_count": _count_list_or_int(struct_dict.get("citation_mismatches")),
        "tables_checked": int(struct_dict.get("tables_checked") or 0),
        "table_issues_count": _count_list_or_int(struct_dict.get("table_issues")),
        "figure_refs_checked": int(struct_dict.get("figure_refs_checked") or 0),
        "figure_ref_issues_count": _count_list_or_int(struct_dict.get("figure_ref_issues")),
        "heading_hierarchy_issues_count": _count_list_or_int(struct_dict.get("heading_hierarchy_issues")),
    }


def _build_rendering_summary(rend_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    if rend_dict is None:
        return None
    return {
        "status": rend_dict.get("status", "warning"),
        "page_count": int(rend_dict.get("page_count") or 0),
        "file_size_bytes": int(rend_dict.get("file_size_bytes") or 0),
        "qpdf_returncode": (rend_dict.get("qpdf_check") or {}).get("returncode"),
        "myanmar_fonts_found": list(rend_dict.get("myanmar_fonts_found") or []),
        "output_image_placements": int(rend_dict.get("output_image_placements") or 0),
        "output_unique_images": int(rend_dict.get("output_unique_images") or 0),
        "expected_image_blocks": int(rend_dict.get("expected_image_blocks") or 0),
        "toc_entry_count": int(rend_dict.get("toc_entry_count") or 0),
        "expected_headings": int(rend_dict.get("expected_headings") or 0),
        "empty_pages": list(rend_dict.get("empty_pages") or []),
        "replacement_char_pages": list(rend_dict.get("replacement_char_pages") or []),
        "overflow_pages": list(rend_dict.get("overflow_pages") or []),
        "clipped_elements_count": len(rend_dict.get("clipped_elements") or []),
        "leaked_token_pages": list(rend_dict.get("leaked_token_pages") or []),
        "bullet_numbered_list_pages": list(rend_dict.get("bullet_numbered_list_pages") or []),
        "cover_title_ok": rend_dict.get("cover_title_ok"),
    }


def _resolve_report_paths(
    report_out: str | None,
    doc_id: str,
    chapter_id: str | None = None,
) -> tuple[Path, Path, Path]:
    """Return (json_path, md_path, qa_pages_dir)."""
    suffix_tag = f"_{chapter_id}" if chapter_id else ""
    default_reports_dir = PROJECT_ROOT / "workspace" / "reports"
    if not report_out:
        default_reports_dir.mkdir(parents=True, exist_ok=True)
        return (
            default_reports_dir / f"{doc_id}{suffix_tag}_qa_report.json",
            default_reports_dir / f"{doc_id}{suffix_tag}_qa_report.md",
            default_reports_dir / f"{doc_id}{suffix_tag}_qa_pages",
        )

    out = Path(report_out)
    if out.exists() and out.is_dir():
        out.mkdir(parents=True, exist_ok=True)
        return (
            out / f"{doc_id}{suffix_tag}_qa_report.json",
            out / f"{doc_id}{suffix_tag}_qa_report.md",
            out / f"{doc_id}{suffix_tag}_qa_pages",
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        json_path = out
        md_path = out.with_suffix(".md")
    elif out.suffix.lower() == ".md":
        md_path = out
        json_path = out.with_suffix(".json")
    else:
        json_path = out.with_suffix(".json")
        md_path = out.with_suffix(".md")

    qa_pages_dir = out.parent / f"{doc_id}{suffix_tag}_qa_pages"
    return json_path, md_path, qa_pages_dir


def _check_source_integrity(doc: Any) -> dict[str, Any]:
    source_path = getattr(doc, "source_path", "") or ""
    expected = getattr(doc, "source_sha256", "") or ""
    if not source_path:
        return {
            "source_path": "",
            "expected_sha256": expected,
            "actual_sha256": None,
            "exists": False,
            "unchanged": None,
        }
    src = Path(source_path)
    if not src.exists():
        return {
            "source_path": str(src),
            "expected_sha256": expected,
            "actual_sha256": None,
            "exists": False,
            "unchanged": None,
        }
    actual = compute_sha256(src)
    return {
        "source_path": str(src),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "exists": True,
        "unchanged": (actual == expected) if expected else True,
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    comp = report.get("completeness", {})
    rend = report.get("rendering")
    glos = report.get("glossary_summary") or {}
    tech = report.get("technical_structure_summary") or {}
    src_chk = report.get("source_integrity", {})
    lines = [
        f"# QA Validation Report: `{report['doc_id']}`",
        "",
        f"- **Scope:** `{report['scope']}`"
        + (f" (chapter `{report['chapter_id']}`)" if report.get("chapter_id") else ""),
        f"- **Validation Status:** `{report['validation_status'].upper()}`",
        f"- **Full Completion:** `{report['full_completion']}`",
        f"- **Timestamp (UTC):** `{report['timestamp']}`",
        f"- **Source File:** `{report['source_path']}` (`{report.get('source_format', 'pdf')}`)",
        f"- **PDF Classification:** `{report.get('pdf_classification')}`",
        f"- **Source SHA-256 Unchanged:** `{src_chk.get('unchanged')}`",
        f"- **Output File Location:** `{report['output_file_location'] or 'N/A'}`",
        f"- **SQLite DB:** `{report['db_path']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Chapters (in scope) | {report['total_chapters']} |",
        f"| Completed Chapters | {report['completed_chapters']} |",
        f"| Total Blocks | {report['total_blocks']} |",
        f"| Completed Blocks (translated + skipped) | {report['completed_blocks']} |",
        f"| Translated Blocks | {comp.get('translated_blocks', 0)} |",
        f"| Skipped Blocks | {comp.get('skipped_blocks', 0)} |",
        f"| Failed Blocks | {report['failed_blocks']} |",
        f"| Pending / In-Progress Blocks | {comp.get('pending_blocks', 0) + comp.get('in_progress_blocks', 0)} |",
        f"| Needs Review Blocks | {comp.get('needs_review_blocks', 0)} |",
        f"| Myanmar Unicode Blocks | {comp.get('myanmar_unicode_blocks', 0)} |",
        f"| Zawgyi Contaminated Blocks | {comp.get('zawgyi_contaminated_blocks', 0)} |",
        f"| Inline Math Tokens Checked (`[[IMATH_NNN]]`) | {comp.get('inline_math_tokens_checked', 0)} |",
        f"| Typst Native Display Equations (`math_mode=typst`) | {comp.get('typst_equation_blocks', 0)} |",
        f"| OCR-Dependent Pages | {len(report['ocr_dependent_pages'])} |",
        f"| OCR Pages Processed | {len(report.get('ocr_pages_processed') or [])} |",
        f"| OCR Pages Unprocessed | {len(report.get('ocr_pages_unprocessed') or [])} |",
        f"| Manual Review Items | {len(report.get('manual_review_items') or [])} |",
        "",
    ]

    if report.get("chapters_verified"):
        lines.append("## Chapter Verification Status")
        lines.append("")
        lines.append("| Chapter | Status |")
        lines.append("| --- | --- |")
        for cid, vstat in report["chapters_verified"].items():
            lines.append(f"| `{cid}` | `{vstat}` |")
        lines.append("")

    if glos:
        lines.extend(
            [
                "## Glossary & Terminology QA",
                "",
                "| Check | Result |",
                "| --- | ---: |",
                f"| Terminology Status | `{glos.get('status', 'N/A')}` |",
                f"| Glossary Version | `{glos.get('glossary_version') or 'N/A'}` |",
                f"| Terms Checked | {glos.get('terms_checked', 0)} |",
                f"| Glossary Matches | {glos.get('glossary_matches', 0)} |",
                f"| Glossary Violations | {glos.get('glossary_violations_count', 0)} |",
                f"| Consistency Warnings | {glos.get('consistency_warnings_count', 0)} |",
                f"| Language Drift Issues | {glos.get('language_drift_count', 0)} |",
                f"| Unresolved Terms | {glos.get('unresolved_terms_count', 0)} |",
                "",
            ]
        )

    if tech:
        lines.extend(
            [
                "## Technical & Structural QA",
                "",
                "| Check | Result |",
                "| --- | ---: |",
                f"| Structure Status | `{tech.get('status', 'N/A')}` |",
                f"| Numbers Checked / Mismatches | {tech.get('numbers_checked', 0)} / {tech.get('numeric_mismatches_count', 0)} |",
                f"| Equations Checked / Issues | {tech.get('equations_checked', 0)} / {tech.get('equation_issues_count', 0)} |",
                f"| Units Checked / Mismatches | {tech.get('units_checked', 0)} / {tech.get('unit_mismatches_count', 0)} |",
                f"| Citations Checked / Mismatches | {tech.get('citations_checked', 0)} / {tech.get('citation_mismatches_count', 0)} |",
                f"| Tables Checked / Issues | {tech.get('tables_checked', 0)} / {tech.get('table_issues_count', 0)} |",
                f"| Figure Refs Checked / Issues | {tech.get('figure_refs_checked', 0)} / {tech.get('figure_ref_issues_count', 0)} |",
                f"| Heading Hierarchy Issues | {tech.get('heading_hierarchy_issues_count', 0)} |",
                "",
            ]
        )

    ocr_conf = report.get("ocr_confidence_summary") or {}
    if report["ocr_dependent_pages"] or ocr_conf.get("ocr_block_count"):
        lines.extend(
            [
                "## OCR & Scanned-Page Summary",
                "",
                f"- **OCR-Dependent Pages:** {report['ocr_dependent_pages'] or 'None'}",
                f"- **OCR Pages Processed:** {report.get('ocr_pages_processed') or 'None'}",
                f"- **OCR Pages Unprocessed:** {report.get('ocr_pages_unprocessed') or 'None'}",
                f"- **OCR Blocks Extracted:** {ocr_conf.get('ocr_block_count', 0)}",
                f"- **Mean OCR Confidence:** {ocr_conf.get('mean') if ocr_conf.get('mean') is not None else 'N/A'}",
                f"- **Min OCR Confidence:** {ocr_conf.get('min') if ocr_conf.get('min') is not None else 'N/A'}",
                f"- **Low-Confidence OCR Blocks:** {len(ocr_conf.get('low_confidence_blocks') or [])}",
                "",
            ]
        )

    manual_items = report.get("manual_review_items") or []
    if manual_items:
        lines.extend(
            [
                f"## Manual Review Items ({len(manual_items)})",
                "",
                "| Block | Page | Type | OCR Conf | Reason |",
                "| --- | ---: | --- | ---: | --- |",
            ]
        )
        for item in manual_items:
            conf_str = (
                f"{item['ocr_confidence']:.1f}%"
                if isinstance(item.get("ocr_confidence"), (int, float))
                else "N/A"
            )
            lines.append(
                f"| `{item['block_id']}` | {item.get('source_page') or '-'} | `{item.get('block_type')}` | {conf_str} | {item.get('reason')} |"
            )
        lines.append("")

    if rend:
        is_epub_rend = rend.get("output_format") == "epub"
        lines.extend(
            [
                "## EPUB Rendering Verification" if is_epub_rend else "## PDF Rendering Verification",
                "",
                "| Check | Result |",
                "| --- | --- |",
                f"| Rendering Status | `{rend['status']}` |",
                f"| {'EPUB' if is_epub_rend else 'PDF'} Title | {rend.get('pdf_title') or '(empty)'} |",
                f"| Cover Title OK | `{rend.get('cover_title_ok')}` |",
                f"| File Size | {rend['file_size_bytes']:,} bytes |",
                f"| {'Spine XHTML Chapters' if is_epub_rend else 'Output Pages'} | {rend['page_count']} |",
                (
                    f"| `<dc:language>` | `{rend.get('dc_language', '')}` |"
                    if is_epub_rend
                    else f"| `qpdf --check` Exit Code | `{rend.get('qpdf_check', {}).get('returncode', 'N/A')}` |"
                ),
                f"| Embedded Myanmar Fonts | {', '.join(rend.get('myanmar_fonts_found') or ['NONE'])} |",
                f"| Output Images (placements / unique / expected) | {rend['output_image_placements']} / {rend['output_unique_images']} / {rend['expected_image_blocks']} |",
                f"| Tables (total / merged) | {rend.get('expected_tables', 0)} / {rend.get('expected_merged_tables', 0)} |",
                f"| Typst Display Equations | {rend.get('expected_typst_equations', 0)} |",
                f"| {'EPUB Nav TOC / Expected Headings' if is_epub_rend else 'PDF Bookmarks / TOC (actual / expected headings)'} | {rend['toc_entry_count']} / {rend['expected_headings']} |",
                f"| Overflow Pages | {rend.get('overflow_pages') or 'None'} |",
                f"| Clipped Elements | {len(rend.get('clipped_elements') or [])} |",
                f"| Leaked Raw Math/Code Token Pages | {rend.get('leaked_token_pages') or 'None'} |",
                f"| Bullet-Prefixed Numbered List Pages | {rend.get('bullet_numbered_list_pages') or 'None'} |",
                f"| Empty Pages | {rend['empty_pages'] or 'None'} |",
                f"| Replacement-Char (`U+FFFD`) Pages | {rend['replacement_char_pages'] or 'None'} |",
                "",
            ]
        )
        if rend.get("qa_page_images"):
            lines.append("### Rasterized QA Inspection Pages")
            lines.append("")
            for img in rend["qa_page_images"]:
                lines.append(f"- `{img}`")
            lines.append("")

    unresolved = report.get("unresolved_issues", [])
    lines.append(f"## Unresolved Issues ({len(unresolved)})")
    lines.append("")
    if not unresolved:
        lines.append("None.")
    else:
        for item in unresolved:
            sev = str(item.get("severity", "info")).upper()
            mod = item.get("module")
            mod_tag = f"[{mod}] " if mod else ""
            code = item.get("code", "issue")
            msg = item.get("message", "")
            lines.append(f"- **[{sev}] {mod_tag}`{code}`**: {msg}")
    lines.append("")

    unresolved_terms = report.get("unresolved_terms", [])
    if unresolved_terms:
        lines.append(f"## Unresolved Terminology Decisions ({len(unresolved_terms)})")
        lines.append("")
        for term in unresolved_terms:
            src = term.get("source_term", "?")
            sug = term.get("suggested_translation") or ", ".join(
                term.get("suggested_translations") or []
            )
            reason = term.get("reason") or "; ".join(term.get("reasons") or [])
            lines.append(f"- `{src}` -> `{sug}` ({reason})")
        lines.append("")

    notes_sum = report.get("translation_notes_summary") or {}
    if notes_sum.get("total", 0) > 0:
        lines.append(f"## Translation Notes Summary ({notes_sum.get('total', 0)})")
        lines.append("")
        lines.append(
            f"- Open/Active: {notes_sum.get('needs_review', 0)} needing review | "
            f"By category: `{notes_sum.get('by_category', {})}` | "
            f"By origin: `{notes_sum.get('by_origin', {})}`"
        )
        lines.append("")

    return "\n".join(lines)


def validate(
    db_path: Path,
    pdf_path: Path | None,
    report_out: str | None = None,
    scope: str = "document",
    dpi: int = 180,
    chapter_selector: str | None = None,
    glossary_path: Path | None = DEFAULT_GLOSSARY_PATH,
    override_glossary_path: Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    store = StateStore(str(db_path))
    try:
        resolved_chapter_id: str | None = None
        if chapter_selector is not None:
            res = store.resolve_chapter_selector(chapter_selector)
            if res.get("status") != "matched":
                raise LookupError(json.dumps(res, ensure_ascii=False))
            resolved_chapter_id = res["chapter"].chapter_id
            if scope == "document":
                scope = f"chapter:{resolved_chapter_id}"

        doc = store.load_document()
        scoped_blocks = [
            b for b in doc.blocks if (resolved_chapter_id is None or b.chapter_id == resolved_chapter_id)
        ]
        try:
            scoped_notes = store.get_translation_notes(
                chapter_id=resolved_chapter_id,
                include_dismissed=True,
            )
        except Exception:
            scoped_notes = []
        notes_validation = validate_translation_notes(scoped_notes, scoped_blocks)
        notes_summary = summarize_translation_notes(scoped_notes)

        json_path, md_path, qa_pages_dir = _resolve_report_paths(
            report_out, doc.doc_id, chapter_id=resolved_chapter_id
        )

        # 1. Completeness QA
        completeness_report = check_completeness(doc, chapter_id=resolved_chapter_id)
        comp_dict = completeness_report.to_dict()

        # 2. Terminology & Glossary QA
        unresolved_terms_path = _find_unresolved_terms_path(doc.doc_id, json_path, db_path)
        term_dict = _run_terminology_qa(
            doc,
            glossary_path=glossary_path,
            override_glossary_path=override_glossary_path,
            unresolved_terms_path=unresolved_terms_path,
            chapter_id=resolved_chapter_id,
            output_pdf_path=pdf_path,
        )

        # 3. Technical & Structural QA
        struct_dict = _run_structure_qa(
            doc,
            chapter_id=resolved_chapter_id,
            translation_notes=scoped_notes,
            output_pdf_path=pdf_path,
        )

        # 4. Output Rendering & Archive/BBox QA (PDF or EPUB)
        rendering_dict: dict[str, Any] | None = None
        if pdf_path is not None:
            if pdf_path.suffix.lower() == ".epub":
                rendering_dict = check_epub_rendering(
                    epub_path=pdf_path,
                    doc=doc,
                    chapter_id=resolved_chapter_id,
                )
            else:
                rendering_report = check_rendering(
                    pdf_path=pdf_path,
                    doc=doc,
                    qa_pages_dir=qa_pages_dir,
                    dpi=dpi,
                    chapter_id=resolved_chapter_id,
                )
                rendering_dict = rendering_report.to_dict()

        source_integrity = _check_source_integrity(doc)

        unresolved_issues: list[dict[str, Any]] = []
        unresolved_issues.extend(_extract_module_issues("completeness", comp_dict))
        unresolved_issues.extend(_extract_module_issues("terminology", term_dict))
        unresolved_issues.extend(_extract_module_issues("structure", struct_dict))
        for item in notes_validation.get("errors", []) + notes_validation.get("warnings", []):
            unresolved_issues.append({"module": "translation_notes", **item})
        if rendering_dict is not None:
            unresolved_issues.extend(_extract_module_issues("rendering", rendering_dict))
        else:
            unresolved_issues.append(
                {
                    "severity": "warning",
                    "module": "rendering",
                    "code": "pdf_not_provided",
                    "message": "No --pdf path provided; PDF rendering checks were skipped.",
                }
            )

        if source_integrity.get("unchanged") is False:
            unresolved_issues.append(
                {
                    "severity": "error",
                    "module": "source_integrity",
                    "code": "source_sha256_mismatch",
                    "message": (
                        f"Source file '{source_integrity['source_path']}' SHA-256 changed since extraction "
                        f"(expected {source_integrity['expected_sha256'][:12]}..., "
                        f"actual {str(source_integrity['actual_sha256'])[:12]}...)."
                    ),
                }
            )

        statuses = [
            str(comp_dict.get("status", "failed")),
            str(term_dict.get("status", "warning")),
            str(struct_dict.get("status", "warning")),
        ]
        if notes_validation.get("status") == "failed":
            statuses.append("failed")
        if rendering_dict is not None:
            statuses.append(str(rendering_dict.get("status", "failed")))
        else:
            statuses.append("warning")
        if source_integrity.get("unchanged") is False:
            statuses.append("failed")

        if "failed" in statuses:
            overall_status = "failed"
        elif "warning" in statuses:
            overall_status = "warning"
        else:
            overall_status = "passed"

        # Mark verified chapters in SQLite when validating with a generated PDF
        chapters_verified: dict[str, str] = {}
        rendering_ok = rendering_dict is not None and rendering_dict["status"] != "failed"
        terminology_ok = term_dict.get("status") != "failed"
        structure_ok = struct_dict.get("status") != "failed"
        non_comp_ok = rendering_ok and terminology_ok and structure_ok and (source_integrity.get("unchanged") is not False)
        chapter_results = comp_dict.get("chapter_results") or {}
        if resolved_chapter_id is not None:
            ch_res = chapter_results.get(resolved_chapter_id, {})
            ch_comp_status = ch_res.get("completeness_status", comp_dict["status"])
            if overall_status == "failed" or not non_comp_ok or ch_comp_status == "failed":
                target_vstat = "failed"
            elif ch_comp_status == "passed" and not (rendering_dict and rendering_dict.get("errors")):
                target_vstat = "passed"
            else:
                target_vstat = "warning"
            try:
                store.mark_chapter_verified(resolved_chapter_id, target_vstat)
                chapters_verified[resolved_chapter_id] = target_vstat
            except ValueError:
                store.mark_chapter_verified(resolved_chapter_id, "failed")
                chapters_verified[resolved_chapter_id] = "failed"
        elif rendering_dict is not None:
            for cid, ch_res in chapter_results.items():
                ch_comp_status = ch_res.get("completeness_status", "failed")
                if ch_comp_status == "failed" or not non_comp_ok:
                    target_vstat = "failed"
                elif ch_comp_status == "warning":
                    target_vstat = "warning"
                else:
                    target_vstat = "passed"
                try:
                    store.mark_chapter_verified(cid, target_vstat)
                    chapters_verified[cid] = target_vstat
                except ValueError:
                    store.mark_chapter_verified(cid, "failed")
                    chapters_verified[cid] = "failed"

        ocr_dependent_pages = comp_dict.get("ocr_dependent_pages") or _extract_ocr_dependent_pages(doc)
        ocr_pages_processed = comp_dict.get("ocr_pages_processed") or []
        ocr_pages_unprocessed = comp_dict.get("ocr_pages_unprocessed") or []
        ocr_confidence_summary = comp_dict.get("ocr_confidence_summary") or {
            "ocr_block_count": 0,
            "mean": None,
            "min": None,
            "low_confidence_blocks": [],
        }
        manual_review_items = comp_dict.get("manual_review_items") or []
        unresolved_terms = term_dict.get("unresolved_terms")
        if not isinstance(unresolved_terms, list):
            unresolved_terms = _load_unresolved_terms(unresolved_terms_path)

        glossary_summary = _build_glossary_summary(term_dict, glossary_path, override_glossary_path)
        technical_structure_summary = _build_technical_structure_summary(struct_dict)
        rendering_summary = _build_rendering_summary(rendering_dict)

        full_completion = (
            bool(comp_dict["full_completion"])
            and len(ocr_pages_unprocessed) == 0
            and rendering_dict is not None
            and overall_status != "failed"
        )

        report: dict[str, Any] = {
            "doc_id": doc.doc_id,
            "source_format": getattr(doc, "source_format", "pdf"),
            "pdf_classification": getattr(doc, "pdf_classification", None),
            "title": doc.title,
            "translated_title": doc.translated_title,
            "source_path": doc.source_path,
            "source_integrity": source_integrity,
            "db_path": str(db_path.resolve()),
            "output_file_location": str(pdf_path.resolve()) if pdf_path is not None else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scope": scope,
            "chapter_id": resolved_chapter_id,
            "validation_status": overall_status,
            "full_completion": full_completion,
            "total_chapters": comp_dict["total_chapters"],
            "completed_chapters": comp_dict["completed_chapters"],
            "chapters_verified": chapters_verified,
            "total_blocks": comp_dict["total_blocks"],
            "completed_blocks": comp_dict["completed_blocks"],
            "failed_blocks": comp_dict["failed_blocks"],
            "ocr_dependent_pages": ocr_dependent_pages,
            "ocr_pages_processed": ocr_pages_processed,
            "ocr_pages_unprocessed": ocr_pages_unprocessed,
            "ocr_confidence_summary": ocr_confidence_summary,
            "manual_review_items": manual_review_items,
            "translation_notes_summary": notes_summary,
            "translation_notes_validation": notes_validation,
            "translation_notes": scoped_notes,
            "unresolved_issues": unresolved_issues,
            "unresolved_terms": unresolved_terms,
            "glossary_summary": glossary_summary,
            "technical_structure_summary": technical_structure_summary,
            "rendering_summary": rendering_summary,
            "completeness": comp_dict,
            "terminology": term_dict,
            "structure": struct_dict,
            "rendering": rendering_dict,
            "report_files": {
                "json": str(json_path.resolve()),
                "markdown": str(md_path.resolve()),
            },
        }

        store.record_qa_report(scope=scope, status=overall_status, report_dict=report)

        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(_render_markdown_report(report), encoding="utf-8")

        return report, json_path, md_path
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate translated DocumentIR (full book or single chapter) and generated PDF output."
    )
    parser.add_argument("--db", required=True, help="Path to SQLite progress database.")
    parser.add_argument(
        "--pdf",
        default=None,
        help="Path to generated output PDF (or .epub) to validate.",
    )
    parser.add_argument(
        "--epub",
        default=None,
        help="Path to generated output EPUB to validate (alias for EPUB checks).",
    )
    parser.add_argument(
        "--chapter",
        default=None,
        help="Optional chapter selector (chapter_id, 1-based number, or title/name) for chapter-scoped validation.",
    )
    parser.add_argument(
        "--glossary",
        default=str(DEFAULT_GLOSSARY_PATH),
        help="Path to base glossary JSON (default: config/glossary.json).",
    )
    parser.add_argument(
        "--override-glossary",
        default=None,
        help="Optional path to document-specific override glossary JSON.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Output path for QA report (.json, .md, or directory). Defaults to workspace/reports/<doc_id>_qa_report.{json,md}.",
    )
    parser.add_argument(
        "--scope",
        default="document",
        help="QA report scope recorded in SQLite (default: document, or chapter:<id> when --chapter is used).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="DPI for rasterized sample QA pages (default: 180).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on warnings as well as failures.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout (default behavior; kept for CLI consistency).",
    )

    args = parser.parse_args(argv)
    db_path = Path(args.db)
    if not db_path.exists():
        print(
            json.dumps({"status": "error", "error": f"SQLite database not found: {db_path}"}),
            file=sys.stderr,
        )
        return 2

    raw_out = args.epub or args.pdf
    pdf_path = Path(raw_out) if raw_out else None
    glossary_path = Path(args.glossary) if args.glossary else None
    override_glossary_path = Path(args.override_glossary) if args.override_glossary else None
    try:
        report, json_path, md_path = validate(
            db_path=db_path,
            pdf_path=pdf_path,
            report_out=args.report_out,
            scope=args.scope,
            dpi=args.dpi,
            chapter_selector=args.chapter,
            glossary_path=glossary_path,
            override_glossary_path=override_glossary_path,
        )
    except LookupError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    rend_sum = report.get("rendering_summary") or {}
    summary = {
        "doc_id": report["doc_id"],
        "source_format": report.get("source_format"),
        "pdf_classification": report.get("pdf_classification"),
        "scope": report["scope"],
        "chapter_id": report["chapter_id"],
        "validation_status": report["validation_status"],
        "full_completion": report["full_completion"],
        "module_statuses": {
            "completeness": report["completeness"].get("status"),
            "terminology": report["terminology"].get("status"),
            "structure": report["structure"].get("status"),
            "rendering": report["rendering"].get("status") if report.get("rendering") else "skipped",
        },
        "chapters_verified": report["chapters_verified"],
        "source_sha256_unchanged": report["source_integrity"]["unchanged"],
        "completed_blocks": f"{report['completed_blocks']}/{report['total_blocks']}",
        "failed_blocks": report["failed_blocks"],
        "ocr_dependent_pages": report["ocr_dependent_pages"],
        "ocr_pages_processed": report["ocr_pages_processed"],
        "ocr_pages_unprocessed": report["ocr_pages_unprocessed"],
        "ocr_confidence_summary": report["ocr_confidence_summary"],
        "manual_review_count": len(report["manual_review_items"]),
        "translation_notes_summary": report.get("translation_notes_summary", {}),
        "glossary_summary": report["glossary_summary"],
        "technical_structure_summary": report["technical_structure_summary"],
        "overflow_pages": rend_sum.get("overflow_pages", []),
        "clipped_elements_count": rend_sum.get("clipped_elements_count", 0),
        "errors": len([i for i in report["unresolved_issues"] if i.get("severity") == "error"]),
        "warnings": len([i for i in report["unresolved_issues"] if i.get("severity") == "warning"]),
        "json_report": str(json_path),
        "markdown_report": str(md_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if report["validation_status"] == "failed":
        return 1
    if args.strict and report["validation_status"] == "warning":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

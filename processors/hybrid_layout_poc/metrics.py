"""Completeness, formula fidelity, fallback, and Burmese readability metrics."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf as fitz

from qa.completeness import detect_zawgyi
from processors.hybrid_layout_poc.ir import (
    ElementKind,
    HybridLayoutDocument,
    LayoutPolicy,
    VerificationStatus,
)

_MYANMAR_CHAR_RE = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")
_ORPHAN_MARK_RE = re.compile(r"(?:^|[\s(\[{\"'])[\u102B-\u103E\u1056-\u1059\u1082-\u108D]")


def detect_zawgyi_or_orphan_marks(text: str) -> tuple[int, int]:
    """Return `(zawgyi_suspect_count, orphan_combining_mark_count)` in Burmese text."""
    if not text:
        return 0, 0
    zg = len(detect_zawgyi(text))
    orphan = len(_ORPHAN_MARK_RE.findall(text))
    return zg, orphan


def compute_hybrid_metrics(
    doc: HybridLayoutDocument,
    *,
    source_block_ids: list[str],
    compiled_pdf_path: Path | None = None,
    visual_check_status: str = "PENDING_VISUAL_INSPECTION",
) -> dict[str, Any]:
    """Compute end-to-end Hybrid Layout PoC metrics without allowing gate-only PASS."""
    ir_ids = [b.block_id for b in doc.blocks]
    src_counts: dict[str, int] = {}
    for bid in source_block_ids:
        src_counts[bid] = src_counts.get(bid, 0) + 1
    ir_counts: dict[str, int] = {}
    for bid in ir_ids:
        ir_counts[bid] = ir_counts.get(bid, 0) + 1

    missing_blocks = sorted(bid for bid in src_counts if bid not in ir_counts)
    duplicate_blocks = sorted(bid for bid, cnt in ir_counts.items() if cnt > src_counts.get(bid, 1))

    # Inline math & display formula counts
    disp_total = 0
    disp_native_override = 0
    disp_native_probe = 0
    disp_fallback = 0

    inl_total = 0
    inl_native_override = 0
    inl_native_probe = 0
    inl_fallback = 0

    tbl_total = 0
    tbl_cells_total = 0
    untranslated_prose = 0
    myanmar_chars_ir = 0
    zawgyi_ir = 0
    orphan_ir = 0

    leftover_raw_tokens: list[str] = []

    def _tally_inline(el) -> None:
        nonlocal inl_total, inl_native_override, inl_native_probe, inl_fallback
        inl_total += 1
        if el.decision.policy == LayoutPolicy.NATIVE_TYPST_VERIFIED:
            if el.decision.verification_status == VerificationStatus.VERIFIED_OVERRIDE:
                inl_native_override += 1
            else:
                inl_native_probe += 1
        else:
            inl_fallback += 1

    for blk in doc.blocks:
        if blk.kind == ElementKind.DISPLAY_FORMULA:
            disp_total += 1
            if blk.decision.policy == LayoutPolicy.NATIVE_TYPST_VERIFIED:
                if blk.decision.verification_status == VerificationStatus.VERIFIED_OVERRIDE:
                    disp_native_override += 1
                else:
                    disp_native_probe += 1
            else:
                disp_fallback += 1
        elif blk.kind == ElementKind.TABLE:
            tbl_total += 1
            for cell in blk.elements:
                tbl_cells_total += 1
                ctxt = cell.translated_text or ""
                myanmar_chars_ir += len(_MYANMAR_CHAR_RE.findall(ctxt))
                z_c, o_c = detect_zawgyi_or_orphan_marks(ctxt)
                zawgyi_ir += z_c
                orphan_ir += o_c
                for ch in cell.children:
                    _tally_inline(ch)
        else:
            ptxt = blk.translated_text or ""
            myanmar_chars_ir += len(_MYANMAR_CHAR_RE.findall(ptxt))
            z_c, o_c = detect_zawgyi_or_orphan_marks(ptxt)
            zawgyi_ir += z_c
            orphan_ir += o_c
            if blk.kind in (ElementKind.PARAGRAPH, ElementKind.HEADING):
                if re.search(r"[A-Za-z]{4,}", re.sub(r"\[\[IMATH_\d{3,}\]\]", "", ptxt)) and not _MYANMAR_CHAR_RE.search(ptxt):
                    untranslated_prose += 1
            for el in blk.elements:
                _tally_inline(el)

    reason_breakdown: dict[str, int] = {}
    crops_rendered = 0
    for unc in doc.uncertainty_entries:
        reason_breakdown[unc.reason_code] = reason_breakdown.get(unc.reason_code, 0) + 1
        if unc.crop_path and Path(unc.crop_path).exists():
            crops_rendered += 1

    compiled_pdf_chars = 0
    compiled_pdf_myanmar_chars = 0
    compiled_pdf_pages = 0
    if compiled_pdf_path is not None and compiled_pdf_path.exists():
        with fitz.open(str(compiled_pdf_path)) as pdf:
            compiled_pdf_pages = len(pdf)
            full_txt = "\n".join(pg.get_text("text") for pg in pdf)
            compiled_pdf_chars = len(full_txt.strip())
            compiled_pdf_myanmar_chars = len(_MYANMAR_CHAR_RE.findall(full_txt))
            leftover_raw_tokens = re.findall(r"\[\[IMATH_\d{3,}\]\]", full_txt)

    disp_native_total = disp_native_override + disp_native_probe
    inl_native_total = inl_native_override + inl_native_probe
    formulas_total = disp_total + inl_total
    formulas_native = disp_native_total + inl_native_total
    formulas_fallback = disp_fallback + inl_fallback

    return {
        "doc_id": doc.doc_id,
        "pages": list(doc.pages),
        "gate_only_pass_prohibited": True,
        "visual_check_status": visual_check_status,
        "completeness": {
            "source_blocks": len(source_block_ids),
            "ir_blocks": len(doc.blocks),
            "missing_blocks": missing_blocks,
            "duplicate_blocks": duplicate_blocks,
            "tables_preserved": tbl_total,
            "table_cells_reflowed": tbl_cells_total,
            "leftover_raw_imath_tokens_in_pdf": leftover_raw_tokens,
            "complete": (not missing_blocks and not duplicate_blocks and not leftover_raw_tokens),
        },
        "formulas": {
            "display_total": disp_total,
            "display_native_override": disp_native_override,
            "display_native_probe": disp_native_probe,
            "display_native_rate": round(disp_native_total / max(1, disp_total), 4) if disp_total else None,
            "display_fallback": disp_fallback,
            "display_fallback_rate": round(disp_fallback / max(1, disp_total), 4) if disp_total else None,
            "inline_total": inl_total,
            "inline_native_override": inl_native_override,
            "inline_native_probe": inl_native_probe,
            "inline_native_rate": round(inl_native_total / max(1, inl_total), 4) if inl_total else None,
            "inline_fallback": inl_fallback,
            "inline_fallback_rate": round(inl_fallback / max(1, inl_total), 4) if inl_total else None,
            "combined_total": formulas_total,
            "combined_native": formulas_native,
            "combined_native_rate": round(formulas_native / max(1, formulas_total), 4) if formulas_total else None,
            "combined_fallback": formulas_fallback,
            "combined_fallback_rate": round(formulas_fallback / max(1, formulas_total), 4) if formulas_total else None,
        },
        "uncertainty": {
            "total_entries": len(doc.uncertainty_entries),
            "crops_300dpi_verified_on_disk": crops_rendered,
            "reason_breakdown": reason_breakdown,
        },
        "burmese_readability": {
            "myanmar_chars_in_ir": myanmar_chars_ir,
            "zawgyi_suspect_count": zawgyi_ir,
            "orphan_combining_mark_count": orphan_ir,
            "untranslated_prose_blocks": untranslated_prose,
            "compiled_pdf_pages": compiled_pdf_pages,
            "compiled_pdf_total_chars": compiled_pdf_chars,
            "compiled_pdf_myanmar_chars": compiled_pdf_myanmar_chars,
            "unicode_clean": (zawgyi_ir == 0 and orphan_ir == 0),
        },
        "override_audit": {
            "decisions_recorded": len(doc.override_decisions),
            "accepted": sum(1 for d in doc.override_decisions if d["status"] == "accepted"),
            "rejected": sum(1 for d in doc.override_decisions if d["status"] == "rejected"),
            "skipped": sum(1 for d in doc.override_decisions if d["status"] == "skipped"),
        },
    }

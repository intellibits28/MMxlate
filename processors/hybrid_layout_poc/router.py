"""Hybrid Layout policy router: block+element granularity, innermost-wins, fail-closed 300 DPI fallback."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pymupdf as fitz

from engine.ir import ContentBlock, DocumentIR
from exporters.pdf_exporter import DEFAULT_FONT_PATHS
from processors.hybrid_layout_poc.ir import (
    ElementKind,
    HybridLayoutDocument,
    LayoutBlock,
    LayoutDecision,
    LayoutElement,
    LayoutPolicy,
    SourceProvenance,
    UncertaintyEntry,
    VerificationStatus,
)
from processors.hybrid_layout_poc.override_registry import (
    HybridOverrideRegistry,
    compute_hybrid_content_hash,
)

_IMATH_RE = re.compile(r"(\[\[IMATH_\d{3,}\]\])")
_PUA_OR_REPLACEMENT_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")
_COMPLEX_2D_TYPST_RE = re.compile(r"(?:mat\s*\(|cases\s*\(|\\(?:\s|$)|\n)")
_PROBE_CACHE: dict[tuple[str, bool], tuple[bool, str]] = {}


def resolve_innermost_policy(
    parent_decision: LayoutDecision,
    child_decision: LayoutDecision,
) -> LayoutDecision:
    """Resolve nested policy conflict cleanly: innermost element policy ALWAYS wins."""
    if child_decision.overridden_parent_policy == parent_decision.policy:
        return child_decision
    return LayoutDecision(
        policy=child_decision.policy,
        verification_status=child_decision.verification_status,
        granularity=child_decision.granularity,
        rule_source=child_decision.rule_source,
        overridden_parent_policy=parent_decision.policy,
        override_id=child_decision.override_id,
        reason_code=child_decision.reason_code,
    )


def _has_corrupt_glyphs(text: str) -> bool:
    if not text:
        return False
    if _PUA_OR_REPLACEMENT_RE.search(text):
        return True
    if ".notdef" in text:
        return True
    return False


def probe_typst_math(
    typst_expr: str,
    *,
    is_display: bool,
    font_paths: Sequence[str] = DEFAULT_FONT_PATHS,
) -> tuple[bool, str]:
    """Compile a minimal Typst snippet to verify math syntax is valid (cached)."""
    expr = (typst_expr or "").strip()
    if not expr:
        return False, "empty_typst_expr"
    if _has_corrupt_glyphs(expr):
        return False, "pua_or_symbol_artifact"
    key = (expr, bool(is_display))
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    eq_src = f"$ {expr} $" if is_display else f"${expr}$"
    doc_src = f'#set page(width: auto, height: auto, margin: 4pt)\n{eq_src}\n'

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        typ_p = td_path / "probe.typ"
        pdf_p = td_path / "probe.pdf"
        typ_p.write_text(doc_src, encoding="utf-8")
        cmd = ["typst", "compile"]
        for fp in font_paths:
            if Path(fp).exists():
                cmd.extend(["--font-path", str(fp)])
        cmd.extend([str(typ_p), str(pdf_p)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ok = proc.returncode == 0 and pdf_p.exists() and pdf_p.stat().st_size > 0
        reason = "ok" if ok else f"typst_compile_error: {(proc.stderr or proc.stdout).strip()[:180]}"
    _PROBE_CACHE[key] = (ok, reason)
    return ok, reason


def render_crop_300dpi(
    pdf_doc: fitz.Document | None,
    page_num: int,
    bbox: Sequence[float] | None,
    out_path: Path,
    *,
    padding_pt: float = 4.0,
    pad_x: float | None = None,
    pad_y: float | None = None,
) -> tuple[str | None, int | None, int | None]:
    """Render a 300 DPI PNG crop from the source PDF page for image fallback."""
    if pdf_doc is None or not bbox or len(bbox) != 4:
        return None, None, None
    idx = int(page_num) - 1
    if idx < 0 or idx >= len(pdf_doc):
        return None, None, None
    px = float(padding_pt if pad_x is None else pad_x)
    py = float(padding_pt if pad_y is None else pad_y)
    page = pdf_doc[idx]
    rect = fitz.Rect(
        float(bbox[0]) - px,
        float(bbox[1]) - py,
        float(bbox[2]) + px,
        float(bbox[3]) + py,
    ) & page.rect
    if rect.is_empty or rect.width < 1.0 or rect.height < 1.0:
        return None, None, None
    pix = page.get_pixmap(clip=rect, dpi=300, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return None, None, None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_path))
    return str(out_path), int(pix.width), int(pix.height)


def _is_separator_row(cells: Sequence[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.strip()) or not c.strip() for c in cells)


def parse_markdown_table(text: str) -> list[list[str]]:
    """Parse markdown pipe-delimited rows cleanly, stripping alignment divider rows."""
    rows: list[list[str]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells = [c.strip() for c in line.split("|")]
        if _is_separator_row(cells):
            continue
        rows.append(cells)
    if not rows:
        return []
    ncols = max(len(r) for r in rows)
    return [r + [""] * (ncols - len(r)) for r in rows]


def _resolve_inline_math_element(
    *,
    elem_id: str,
    block_id: str,
    source_page: int,
    source_sha256: str,
    entry: Mapping[str, Any],
    parent_decision: LayoutDecision,
    registry: HybridOverrideRegistry,
    pdf_doc: fitz.Document | None,
    assets_dir: Path,
    font_paths: Sequence[str],
    override_decisions_out: list[dict[str, Any]],
    uncertainty_out: list[UncertaintyEntry],
) -> LayoutElement:
    tok = str(entry.get("token") or "")
    typ_expr = str(entry.get("typst") or "").strip()
    fallback_txt = str(entry.get("fallback_text") or typ_expr or tok)
    use_img = bool(entry.get("use_image", False))
    mstat = str(entry.get("math_status") or "")
    c5a = entry.get("c5a_guard") or {}
    c1 = entry.get("c1_guard") or {}
    bbox = entry.get("bbox")
    bbox_tuple = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None

    content_hash = compute_hybrid_content_hash(
        kind="inline_math",
        block_id=block_id,
        source_page=source_page,
        source_text="",
        token=tok,
        fallback_text=fallback_txt,
        inline_typst=typ_expr,
        use_image=use_img,
    )
    ov_entry, ov_dec = registry.resolve(
        role="inline_math",
        block_id=block_id,
        source_sha256=source_sha256,
        content_sha256=content_hash,
        source_page=source_page,
        element_id=elem_id,
        token=tok,
    )
    if ov_dec.status != "no_match":
        override_decisions_out.append(ov_dec.to_dict())

    prov = SourceProvenance(
        source_sha256=source_sha256,
        source_page=source_page,
        block_id=block_id,
        element_id=elem_id,
        bbox=bbox_tuple,
        token=tok,
    )

    # 1. Verified Override path (strict SHA-256 matched)
    if ov_entry is not None:
        ok, err_reason = probe_typst_math(ov_entry.replacement, is_display=False, font_paths=font_paths)
        if ok:
            dec = resolve_innermost_policy(
                parent_decision,
                LayoutDecision(
                    policy=LayoutPolicy.NATIVE_TYPST_VERIFIED,
                    verification_status=VerificationStatus.VERIFIED_OVERRIDE,
                    granularity="element",
                    rule_source="override_registry",
                    override_id=ov_entry.override_id,
                    reason_code="verified_override",
                ),
            )
            return LayoutElement(
                element_id=elem_id,
                kind=ElementKind.INLINE_MATH,
                provenance=prov,
                decision=dec,
                source_text=tok,
                translated_text=tok,
                typst_expr=ov_entry.replacement.strip(),
                fallback_text=fallback_txt,
            )
        reason_code = "override_typst_probe_failed"
        detail = err_reason
    # 2. Fail-closed checks (C5a intercepted / upstream raster/failed / PUA / empty / bad Typst)
    elif isinstance(c5a, Mapping) and c5a.get("intercepted"):
        reason_code = "c5a_intercepted"
        detail = str(c5a.get("reason") or "c5a_intercepted_od4_option_b")
    elif use_img or mstat in ("raster_fallback", "reconstruction_failed", "source_preserved"):
        reason_code = f"upstream_{mstat or 'use_image'}"
        detail = str(entry.get("math_fallback_reason") or mstat or "upstream_image_flag")
    elif not typ_expr:
        reason_code = "empty_inline_typst"
        detail = "missing inline Typst expression"
    elif _has_corrupt_glyphs(typ_expr) or _has_corrupt_glyphs(fallback_txt):
        reason_code = "pua_or_symbol_artifact"
        detail = f"corrupt glyph or PUA char in {fallback_txt!r}"
    else:
        ok, err_reason = probe_typst_math(typ_expr, is_display=False, font_paths=font_paths)
        if ok:
            rule = "stage16_c1_probe" if isinstance(c1, Mapping) and c1.get("guard") else "typst_probe"
            dec = resolve_innermost_policy(
                parent_decision,
                LayoutDecision(
                    policy=LayoutPolicy.NATIVE_TYPST_VERIFIED,
                    verification_status=VerificationStatus.VERIFIED_TYPST_PROBE,
                    granularity="element",
                    rule_source=rule,
                    reason_code="verified_typst_probe",
                ),
            )
            return LayoutElement(
                element_id=elem_id,
                kind=ElementKind.INLINE_MATH,
                provenance=prov,
                decision=dec,
                source_text=tok,
                translated_text=tok,
                typst_expr=typ_expr,
                fallback_text=fallback_txt,
            )
        reason_code = "typst_probe_failed"
        detail = err_reason

    # Fallback path: 300 DPI crop (if asset or bbox exists) + explicit uncertainty record
    crop_path = entry.get("asset_path")
    w_px = entry.get("width")
    h_px = entry.get("height")
    b_ratio = entry.get("baseline_ratio")
    if (not crop_path or not Path(str(crop_path)).exists()) and bbox_tuple is not None:
        rendered = render_crop_300dpi(
            pdf_doc,
            source_page,
            bbox_tuple,
            assets_dir / f"p{source_page}_{block_id}_{tok.strip('[]')}.png",
            pad_x=1.5,
            pad_y=0.8,
        )
        crop_path, w_px, h_px = rendered

    dec_fb = resolve_innermost_policy(
        parent_decision,
        LayoutDecision(
            policy=LayoutPolicy.IMAGE_FALLBACK_300DPI,
            verification_status=VerificationStatus.UNVERIFIED_FALLBACK,
            granularity="element",
            rule_source="fail_closed_fallback",
            reason_code=reason_code,
        ),
    )
    uncertainty_out.append(
        UncertaintyEntry(
            entry_id=f"unc:{block_id}:{elem_id}",
            block_id=block_id,
            element_id=elem_id,
            element_kind=ElementKind.INLINE_MATH.value,
            source_page=source_page,
            policy_taken=LayoutPolicy.IMAGE_FALLBACK_300DPI.value,
            reason_code=reason_code,
            detail=detail,
            crop_path=str(crop_path) if crop_path else None,
            crop_dpi=300 if crop_path else None,
            fallback_text=fallback_txt,
        )
    )
    return LayoutElement(
        element_id=elem_id,
        kind=ElementKind.INLINE_MATH,
        provenance=prov,
        decision=dec_fb,
        source_text=tok,
        translated_text=tok,
        typst_expr="",
        fallback_text=fallback_txt,
        crop_path=str(crop_path) if crop_path else None,
        crop_dpi=300 if crop_path else None,
        crop_width_px=int(w_px) if w_px else None,
        crop_height_px=int(h_px) if h_px else None,
        baseline_ratio=float(b_ratio) if b_ratio is not None else None,
    )


def _route_display_formula_block(
    *,
    block: ContentBlock,
    order_idx: int,
    source_sha256: str,
    registry: HybridOverrideRegistry,
    pdf_doc: fitz.Document | None,
    assets_dir: Path,
    font_paths: Sequence[str],
    override_decisions_out: list[dict[str, Any]],
    uncertainty_out: list[UncertaintyEntry],
) -> LayoutBlock:
    fmt = block.formatting if isinstance(block.formatting, dict) else {}
    pg = int(block.source_page or 1)
    math_typst = str(fmt.get("math_typst") or "").strip()
    math_mode = str(fmt.get("math_mode") or "")
    mstat = str(fmt.get("math_status") or "")
    c5a = fmt.get("c5a_guard") or {}
    bbox = fmt.get("bbox")
    bbox_tuple = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None

    content_hash = compute_hybrid_content_hash(
        kind="equation",
        block_id=block.block_id,
        source_page=pg,
        source_text=block.source_text or "",
        math_mode=math_mode,
        math_typst=math_typst,
    )
    ov_entry, ov_dec = registry.resolve(
        role="display_math",
        block_id=block.block_id,
        source_sha256=source_sha256,
        content_sha256=content_hash,
        source_page=pg,
    )
    if ov_dec.status != "no_match":
        override_decisions_out.append(ov_dec.to_dict())

    prov = SourceProvenance(
        source_sha256=source_sha256,
        source_page=pg,
        block_id=block.block_id,
        bbox=bbox_tuple,
    )

    fallback_txt = str(block.source_text or math_typst or "[formula]").strip()

    if ov_entry is not None:
        ok, err_reason = probe_typst_math(ov_entry.replacement, is_display=True, font_paths=font_paths)
        if ok:
            dec = LayoutDecision(
                policy=LayoutPolicy.NATIVE_TYPST_VERIFIED,
                verification_status=VerificationStatus.VERIFIED_OVERRIDE,
                granularity="block",
                rule_source="override_registry",
                override_id=ov_entry.override_id,
                reason_code="verified_override",
            )
            return LayoutBlock(
                block_id=block.block_id,
                order_index=order_idx,
                kind=ElementKind.DISPLAY_FORMULA,
                provenance=prov,
                decision=dec,
                source_text=block.source_text or "",
                translated_text=block.translated_text or "",
                typst_expr=ov_entry.replacement.strip(),
                fallback_text=fallback_txt,
            )
        reason_code = "override_typst_probe_failed"
        detail = err_reason
    elif isinstance(c5a, Mapping) and c5a.get("intercepted"):
        reason_code = "c5a_intercepted"
        detail = str(c5a.get("reason") or "c5a_intercepted_od4_option_b")
    elif mstat in ("raster_fallback", "reconstruction_failed", "source_preserved"):
        reason_code = f"upstream_{mstat}"
        detail = str(fmt.get("math_fallback_reason") or mstat)
    elif not math_typst:
        reason_code = "missing_math_typst"
        detail = "display equation has no Typst representation"
    elif _has_corrupt_glyphs(math_typst) or _has_corrupt_glyphs(block.source_text or ""):
        reason_code = "pua_or_symbol_artifact"
        detail = "corrupt glyph or PUA char in display equation"
    elif _COMPLEX_2D_TYPST_RE.search(math_typst):
        # Conservative Hybrid policy: multi-line / 2D matrices without verified override fail closed to 300 DPI crop
        reason_code = "unverified_complex_2d_formula"
        detail = "2D matrix/multiline display formula lacks verified override; preserved as 300 DPI crop"
    else:
        ok, err_reason = probe_typst_math(math_typst, is_display=True, font_paths=font_paths)
        if ok:
            dec = LayoutDecision(
                policy=LayoutPolicy.NATIVE_TYPST_VERIFIED,
                verification_status=VerificationStatus.VERIFIED_TYPST_PROBE,
                granularity="block",
                rule_source="typst_probe",
                reason_code="verified_typst_probe",
            )
            return LayoutBlock(
                block_id=block.block_id,
                order_index=order_idx,
                kind=ElementKind.DISPLAY_FORMULA,
                provenance=prov,
                decision=dec,
                source_text=block.source_text or "",
                translated_text=block.translated_text or "",
                typst_expr=math_typst,
                fallback_text=fallback_txt,
            )
        reason_code = "typst_probe_failed"
        detail = err_reason

    crop_path = block.asset_path if (block.asset_path and Path(block.asset_path).exists()) else None
    w_px = None
    h_px = None
    if crop_path is None and bbox_tuple is not None:
        crop_path, w_px, h_px = render_crop_300dpi(
            pdf_doc,
            pg,
            bbox_tuple,
            assets_dir / f"p{pg}_{block.block_id}_eq.png",
        )
    elif crop_path is not None:
        with fitz.open(crop_path) as _:
            pass

    dec_fb = LayoutDecision(
        policy=LayoutPolicy.IMAGE_FALLBACK_300DPI,
        verification_status=VerificationStatus.UNVERIFIED_FALLBACK,
        granularity="block",
        rule_source="fail_closed_fallback",
        reason_code=reason_code,
    )
    uncertainty_out.append(
        UncertaintyEntry(
            entry_id=f"unc:{block.block_id}",
            block_id=block.block_id,
            element_id=None,
            element_kind=ElementKind.DISPLAY_FORMULA.value,
            source_page=pg,
            policy_taken=LayoutPolicy.IMAGE_FALLBACK_300DPI.value,
            reason_code=reason_code,
            detail=detail,
            crop_path=crop_path,
            crop_dpi=300 if crop_path else None,
            fallback_text=fallback_txt,
        )
    )
    return LayoutBlock(
        block_id=block.block_id,
        order_index=order_idx,
        kind=ElementKind.DISPLAY_FORMULA,
        provenance=prov,
        decision=dec_fb,
        source_text=block.source_text or "",
        translated_text=block.translated_text or "",
        typst_expr="",
        fallback_text=fallback_txt,
        crop_path=crop_path,
        crop_dpi=300 if crop_path else None,
        crop_width_px=w_px,
        crop_height_px=h_px,
    )


def build_hybrid_document(
    ir: DocumentIR,
    *,
    assets_dir: str | Path,
    registry: HybridOverrideRegistry | None = None,
    pdf_path: str | Path | None = None,
    pages: Sequence[int] | None = None,
    translation_map: Mapping[str, str] | None = None,
    font_paths: Sequence[str] = DEFAULT_FONT_PATHS,
) -> HybridLayoutDocument:
    """Route a DocumentIR into HybridLayoutDocument using block+element innermost-wins rules."""
    reg = registry if registry is not None else HybridOverrideRegistry()
    assets_path = Path(assets_dir)
    assets_path.mkdir(parents=True, exist_ok=True)
    tmap = dict(translation_map or {})
    src_sha = ir.source_sha256 or ""
    page_filter = set(int(p) for p in pages) if pages is not None else None

    src_pdf_path = Path(pdf_path or ir.source_path)
    pdf_doc: fitz.Document | None = fitz.open(str(src_pdf_path)) if src_pdf_path.exists() else None

    hyb_blocks: list[LayoutBlock] = []
    uncertainty_entries: list[UncertaintyEntry] = []
    override_decisions: list[dict[str, Any]] = []
    seen_pages: list[int] = []

    try:
        for order_idx, blk in enumerate(ir.blocks):
            pg = int(blk.source_page or 1)
            if page_filter is not None and pg not in page_filter:
                continue
            if pg not in seen_pages:
                seen_pages.append(pg)

            if blk.block_id in tmap:
                blk = ContentBlock(
                    block_id=blk.block_id,
                    order_index=blk.order_index,
                    block_type=blk.block_type,
                    chapter_id=blk.chapter_id,
                    section_id=blk.section_id,
                    source_page=blk.source_page,
                    source_text=blk.source_text,
                    asset_path=blk.asset_path,
                    translated_text=tmap[blk.block_id],
                    formatting=blk.formatting,
                    references=blk.references,
                )

            bt = str(blk.block_type or "").lower()
            fmt = blk.formatting if isinstance(blk.formatting, dict) else {}
            bbox = fmt.get("bbox")
            bbox_tuple = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None
            inline_map = {
                str(e.get("token")): e
                for e in (fmt.get("inline_math") or [])
                if e.get("token")
            }

            if bt == "equation":
                hyb_blocks.append(
                    _route_display_formula_block(
                        block=blk,
                        order_idx=order_idx,
                        source_sha256=src_sha,
                        registry=reg,
                        pdf_doc=pdf_doc,
                        assets_dir=assets_path,
                        font_paths=font_paths,
                        override_decisions_out=override_decisions,
                        uncertainty_out=uncertainty_entries,
                    )
                )
                continue

            if bt == "table":
                parent_dec = LayoutDecision(
                    policy=LayoutPolicy.PRESERVE_TABLE_STRUCTURE,
                    verification_status=VerificationStatus.REFLOW_VALIDATED,
                    granularity="block",
                    rule_source="default_table_structure",
                    reason_code="preserve_table_structure",
                )
                src_rows = parse_markdown_table(blk.source_text or "")
                tr_rows = parse_markdown_table(blk.translated_text or blk.source_text or "")
                ncols = max((len(r) for r in src_rows), default=max((len(r) for r in tr_rows), default=1))
                # Record table_block override audit if registered (cells still reflow under innermost-wins)
                tbl_hash = compute_hybrid_content_hash(
                    kind="table",
                    block_id=blk.block_id,
                    source_page=pg,
                    source_text=blk.source_text or "",
                )
                _, tbl_ov_dec = reg.resolve(
                    role="table_block",
                    block_id=blk.block_id,
                    source_sha256=src_sha,
                    content_sha256=tbl_hash,
                    source_page=pg,
                )
                if tbl_ov_dec.status != "no_match":
                    override_decisions.append(tbl_ov_dec.to_dict())

                cell_elements: list[LayoutElement] = []
                n_rows = max(len(src_rows), len(tr_rows))
                for r_i in range(n_rows):
                    s_row = src_rows[r_i] if r_i < len(src_rows) else [""] * ncols
                    t_row = tr_rows[r_i] if r_i < len(tr_rows) else s_row
                    for c_i in range(ncols):
                        s_cell = s_row[c_i] if c_i < len(s_row) else ""
                        t_cell = t_row[c_i] if c_i < len(t_row) else s_cell
                        cell_id = f"{blk.block_id}:r{r_i}c{c_i}"
                        cell_dec = resolve_innermost_policy(
                            parent_dec,
                            LayoutDecision(
                                policy=LayoutPolicy.REFLOW_BURMESE,
                                verification_status=VerificationStatus.REFLOW_VALIDATED,
                                granularity="element",
                                rule_source="innermost_table_cell_reflow",
                                reason_code="cell_reflow",
                            ),
                        )
                        cell_children: list[LayoutElement] = []
                        for tok_idx, tok in enumerate(_IMATH_RE.findall(t_cell or s_cell)):
                            im_entry = inline_map.get(tok)
                            if im_entry is None:
                                continue
                            child_el = _resolve_inline_math_element(
                                elem_id=f"{cell_id}:m{tok_idx}",
                                block_id=blk.block_id,
                                source_page=pg,
                                source_sha256=src_sha,
                                entry=im_entry,
                                parent_decision=cell_dec,
                                registry=reg,
                                pdf_doc=pdf_doc,
                                assets_dir=assets_path,
                                font_paths=font_paths,
                                override_decisions_out=override_decisions,
                                uncertainty_out=uncertainty_entries,
                            )
                            cell_children.append(child_el)
                        cell_elements.append(
                            LayoutElement(
                                element_id=cell_id,
                                kind=ElementKind.TABLE_CELL,
                                provenance=SourceProvenance(
                                    source_sha256=src_sha,
                                    source_page=pg,
                                    block_id=blk.block_id,
                                    element_id=cell_id,
                                ),
                                decision=cell_dec,
                                source_text=s_cell,
                                translated_text=t_cell,
                                row_idx=r_i,
                                col_idx=c_i,
                                is_header=(r_i == 0),
                                children=cell_children,
                            )
                        )

                hyb_blocks.append(
                    LayoutBlock(
                        block_id=blk.block_id,
                        order_index=order_idx,
                        kind=ElementKind.TABLE,
                        provenance=SourceProvenance(
                            source_sha256=src_sha,
                            source_page=pg,
                            block_id=blk.block_id,
                            bbox=bbox_tuple,
                        ),
                        decision=parent_dec,
                        source_text=blk.source_text or "",
                        translated_text=blk.translated_text or blk.source_text or "",
                        table_num_cols=ncols,
                        elements=cell_elements,
                    )
                )
                continue

            # Ordinary paragraph / heading / list / caption / header / footer
            kind = ElementKind.HEADING if bt == "heading" else (
                ElementKind.STRUCTURAL_NOTE if bt in ("header", "footer") else ElementKind.PARAGRAPH
            )
            parent_dec = LayoutDecision(
                policy=LayoutPolicy.REFLOW_BURMESE,
                verification_status=VerificationStatus.REFLOW_VALIDATED,
                granularity="block",
                rule_source=f"default_{kind.value}_reflow",
                reason_code="reflow_burmese",
            )
            eff_text = blk.translated_text if (blk.translated_text or "").strip() else (blk.source_text or "")
            seen_toks: list[str] = []
            for tok in _IMATH_RE.findall(eff_text):
                if tok not in seen_toks:
                    seen_toks.append(tok)
            for tok in inline_map:
                if tok not in seen_toks and tok in (blk.source_text or ""):
                    seen_toks.append(tok)

            child_elements: list[LayoutElement] = []
            for tok_idx, tok in enumerate(seen_toks):
                im_entry = inline_map.get(tok)
                if im_entry is None:
                    continue
                child_elements.append(
                    _resolve_inline_math_element(
                        elem_id=f"{blk.block_id}:m{tok_idx}",
                        block_id=blk.block_id,
                        source_page=pg,
                        source_sha256=src_sha,
                        entry=im_entry,
                        parent_decision=parent_dec,
                        registry=reg,
                        pdf_doc=pdf_doc,
                        assets_dir=assets_path,
                        font_paths=font_paths,
                        override_decisions_out=override_decisions,
                        uncertainty_out=uncertainty_entries,
                    )
                )

            hyb_blocks.append(
                LayoutBlock(
                    block_id=blk.block_id,
                    order_index=order_idx,
                    kind=kind,
                    provenance=SourceProvenance(
                        source_sha256=src_sha,
                        source_page=pg,
                        block_id=blk.block_id,
                        bbox=bbox_tuple,
                    ),
                    decision=parent_dec,
                    source_text=blk.source_text or "",
                    translated_text=eff_text,
                    elements=child_elements,
                )
            )
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    return HybridLayoutDocument(
        doc_id=ir.doc_id,
        title=ir.title,
        source_path=str(ir.source_path),
        source_sha256=src_sha,
        pages=tuple(seen_pages),
        blocks=hyb_blocks,
        uncertainty_entries=uncertainty_entries,
        override_decisions=override_decisions,
    )

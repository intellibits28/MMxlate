"""Isolated Typst renderer & 300 DPI rasterizer for HybridLayoutDocument."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

import pymupdf as fitz

from exporters.pdf_exporter import DEFAULT_FONT_PATHS
from processors.hybrid_layout_poc.ir import (
    ElementKind,
    HybridLayoutDocument,
    LayoutBlock,
    LayoutElement,
    LayoutPolicy,
)

_TOKEN_SPLIT_RE = re.compile(r"(\[\[IMATH_\d{3,}\]\])")


def _escape_typst_prose(text: str) -> str:
    """Escape Typst markup meta-characters while preserving Unicode Burmese text."""
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch in ("#", "$", "@", "<", ">", "*", "_", "[", "]"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _render_inline_text_with_elements(
    text: str,
    elem_by_token: Mapping[str, LayoutElement],
    root_dir: Path,
) -> str:
    """Substitute [[IMATH_NNN]] with native $...$ or 300 DPI inline image fallback."""
    parts = _TOKEN_SPLIT_RE.split(text or "")
    rendered: list[str] = []
    for part in parts:
        if not part:
            continue
        if _TOKEN_SPLIT_RE.fullmatch(part):
            el = elem_by_token.get(part)
            if el is None:
                rendered.append(_escape_typst_prose(part))
                continue
            if el.decision.policy == LayoutPolicy.NATIVE_TYPST_VERIFIED and el.typst_expr:
                rendered.append(f" ${el.typst_expr}$ ")
            elif el.crop_path and Path(el.crop_path).exists():
                rel = os.path.relpath(el.crop_path, start=str(root_dir)).replace("\\", "/")
                h_pt = round(max(7.5, min(14.0, float(el.crop_height_px or 34) * 72.0 / 300.0)), 2)
                b_ratio = el.baseline_ratio if el.baseline_ratio is not None else 0.18
                dy_pt = round(h_pt * b_ratio, 2)
                rendered.append(
                    f'#box(baseline: {dy_pt}pt)[#image("{rel}", height: {h_pt}pt)]'
                )
            else:
                fb = el.fallback_text or part
                rendered.append(f'#box(fill: rgb("#fff5f5"), outset: (x: 2pt, y: 1pt), radius: 2pt)[{_escape_typst_prose(fb)}]')
        else:
            # Collapse internal hard wraps for smooth Burmese reflow
            clean_part = re.sub(r"\s*\n+\s*", " ", part)
            rendered.append(_escape_typst_prose(clean_part))
    return re.sub(r" {2,}", " ", "".join(rendered)).strip()


def _render_display_formula_block(blk: LayoutBlock, root_dir: Path) -> str:
    if blk.decision.policy == LayoutPolicy.NATIVE_TYPST_VERIFIED and blk.typst_expr:
        badge = (
            "[Verified Override]"
            if blk.decision.rule_source == "override_registry"
            else "[Typst Verified]"
        )
        return (
            f"#block(width: 100%, above: 0.7em, below: 0.7em, inset: (x: 8pt, y: 6pt), "
            f'fill: rgb("#f8fafc"), stroke: (left: 2pt + rgb("#2b6cb0")), radius: 2pt)[\n'
            f"  #align(center)[$ {blk.typst_expr} $]\n"
            f'  #align(right)[#text(size: 7pt, fill: luma(110))[{_escape_typst_prose(badge)}]]\n'
            f"]"
        )

    reason = blk.decision.reason_code or "unverified_fallback"
    if blk.crop_path and Path(blk.crop_path).exists():
        rel = os.path.relpath(blk.crop_path, start=str(root_dir)).replace("\\", "/")
        return (
            f"#block(width: 100%, above: 0.7em, below: 0.7em, inset: 6pt, "
            f'fill: rgb("#fffaf0"), stroke: (left: 2pt + rgb("#c05621")), radius: 2pt)[\n'
            f'  #align(center)[#image("{rel}", width: 88%)]\n'
            f'  #align(right)[#text(size: 7pt, fill: rgb("#9c4221"))[300 DPI Image Fallback ({_escape_typst_prose(reason)})]]\n'
            f"]"
        )

    fb = blk.fallback_text or blk.source_text or "[unverified formula]"
    return (
        f"#block(width: 100%, above: 0.7em, below: 0.7em, inset: 6pt, "
        f'fill: rgb("#fff5f5"), stroke: (left: 2pt + rgb("#c53030")), radius: 2pt)[\n'
        f"  #text(size: 9pt)[{_escape_typst_prose(fb)}]\n"
        f'  #align(right)[#text(size: 7pt, fill: rgb("#9b2c2c"))[Fallback ({_escape_typst_prose(reason)})]]\n'
        f"]"
    )


def _render_table_block(blk: LayoutBlock, root_dir: Path) -> str:
    ncols = max(1, blk.table_num_cols)
    cols_spec = ", ".join(["1fr"] * ncols)
    rows_by_idx: dict[int, list[LayoutElement]] = {}
    for el in blk.elements:
        rows_by_idx.setdefault(int(el.row_idx or 0), []).append(el)

    rendered_cells: list[str] = []
    for r_i in sorted(rows_by_idx):
        row_cells = sorted(rows_by_idx[r_i], key=lambda e: int(e.col_idx or 0))
        for cell in row_cells:
            cmap = {
                ch.provenance.token: ch
                for ch in cell.children
                if ch.provenance.token
            }
            txt = cell.translated_text if (cell.translated_text or "").strip() else cell.source_text
            body = _render_inline_text_with_elements(txt, cmap, root_dir) or " "
            if cell.is_header:
                rendered_cells.append(f"[#text(weight: \"bold\")[{body}]]")
            else:
                rendered_cells.append(f"[{body}]")

    cells_joined = ",\n    ".join(rendered_cells)
    return (
        f"#block(width: 100%, above: 0.8em, below: 0.8em)[\n"
        f"  #set par(first-line-indent: 0pt, justify: false)\n"
        f"  #table(\n"
        f"    columns: ({cols_spec}),\n"
        f"    inset: 5pt,\n"
        f'    stroke: 0.5pt + rgb("#cbd5e0"),\n'
        f'    fill: (_, y) => if y == 0 {{ rgb("#edf2f7") }} else {{ none }},\n'
        f"    {cells_joined}\n"
        f"  )\n"
        f"]"
    )


def render_hybrid_document_typst(
    doc: HybridLayoutDocument,
    *,
    root_dir: Path,
) -> str:
    """Generate clean Typst source combining Burmese reflow with preserved formulas and tables."""
    lines: list[str] = [
        '#set page(paper: "a4", margin: (x: 1.8cm, y: 1.8cm))',
        '#set text(font: ("Pyidaungsu", "Noto Sans Myanmar", "MiSans Myanmar", "DejaVu Serif"), size: 10pt, lang: "my")',
        "#set par(justify: false, leading: 0.72em, spacing: 0.75em)",
        "",
        f'#block(width: 100%, below: 1em, inset: (bottom: 6pt), stroke: (bottom: 1pt + rgb("#2d3748")))[',
        f'  #text(size: 13pt, weight: "bold")[{_escape_typst_prose(doc.title or doc.doc_id)}]',
        f'  #linebreak()',
        f'  #text(size: 8pt, fill: luma(95))[Hybrid Layout PoC · Pages: {", ".join(str(p) for p in doc.pages)} · Blocks: {len(doc.blocks)}]',
        f"]",
        "",
    ]

    last_page: int | None = None
    for blk in doc.blocks:
        pg = blk.provenance.source_page
        if last_page is not None and pg != last_page:
            lines.append("#pagebreak(weak: true)")
        if pg != last_page:
            lines.append(f'#text(size: 7.5pt, fill: luma(120))[— Source Page {pg} —]')
            lines.append("")
            last_page = pg

        emap = {
            el.provenance.token: el
            for el in blk.elements
            if el.provenance.token
        }
        if blk.kind == ElementKind.DISPLAY_FORMULA:
            lines.append(_render_display_formula_block(blk, root_dir))
        elif blk.kind == ElementKind.TABLE:
            lines.append(_render_table_block(blk, root_dir))
        elif blk.kind == ElementKind.HEADING:
            txt = blk.translated_text if (blk.translated_text or "").strip() else blk.source_text
            body = _render_inline_text_with_elements(txt, emap, root_dir)
            lines.append(f'#block(above: 0.9em, below: 0.4em)[#text(size: 11.5pt, weight: "bold")[{body}]]')
        elif blk.kind == ElementKind.STRUCTURAL_NOTE:
            txt = blk.translated_text if (blk.translated_text or "").strip() else blk.source_text
            body = _render_inline_text_with_elements(txt, emap, root_dir)
            if body:
                lines.append(f'#text(size: 8pt, fill: luma(120))[{body}]')
        else:
            txt = blk.translated_text if (blk.translated_text or "").strip() else blk.source_text
            body = _render_inline_text_with_elements(txt, emap, root_dir)
            if body:
                lines.append(body)
        lines.append("")

    return "\n".join(lines)


def rasterize_pdf_pages_300dpi(pdf_path: Path, out_dir: Path, prefix: str) -> list[str]:
    """Rasterize every page of a compiled PDF at 300 DPI for mandatory visual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=300, alpha=False)
            png_p = out_dir / f"{prefix}_page_{i:03d}.png"
            pix.save(str(png_p))
            paths.append(str(png_p))
    return paths


def compile_hybrid_pdf(
    doc: HybridLayoutDocument,
    *,
    typ_path: Path,
    pdf_path: Path,
    root_dir: Path,
    font_paths: Sequence[str] = DEFAULT_FONT_PATHS,
    raster_dir: Path | None = None,
    raster_prefix: str | None = None,
) -> dict[str, object]:
    """Write .typ, compile .pdf with Typst, and optionally rasterize all pages at 300 DPI."""
    typ_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    typ_src = render_hybrid_document_typst(doc, root_dir=root_dir)
    typ_path.write_text(typ_src, encoding="utf-8")

    cmd = ["typst", "compile", "--root", str(root_dir)]
    for fp in font_paths:
        if Path(fp).exists():
            cmd.extend(["--font-path", str(fp)])
    cmd.extend([str(typ_path), str(pdf_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            f"Typst compilation failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    page_pngs: list[str] = []
    if raster_dir is not None:
        page_pngs = rasterize_pdf_pages_300dpi(
            pdf_path,
            raster_dir,
            raster_prefix or pdf_path.stem,
        )
    return {
        "typ_path": str(typ_path),
        "pdf_path": str(pdf_path),
        "pdf_bytes": pdf_path.stat().st_size,
        "page_pngs_300dpi": page_pngs,
    }

"""Auditable structural detectors: fractions, matrices, delimiters, scripts, and alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from processors.math_ir import MatrixDelimiter
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    ExtractionDecision,
    GlyphBox,
    VectorLine,
    union_bboxes,
)


MAX_DELIMITER_PAIRS = 200

_MATRIX_DELIM_PAIRS: dict[str, tuple[str, str]] = {
    "(": (")", MatrixDelimiter.PAREN.value),
    "[": ("]", MatrixDelimiter.BRACKET.value),
    "{": ("}", MatrixDelimiter.BRACE.value),
    "|": ("|", MatrixDelimiter.BAR.value),
    "‖": ("‖", MatrixDelimiter.DOUBLE_BAR.value),
}

_TOP_REL_CHARS = frozenset({"=", "≠", "≤", "≥", "<", ">", "≈", "≡", "∈", "∉", "⊂", "⊆", "→", "⇒", "⇔"})


@dataclass(frozen=True)
class FractionCandidate:
    """Resolved 2D fraction bar associating numerator and denominator subtrees."""

    bar: VectorLine
    bbox: tuple[float, float, float, float]
    numerator_glyphs: tuple[GlyphBox, ...]
    numerator_lines: tuple[VectorLine, ...]
    denominator_glyphs: tuple[GlyphBox, ...]
    denominator_lines: tuple[VectorLine, ...]
    consumed_glyph_ids: frozenset[str]
    consumed_line_ids: frozenset[str]
    nested_depth: int


@dataclass(frozen=True)
class MatrixCandidate:
    """Resolved 2D matrix grid with explicit row/column coordinates and empty-cell slots."""

    delim: str
    bbox: tuple[float, float, float, float]
    rows: tuple[tuple[tuple[GlyphBox, ...] | None, ...], ...]
    row_lines: tuple[tuple[VectorLine, ...], ...]
    empty_cell_coords: tuple[tuple[int, int], ...]
    consumed_glyph_ids: frozenset[str]
    consumed_line_ids: frozenset[str]
    delimiter_mode: str


def _valid_fraction_bars(
    vector_lines: Sequence[VectorLine],
    body_font_size: float,
    page_width: float,
) -> list[VectorLine]:
    max_thick = max(3.5, 0.35 * body_font_size)
    min_width = max(3.0, 0.30 * body_font_size)
    max_width = max(120.0, 0.65 * page_width)
    bars: list[VectorLine] = []
    for vl in vector_lines:
        if vl.orientation != "horizontal":
            continue
        if vl.effective_thickness > max_thick:
            continue
        if vl.aspect_ratio < 2.5:
            continue
        if vl.width < min_width or vl.width > max_width:
            continue
        bars.append(vl)
    return bars


def _is_glyph_under_bar_span(g: GlyphBox, bar: VectorLine, x_tol: float) -> bool:
    if (bar.x0 - x_tol) <= g.cx <= (bar.x1 + x_tol):
        return True
    ov = min(g.x1, bar.x1 + 0.5) - max(g.x0, bar.x0 - 0.5)
    return ov >= 0.35 * max(1.0, g.width)


def _select_bar_partitions(
    bar: VectorLine,
    glyphs: Sequence[GlyphBox],
    bars: Sequence[VectorLine],
    body_font_size: float,
) -> tuple[list[GlyphBox], list[GlyphBox], list[VectorLine], list[VectorLine]]:
    x_tol = max(1.2, 0.15 * body_font_size)
    v_reach = max(18.0, 2.2 * body_font_size)

    # First collect immediate vertical neighbors horizontally aligned with the bar
    # Stop across any intervening horizontal bar or closer comparable sibling bar (prevents stacked fraction bleed)
    above_g: list[GlyphBox] = []
    below_g: list[GlyphBox] = []
    other_bars = [ob for ob in bars if ob.line_id != bar.line_id]
    for g in glyphs:
        if not _is_glyph_under_bar_span(g, bar, x_tol):
            continue
        if 0.0 < (bar.cy - g.cy) <= v_reach:
            intervening = any(
                g.cy < ob.cy < bar.cy
                and _is_glyph_under_bar_span(g, ob, x_tol)
                and min(bar.x1, ob.x1) > max(bar.x0, ob.x0) - x_tol
                for ob in other_bars
            )
            closer_sibling = any(
                ob.cy < bar.cy
                and ob.width >= 0.85 * bar.width
                and _is_glyph_under_bar_span(g, ob, x_tol)
                and abs(g.cy - ob.cy) < abs(g.cy - bar.cy)
                for ob in other_bars
            )
            if not intervening and not closer_sibling:
                above_g.append(g)
        elif 0.0 < (g.cy - bar.cy) <= v_reach:
            intervening = any(
                bar.cy < ob.cy < g.cy
                and _is_glyph_under_bar_span(g, ob, x_tol)
                and min(bar.x1, ob.x1) > max(bar.x0, ob.x0) - x_tol
                for ob in other_bars
            )
            closer_sibling = any(
                ob.cy > bar.cy
                and ob.width >= 0.85 * bar.width
                and _is_glyph_under_bar_span(g, ob, x_tol)
                and abs(g.cy - ob.cy) < abs(g.cy - bar.cy)
                for ob in other_bars
            )
            if not intervening and not closer_sibling:
                below_g.append(g)

    # Expand to inner narrower bars contained horizontally within this bar's span
    above_bars: list[VectorLine] = []
    below_bars: list[VectorLine] = []
    for ob in bars:
        if ob.line_id == bar.line_id:
            continue
        if ob.x0 >= bar.x0 - x_tol and ob.x1 <= bar.x1 + x_tol and ob.width < bar.width - 0.3:
            if 0.0 < (bar.cy - ob.cy) <= v_reach:
                above_bars.append(ob)
            elif 0.0 < (ob.cy - bar.cy) <= v_reach:
                below_bars.append(ob)

    # Ensure outer stacked numerator/denominator glyphs of inner bars are included cleanly
    for ib_list, g_bucket in ((above_bars, above_g), (below_bars, below_g)):
        if not ib_list:
            continue
        seen_ids = {g.glyph_id for g in g_bucket}
        changed = True
        while changed:
            changed = False
            for ib in ib_list:
                for g in glyphs:
                    if g.glyph_id in seen_ids:
                        continue
                    if not _is_glyph_under_bar_span(g, ib, x_tol):
                        continue
                    if g_bucket is above_g and g.cy < bar.cy and abs(g.cy - ib.cy) <= v_reach:
                        g_bucket.append(g)
                        seen_ids.add(g.glyph_id)
                        changed = True
                    elif g_bucket is below_g and g.cy > bar.cy and abs(g.cy - ib.cy) <= v_reach:
                        g_bucket.append(g)
                        seen_ids.add(g.glyph_id)
                        changed = True

    return above_g, below_g, above_bars, below_bars


def _compute_fraction_depth(
    glyphs: Sequence[GlyphBox],
    lines: Sequence[VectorLine],
    body_font_size: float,
    page_width: float,
) -> int:
    cands, _ = detect_fraction_candidates(glyphs, lines, body_font_size, page_width)
    if not cands:
        return 0
    return 1 + max(c.nested_depth for c in cands)


def detect_fraction_candidates(
    glyphs: Sequence[GlyphBox],
    vector_lines: Sequence[VectorLine],
    body_font_size: float,
    page_width: float,
    *,
    decision_prefix: str = "frac",
) -> tuple[list[FractionCandidate], list[ExtractionDecision]]:
    """Detect top-level fraction bars (which recursively own nested sub-bars)."""
    valid_bars = _valid_fraction_bars(vector_lines, body_font_size, page_width)
    decisions: list[ExtractionDecision] = []
    if not valid_bars:
        return ([], decisions)

    # Sort widest first so outer fraction bar claims nested inner bars cleanly
    ordered_bars = sorted(valid_bars, key=lambda b: (-b.width, b.cy, b.x0))
    claimed_glyphs: set[str] = set()
    claimed_lines: set[str] = set()
    candidates: list[FractionCandidate] = []

    for idx, bar in enumerate(ordered_bars):
        if bar.line_id in claimed_lines:
            continue

        rem_glyphs = [g for g in glyphs if g.glyph_id not in claimed_glyphs]
        rem_bars = [b for b in ordered_bars if b.line_id not in claimed_lines and b.line_id != bar.line_id]
        above_g, below_g, above_bars, below_bars = _select_bar_partitions(
            bar, rem_glyphs, rem_bars, body_font_size
        )

        dec_id = f"{decision_prefix}_{idx:03d}"
        if not above_g or not below_g:
            missing = "missing_fraction_numerator" if not above_g else "missing_fraction_denominator"
            decisions.append(
                ExtractionDecision(
                    decision_id=dec_id,
                    candidate_type="fraction",
                    outcome=DecisionOutcome.REJECTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in above_g + below_g),
                    source_bboxes=(bar.bbox,),
                    evidence={
                        "bar_id": bar.line_id,
                        "aspect_ratio": round(bar.aspect_ratio, 2),
                        "bar_width": round(bar.width, 2),
                        "num_glyph_count": len(above_g),
                        "den_glyph_count": len(below_g),
                    },
                    confidence=0.15,
                    rejected_alternatives=("FractionNode",),
                    uncertainty_reason=missing,
                )
            )
            continue

        # Check for ambiguous horizontally overlapping sibling bars not nested above/below
        x_tol = max(1.0, 0.15 * body_font_size)
        conflicting = [
            ob
            for ob in rem_bars
            if min(ob.x1, bar.x1) - max(ob.x0, bar.x0) > 1.0
            and abs(ob.cy - bar.cy) <= 0.35 * body_font_size
            and ob not in above_bars
            and ob not in below_bars
        ]
        if conflicting:
            decisions.append(
                ExtractionDecision(
                    decision_id=dec_id,
                    candidate_type="fraction",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=tuple(g.glyph_id for g in above_g + below_g),
                    source_bboxes=(bar.bbox, conflicting[0].bbox),
                    evidence={"bar_id": bar.line_id, "conflicting_bar_id": conflicting[0].line_id},
                    confidence=0.25,
                    rejected_alternatives=("FractionNode",),
                    uncertainty_reason="overlapping_conflicting_fraction_bars",
                )
            )
            continue

        used_g = {g.glyph_id for g in above_g} | {g.glyph_id for g in below_g}
        used_l = {bar.line_id} | {b.line_id for b in above_bars} | {b.line_id for b in below_bars}

        # Compute nested recursion depth honestly
        num_depth = _compute_fraction_depth(above_g, above_bars, body_font_size, page_width) if above_bars else 0
        den_depth = _compute_fraction_depth(below_g, below_bars, body_font_size, page_width) if below_bars else 0
        nested_depth = max(num_depth, den_depth)

        all_boxes = [bar.bbox] + [g.bbox for g in above_g] + [g.bbox for g in below_g]
        cand_bbox = union_bboxes(all_boxes)
        candidates.append(
            FractionCandidate(
                bar=bar,
                bbox=cand_bbox,
                numerator_glyphs=tuple(sorted(above_g, key=lambda g: (g.cy, g.x0))),
                numerator_lines=tuple(above_bars),
                denominator_glyphs=tuple(sorted(below_g, key=lambda g: (g.cy, g.x0))),
                denominator_lines=tuple(below_bars),
                consumed_glyph_ids=frozenset(used_g),
                consumed_line_ids=frozenset(used_l),
                nested_depth=nested_depth,
            )
        )
        claimed_glyphs.update(used_g)
        claimed_lines.update(used_l)
        decisions.append(
            ExtractionDecision(
                decision_id=dec_id,
                candidate_type="fraction",
                outcome=DecisionOutcome.ACCEPTED.value,
                source_glyph_ids=tuple(sorted(used_g)),
                source_bboxes=(cand_bbox,),
                evidence={
                    "bar_id": bar.line_id,
                    "aspect_ratio": round(bar.aspect_ratio, 2),
                    "bar_width": round(bar.width, 2),
                    "num_glyph_count": len(above_g),
                    "den_glyph_count": len(below_g),
                    "nested_depth": nested_depth,
                },
                confidence=0.92,
                constructed_node_type="FractionNode",
                validation_status="pending_builder",
            )
        )

    return candidates, decisions


def _cluster_rows_by_y(glyphs: Sequence[GlyphBox], body_sz: float) -> list[list[GlyphBox]]:
    if not glyphs:
        return []
    ordered = sorted(glyphs, key=lambda g: (g.cy, g.x0))
    rows: list[list[GlyphBox]] = [[ordered[0]]]
    tol = max(4.0, 0.52 * body_sz)
    for g in ordered[1:]:
        cur_cy = sum(x.cy for x in rows[-1]) / len(rows[-1])
        if abs(g.cy - cur_cy) <= tol:
            rows[-1].append(g)
        else:
            rows.append([g])
    for r in rows:
        r.sort(key=lambda g: g.x0)
    return rows


def _group_row_into_cells(row_glyphs: Sequence[GlyphBox], body_sz: float) -> list[list[GlyphBox]]:
    if not row_glyphs:
        return []
    ordered = sorted(row_glyphs, key=lambda g: g.x0)
    cells: list[list[GlyphBox]] = [[ordered[0]]]
    cell_gap_thresh = max(4.5, 0.45 * body_sz)
    for g in ordered[1:]:
        prev_x1 = max(x.x1 for x in cells[-1])
        if (g.x0 - prev_x1) <= cell_gap_thresh:
            cells[-1].append(g)
        else:
            cells.append([g])
    return cells


def _build_matrix_grid(
    interior_glyphs: Sequence[GlyphBox],
    body_sz: float,
) -> tuple[
    tuple[tuple[tuple[GlyphBox, ...] | None, ...], ...] | None,
    tuple[tuple[int, int], ...],
    dict[str, Any],
    str | None,
]:
    """Cluster interior matrix glyphs into an R x C grid with explicit empty cells."""
    rows_raw = _cluster_rows_by_y(interior_glyphs, body_sz)
    if len(rows_raw) < 2:
        return (None, (), {"row_count": len(rows_raw)}, "insufficient_matrix_rows")

    # Verify vertical row spacing uniformity when >= 3 rows
    row_cys = [sum(g.cy for g in r) / len(r) for r in rows_raw]
    row_gaps = [row_cys[i + 1] - row_cys[i] for i in range(len(row_cys) - 1)]
    if any(gap <= 0.6 * body_sz for gap in row_gaps):
        return (None, (), {"row_gaps": row_gaps}, "overlapping_matrix_rows")
    if len(row_gaps) >= 2:
        min_g = min(row_gaps)
        max_g = max(row_gaps)
        if min_g > 0 and (max_g / min_g) > 1.85:
            return (None, (), {"row_gaps": [round(x, 2) for x in row_gaps]}, "inconsistent_row_spacing")

    row_cells = [_group_row_into_cells(r, body_sz) for r in rows_raw]
    all_cells = [cell for rc in row_cells for cell in rc]
    cell_intervals = sorted(
        [(min(g.x0 for g in c), max(g.x1 for g in c), c) for c in all_cells],
        key=lambda item: item[0],
    )

    # Cluster overlapping x-intervals into column bands (respecting minimum inter-column whitespace)
    col_bands: list[list[float]] = []  # [min_x0, max_x1]
    col_tol = max(1.5, 0.22 * body_sz)
    for x0, x1, _ in cell_intervals:
        placed = False
        for band in col_bands:
            if x0 <= band[1] + col_tol and x1 >= band[0] - col_tol:
                band[0] = min(band[0], x0)
                band[1] = max(band[1], x1)
                placed = True
                break
        if not placed:
            col_bands.append([x0, x1])
    col_bands.sort(key=lambda b: b[0])

    num_rows = len(row_cells)
    num_cols = len(col_bands)
    if num_cols == 0:
        return (None, (), {"row_count": num_rows}, "no_matrix_columns")

    grid: list[list[tuple[GlyphBox, ...] | None]] = [[None for _ in range(num_cols)] for _ in range(num_rows)]
    for r_idx, r_cell_list in enumerate(row_cells):
        for cell in r_cell_list:
            cx0 = min(g.x0 for g in cell)
            cx1 = max(g.x1 for g in cell)
            matched_cols = [
                c_idx
                for c_idx, (bx0, bx1) in enumerate(col_bands)
                if min(cx1, bx1 + col_tol) - max(cx0, bx0 - col_tol) > 0
            ]
            if len(matched_cols) != 1:
                return (
                    None,
                    (),
                    {"row": r_idx, "matched_cols": matched_cols, "num_cols": num_cols},
                    "ambiguous_cell_column_alignment",
                )
            c_idx = matched_cols[0]
            if grid[r_idx][c_idx] is not None:
                return (
                    None,
                    (),
                    {"row": r_idx, "col": c_idx},
                    "multiple_cells_same_grid_slot",
                )
            grid[r_idx][c_idx] = tuple(cell)

    # Record explicit empty cell coordinates with verified row & column neighbors
    empty_coords: list[tuple[int, int]] = []
    for r_idx in range(num_rows):
        row_has_data = any(grid[r_idx][c] is not None for c in range(num_cols))
        if not row_has_data:
            return (None, (), {"empty_row": r_idx}, "empty_matrix_row")
        for c_idx in range(num_cols):
            if grid[r_idx][c_idx] is None:
                col_has_data = any(grid[rr][c_idx] is not None for rr in range(num_rows))
                if not col_has_data:
                    return (None, (), {"empty_col": c_idx}, "empty_matrix_column")
                empty_coords.append((r_idx, c_idx))

    frozen_grid = tuple(tuple(row) for row in grid)
    return (
        frozen_grid,
        tuple(empty_coords),
        {
            "rows": num_rows,
            "cols": num_cols,
            "row_gaps": [round(g, 2) for g in row_gaps],
            "empty_cell_coords": empty_coords,
        },
        None,
    )


def detect_matrix_candidates(
    glyphs: Sequence[GlyphBox],
    vector_lines: Sequence[VectorLine],
    body_font_size: float,
    *,
    decision_prefix: str = "mat",
) -> tuple[list[MatrixCandidate], list[ExtractionDecision]]:
    """Detect delimited or delimiter-free multi-row matrices with explicit empty cells."""
    candidates: list[MatrixCandidate] = []
    decisions: list[ExtractionDecision] = []
    claimed_glyphs: set[str] = set()

    # Phase 1: Delimiter-enclosed matrix detection (handles both tall-bbox and OpenType extensible delimiters)
    opens = sorted(
        [g for g in glyphs if g.text in _MATRIX_DELIM_PAIRS],
        key=lambda g: g.x0,
    )
    closes_all = sorted(
        [g for g in glyphs if any(g.text == pair[0] for pair in _MATRIX_DELIM_PAIRS.values())],
        key=lambda g: g.x0,
    )

    seq = 0
    pairs_checked = 0
    for op in opens:
        if op.glyph_id in claimed_glyphs:
            continue
        if pairs_checked >= MAX_DELIMITER_PAIRS:
            decisions.append(
                ExtractionDecision(
                    decision_id=f"{decision_prefix}_guard",
                    candidate_type="resource_guard",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=(op.glyph_id,),
                    source_bboxes=(op.bbox,),
                    evidence={"pairs_checked": pairs_checked, "max_delimiter_pairs": MAX_DELIMITER_PAIRS},
                    confidence=0.15,
                    rejected_alternatives=("MatrixNode",),
                    uncertainty_reason="complexity_guard_exceeded_max_delimiter_pairs",
                )
            )
            break
        close_char, delim_kind = _MATRIX_DELIM_PAIRS[op.text]
        close_matches = []
        for cl in closes_all:
            pairs_checked += 1
            if pairs_checked > MAX_DELIMITER_PAIRS:
                break
            if (
                cl.glyph_id not in claimed_glyphs
                and cl.text == close_char
                and cl.x0 > op.x1 - 0.2
                and (
                    abs(cl.baseline_y - op.baseline_y) <= max(3.5, 0.35 * body_font_size)
                    or (cl.y0 <= op.y1 + 2.0 and cl.y1 >= op.y0 - 2.0)
                )
            ):
                close_matches.append(cl)
        if pairs_checked > MAX_DELIMITER_PAIRS:
            decisions.append(
                ExtractionDecision(
                    decision_id=f"{decision_prefix}_guard",
                    candidate_type="resource_guard",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=(op.glyph_id,),
                    source_bboxes=(op.bbox,),
                    evidence={"pairs_checked": pairs_checked, "max_delimiter_pairs": MAX_DELIMITER_PAIRS},
                    confidence=0.15,
                    rejected_alternatives=("MatrixNode",),
                    uncertainty_reason="complexity_guard_exceeded_max_delimiter_pairs",
                )
            )
            break
        if not close_matches:
            continue
        # Test nearest matching closing delimiter first
        cl = min(close_matches, key=lambda c: c.x0 - op.x1)

        # Distinguish tall delimiters vs bottom/center-baseline extensible math delimiters
        is_tall = op.height >= 1.65 * body_font_size and cl.height >= 1.65 * body_font_size
        if is_tall:
            v_lo = min(op.y0, cl.y0) - 0.35 * body_font_size
            v_hi = max(op.y1, cl.y1) + 0.35 * body_font_size
            mode = "tall_delimiter_bbox"
        else:
            if not (op.is_math_font and cl.is_math_font):
                continue
            v_lo = min(op.y0, cl.y0) - 6.0 * body_font_size
            v_hi = max(op.y1, cl.y1) + 1.5 * body_font_size
            mode = "opentype_math_extensible_delimiter"

        interior = [
            g
            for g in glyphs
            if g.glyph_id not in claimed_glyphs
            and g.glyph_id != op.glyph_id
            and g.glyph_id != cl.glyph_id
            and g.cx > op.x1 - 0.3
            and g.cx < cl.x0 + 0.3
            and g.y0 >= v_lo
            and g.y1 <= v_hi
        ]
        if len(interior) < 2:
            continue

        # Must span >= 2 distinct vertical rows to be a matrix candidate (excludes (a, b) or [0, 1))
        test_rows = _cluster_rows_by_y(interior, body_font_size)
        if len(test_rows) < 2:
            continue

        dec_id = f"{decision_prefix}_{seq:03d}"
        seq += 1
        grid, empty_coords, ev, err_reason = _build_matrix_grid(interior, body_font_size)
        ev["delimiter"] = delim_kind
        ev["delimiter_mode"] = mode

        used_ids = frozenset([op.glyph_id, cl.glyph_id] + [g.glyph_id for g in interior])
        cand_bbox = union_bboxes([op.bbox, cl.bbox] + [g.bbox for g in interior])

        if grid is None:
            decisions.append(
                ExtractionDecision(
                    decision_id=dec_id,
                    candidate_type="matrix",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=tuple(sorted(used_ids)),
                    source_bboxes=(cand_bbox,),
                    evidence=ev,
                    confidence=0.25,
                    rejected_alternatives=("MatrixNode",),
                    uncertainty_reason=err_reason or "ambiguous_matrix_structure",
                )
            )
            continue

        row_lines = tuple(() for _ in grid)
        candidates.append(
            MatrixCandidate(
                delim=delim_kind,
                bbox=cand_bbox,
                rows=grid,
                row_lines=row_lines,
                empty_cell_coords=empty_coords,
                consumed_glyph_ids=used_ids,
                consumed_line_ids=frozenset(),
                delimiter_mode=mode,
            )
        )
        claimed_glyphs.update(used_ids)
        decisions.append(
            ExtractionDecision(
                decision_id=dec_id,
                candidate_type="matrix",
                outcome=DecisionOutcome.ACCEPTED.value,
                source_glyph_ids=tuple(sorted(used_ids)),
                source_bboxes=(cand_bbox,),
                evidence=ev,
                confidence=0.90,
                constructed_node_type="MatrixNode",
                validation_status="pending_builder",
            )
        )

    # Phase 2: Delimiter-free (none) matrix grid check only on remaining un-claimed glyphs
    rem_glyphs = [g for g in glyphs if g.glyph_id not in claimed_glyphs]
    rem_rows = _cluster_rows_by_y(rem_glyphs, body_font_size)
    if not candidates and len(rem_rows) >= 2 and not vector_lines:
        # Exclude aligned equations (multiple rows each carrying top-level relation symbols)
        rel_rows = sum(1 for r in rem_rows if any(g.text in _TOP_REL_CHARS for g in r))
        if rel_rows == 0:
            row_cell_lists = [_group_row_into_cells(r, body_font_size) for r in rem_rows]
            # Only treat delimiter-free glyphs as a matrix when every row has >= 2 distinct columns
            if all(len(rc) >= 2 for rc in row_cell_lists):
                grid, empty_coords, ev, err_reason = _build_matrix_grid(rem_glyphs, body_font_size)
                if grid is not None and len(grid[0]) >= 2:
                    used_ids = frozenset(g.glyph_id for g in rem_glyphs)
                    cand_bbox = union_bboxes([g.bbox for g in rem_glyphs])
                    ev["delimiter"] = MatrixDelimiter.NONE.value
                    ev["delimiter_mode"] = "delimiter_free_grid"
                    candidates.append(
                        MatrixCandidate(
                            delim=MatrixDelimiter.NONE.value,
                            bbox=cand_bbox,
                            rows=grid,
                            row_lines=tuple(() for _ in grid),
                            empty_cell_coords=empty_coords,
                            consumed_glyph_ids=used_ids,
                            consumed_line_ids=frozenset(),
                            delimiter_mode="delimiter_free_grid",
                        )
                    )
                    decisions.append(
                        ExtractionDecision(
                            decision_id=f"{decision_prefix}_{seq:03d}",
                            candidate_type="matrix",
                            outcome=DecisionOutcome.ACCEPTED.value,
                            source_glyph_ids=tuple(sorted(used_ids)),
                            source_bboxes=(cand_bbox,),
                            evidence=ev,
                            confidence=0.78,
                            constructed_node_type="MatrixNode",
                            validation_status="pending_builder",
                        )
                    )
                elif err_reason:
                    decisions.append(
                        ExtractionDecision(
                            decision_id=f"{decision_prefix}_{seq:03d}",
                            candidate_type="matrix",
                            outcome=DecisionOutcome.AMBIGUOUS.value,
                            source_glyph_ids=tuple(sorted(g.glyph_id for g in rem_glyphs)),
                            source_bboxes=(union_bboxes([g.bbox for g in rem_glyphs]),),
                            evidence=ev,
                            confidence=0.20,
                            rejected_alternatives=("MatrixNode",),
                            uncertainty_reason=err_reason,
                        )
                    )

    return candidates, decisions


def detect_aligned_equation_lines(
    glyphs: Sequence[GlyphBox],
    vector_lines: Sequence[VectorLine],
    body_font_size: float,
    *,
    decision_prefix: str = "align",
) -> tuple[list[list[GlyphBox]] | None, list[ExtractionDecision]]:
    """Detect whether a multi-line display region forms an aligned system of equations."""
    if not glyphs:
        return (None, [])

    rows = _cluster_rows_by_y(glyphs, body_font_size)
    # Exclude regions whose rows belong to a fraction bar vertical stack
    if len(rows) < 2:
        return (None, [])

    # Check if each row carries a top-level relation operator at an aligned x position
    rel_xs: list[float] = []
    tagged_rows = 0
    for row in rows:
        row_rels = [g.cx for g in row if g.text in _TOP_REL_CHARS]
        if len(row_rels) != 1:
            return (None, [])
        rel_xs.append(row_rels[0])
        sr = sorted(row, key=lambda g: g.x0)
        if len(sr) >= 3 and sr[-1].text == ")" and sr[-3].text == "(" and sr[-2].text.isdigit():
            if len(sr) == 3 or (sr[-3].x0 - sr[-4].x1) >= 0.45 * body_font_size:
                tagged_rows += 1

    # Two rows that each carry independent equation tags `(1)` and `(2)` are separate equations
    if tagged_rows >= 2:
        return (
            None,
            [
                ExtractionDecision(
                    decision_id=f"{decision_prefix}_000",
                    candidate_type="aligned_equations",
                    outcome=DecisionOutcome.REJECTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in glyphs),
                    source_bboxes=(union_bboxes([g.bbox for g in glyphs]),),
                    evidence={"row_count": len(rows), "tagged_rows": tagged_rows},
                    confidence=0.90,
                    rejected_alternatives=("AlignedEquationsNode",),
                    uncertainty_reason="independent_equation_tags_present",
                )
            ],
        )

    rel_spread = max(rel_xs) - min(rel_xs)
    align_tol = max(8.0, 0.90 * body_font_size)
    row_cys = [sum(g.cy for g in r) / len(r) for r in rows]
    v_gaps = [row_cys[i + 1] - row_cys[i] for i in range(len(row_cys) - 1)]

    if rel_spread <= align_tol and max(v_gaps) <= 2.4 * body_font_size:
        dec = ExtractionDecision(
            decision_id=f"{decision_prefix}_000",
            candidate_type="aligned_equations",
            outcome=DecisionOutcome.ACCEPTED.value,
            source_glyph_ids=tuple(g.glyph_id for g in glyphs),
            source_bboxes=(union_bboxes([g.bbox for g in glyphs]),),
            evidence={
                "line_count": len(rows),
                "relation_x_spread": round(rel_spread, 2),
                "vertical_gaps": [round(v, 2) for v in v_gaps],
            },
            confidence=0.88,
            constructed_node_type="AlignedEquationsNode",
            validation_status="pending_builder",
        )
        return (rows, [dec])

    dec = ExtractionDecision(
        decision_id=f"{decision_prefix}_000",
        candidate_type="aligned_equations",
        outcome=DecisionOutcome.AMBIGUOUS.value,
        source_glyph_ids=tuple(g.glyph_id for g in glyphs),
        source_bboxes=(union_bboxes([g.bbox for g in glyphs]),),
        evidence={
            "line_count": len(rows),
            "relation_x_spread": round(rel_spread, 2),
            "vertical_gaps": [round(v, 2) for v in v_gaps],
        },
        confidence=0.30,
        rejected_alternatives=("AlignedEquationsNode",),
        uncertainty_reason="unaligned_multiline_relations",
    )
    return (None, [dec])

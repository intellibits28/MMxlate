"""Conservative font-verified CMEX10 multi-piece vertical stack and paired delimiter assembly."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from processors.math_extraction_poc.models import (
    DecisionOutcome,
    ExtractionDecision,
    GlyphBox,
    union_bboxes,
)


_STACK_PIECES: dict[str, tuple[str, str]] = {
    "\uf8ee": ("[", "top"),
    "\uf8ef": ("[", "extender"),
    "\uf8f0": ("[", "bottom"),
    "\uf8f9": ("]", "top"),
    "\uf8fa": ("]", "extender"),
    "\uf8fb": ("]", "bottom"),
    "\uf8eb": ("(", "top"),
    "\uf8ec": ("(", "extender"),
    "\uf8ed": ("(", "bottom"),
    "\uf8f6": (")", "top"),
    "\uf8f7": (")", "extender"),
    "\uf8f8": (")", "bottom"),
}

_PAIRED_TALL_OPENS: dict[str, tuple[str, str, str]] = {
    "\x12": ("\x13", "(", ")"),
    "\x10": ("\x11", "(", ")"),
    "\x14": ("\x15", "[", "]"),
    "\x16": ("\x17", "[", "]"),
}

_PAIRED_TALL_CLOSERS = frozenset({"\x13", "\x11", "\x15", "\x17"})


def is_cmex10_font(font_name: str) -> bool:
    """Return True iff the stripped PDF font name belongs to Computer Modern Extension (CMEX)."""
    if not font_name:
        return False
    base = font_name.lower().split("+", 1)[-1]
    return base.startswith("cmex")


def _cluster_x_columns(pieces: Sequence[GlyphBox], body_font_size: float) -> list[list[GlyphBox]]:
    x_tol = max(2.2, 0.28 * body_font_size)
    columns: list[list[GlyphBox]] = []
    col_cxs: list[float] = []
    for g in sorted(pieces, key=lambda item: (item.cx, item.y0)):
        best_idx = -1
        best_dx = x_tol + 1.0
        for idx, cx in enumerate(col_cxs):
            dx = abs(g.cx - cx)
            if dx <= x_tol and dx < best_dx:
                best_dx = dx
                best_idx = idx
        if best_idx >= 0:
            columns[best_idx].append(g)
            col_cxs[best_idx] = sum(x.cx for x in columns[best_idx]) / len(columns[best_idx])
        else:
            columns.append([g])
            col_cxs.append(g.cx)
    for col in columns:
        col.sort(key=lambda item: item.y0)
    return columns


def _split_vertical_stacks(col_pieces: Sequence[GlyphBox], body_font_size: float) -> list[list[GlyphBox]]:
    max_v_gap = max(8.0, 0.90 * body_font_size)
    stacks: list[list[GlyphBox]] = []
    cur: list[GlyphBox] = []
    for g in col_pieces:
        if not cur:
            cur.append(g)
            continue
        prev = cur[-1]
        prev_role = _STACK_PIECES[prev.text][1]
        v_gap = g.y0 - prev.y1
        if prev_role == "bottom" or v_gap > max_v_gap:
            stacks.append(cur)
            cur = [g]
        else:
            cur.append(g)
    if cur:
        stacks.append(cur)
    return stacks


def _validate_vertical_stack(
    cluster: Sequence[GlyphBox],
    body_font_size: float,
) -> tuple[str | None, str | None]:
    """Validate strict top -> extender* -> bottom invariants. Returns (delim_char, error_reason)."""
    if len(cluster) < 2:
        piece_role = _STACK_PIECES[cluster[0].text][1]
        if piece_role == "extender":
            return (None, "orphan_cmex_extender")
        return (None, "incomplete_cmex_stack")

    kinds = {_STACK_PIECES[g.text][0] for g in cluster}
    if len(kinds) != 1:
        return (None, "mixed_cmex_stack_delimiters")

    delim_char = next(iter(kinds))
    roles = [_STACK_PIECES[g.text][1] for g in cluster]
    if roles[0] != "top" or roles[-1] != "bottom" or any(r != "extender" for r in roles[1:-1]):
        return (None, "incomplete_cmex_stack")

    # Verify x-alignment across the entire assembled cluster (tighter guard against drifted glyphs)
    cxs = [g.cx for g in cluster]
    if (max(cxs) - min(cxs)) > max(3.0, 0.35 * body_font_size):
        return (None, "misaligned_cmex_stack_pieces")

    font_sizes = [g.font_size for g in cluster]
    if max(font_sizes) / max(0.5, min(font_sizes)) > 1.25:
        return (None, "inconsistent_cmex_stack_font_size")

    bb = union_bboxes([g.bbox for g in cluster])
    if (bb[3] - bb[1]) < 1.5 * body_font_size:
        return (None, "cmex_stack_height_below_threshold")

    return (delim_char, None)


def assemble_cmex_delimiters(
    glyphs: Sequence[GlyphBox],
    body_font_size: float,
    *,
    decision_prefix: str = "cmex",
) -> tuple[tuple[GlyphBox, ...], list[ExtractionDecision]]:
    """Conservatively assemble font-verified CMEX10 multi-piece stacks & paired tall delimiters.

    Any incomplete, orphan, misaligned, mixed, or non-CMEX piece is left untouched as raw
    PUA/control glyphs so the fail-closed Phase 1 gate rejects the region with preserved source.
    """
    if not glyphs:
        return ((), [])

    decisions: list[ExtractionDecision] = []
    seq = 0
    replaced_first: dict[str, GlyphBox] = {}
    consumed_ids: set[str] = set()
    known_glyph_ids: set[str] = {g.glyph_id for g in glyphs if isinstance(g.glyph_id, str) and g.glyph_id}

    # 1. Multi-piece vertical stacks (`\uf8ee..\uf8fb`) in verified CMEX fonts only
    cmex_stack_glyphs = [
        g for g in glyphs if is_cmex10_font(g.font_name) and g.text in _STACK_PIECES
    ]
    for col in _cluster_x_columns(cmex_stack_glyphs, body_font_size):
        for cluster in _split_vertical_stacks(col, body_font_size):
            delim_char, err_reason = _validate_vertical_stack(cluster, body_font_size)
            bb = union_bboxes([g.bbox for g in cluster])
            dec_id = f"{decision_prefix}_st_{seq:03d}"
            seq += 1
            if delim_char is None:
                decisions.append(
                    ExtractionDecision(
                        decision_id=dec_id,
                        candidate_type="cmex_delimiter",
                        outcome=DecisionOutcome.AMBIGUOUS.value,
                        source_glyph_ids=tuple(g.glyph_id for g in cluster),
                        source_bboxes=(bb,),
                        evidence={
                            "mode": "vertical_stack",
                            "piece_count": len(cluster),
                            "raw_chars": "".join(g.text for g in cluster),
                            "font_name": cluster[0].font_name,
                        },
                        confidence=0.15,
                        rejected_alternatives=("MatrixDelimiter",),
                        validation_status="rejected_incomplete_cmex",
                        uncertainty_reason=err_reason or "incomplete_cmex_stack",
                    )
                )
                continue

            head = cluster[0]
            tail = cluster[-1]
            stack_gid = f"{head.glyph_id}_cmex_stack"
            if stack_gid in known_glyph_ids:
                decisions.append(
                    ExtractionDecision(
                        decision_id=dec_id,
                        candidate_type="cmex_delimiter",
                        outcome=DecisionOutcome.AMBIGUOUS.value,
                        source_glyph_ids=tuple(g.glyph_id for g in cluster),
                        source_bboxes=(bb,),
                        evidence={"mode": "vertical_stack", "colliding_glyph_id": stack_gid},
                        confidence=0.15,
                        rejected_alternatives=("DelimitedGlyph",),
                        validation_status="rejected_glyph_id_collision",
                        uncertainty_reason="cmex_stack_glyph_id_collision",
                    )
                )
                continue
            known_glyph_ids.add(stack_gid)
            assembled = GlyphBox(
                glyph_id=stack_gid,
                text=delim_char,
                bbox=bb,
                baseline_y=tail.baseline_y,
                font_size=head.font_size,
                font_name=head.font_name,
                font_flags=head.font_flags,
                page_number=head.page_number,
                reading_order=head.reading_order,
                line_dir=head.line_dir,
                block_id=head.block_id,
                source_text="".join(p.text for p in cluster),
            )
            replaced_first[head.glyph_id] = assembled
            for p in cluster[1:]:
                consumed_ids.add(p.glyph_id)
            decisions.append(
                ExtractionDecision(
                    decision_id=dec_id,
                    candidate_type="cmex_delimiter",
                    outcome=DecisionOutcome.ACCEPTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in cluster),
                    source_bboxes=(bb,),
                    evidence={
                        "mode": "vertical_stack",
                        "delimiter": delim_char,
                        "piece_count": len(cluster),
                        "font_name": head.font_name,
                    },
                    confidence=0.93,
                    constructed_node_type="DelimitedGlyph",
                    validation_status="assembled_cmex",
                )
            )

    # 2. Paired tall single-glyph control delimiters (`\x12`/`\x13`, etc.) in verified CMEX fonts only
    cmex_opens = sorted(
        [g for g in glyphs if is_cmex10_font(g.font_name) and g.text in _PAIRED_TALL_OPENS],
        key=lambda g: g.x0,
    )
    cmex_closes = sorted(
        [g for g in glyphs if is_cmex10_font(g.font_name) and g.text in _PAIRED_TALL_CLOSERS],
        key=lambda g: g.x0,
    )
    used_close_ids: set[str] = set()
    used_open_ids: set[str] = set()
    base_tol = max(4.5, 0.45 * body_font_size)

    for op in cmex_opens:
        expected_close_raw, open_ascii, close_ascii = _PAIRED_TALL_OPENS[op.text]
        candidates: list[GlyphBox] = []
        for cl in cmex_closes:
            if cl.glyph_id in used_close_ids or cl.text != expected_close_raw:
                continue
            if cl.x0 <= op.x1 - 0.5:
                continue
            ov_y = min(op.y1, cl.y1) - max(op.y0, cl.y0)
            min_h = max(1.0, min(op.height, cl.height))
            if abs(op.baseline_y - cl.baseline_y) <= base_tol or (ov_y >= 0.5 * min_h):
                if max(op.font_size, cl.font_size) / max(0.5, min(op.font_size, cl.font_size)) <= 1.25:
                    candidates.append(cl)
        if not candidates:
            continue
        cl = min(candidates, key=lambda c: c.x0 - op.x1)
        used_open_ids.add(op.glyph_id)
        used_close_ids.add(cl.glyph_id)
        replaced_first[op.glyph_id] = replace(op, text=open_ascii, source_text=op.text)
        replaced_first[cl.glyph_id] = replace(cl, text=close_ascii, source_text=cl.text)
        decisions.append(
            ExtractionDecision(
                decision_id=f"{decision_prefix}_pr_{seq:03d}",
                candidate_type="cmex_delimiter",
                outcome=DecisionOutcome.ACCEPTED.value,
                source_glyph_ids=(op.glyph_id, cl.glyph_id),
                source_bboxes=(op.bbox, cl.bbox),
                evidence={
                    "mode": "paired_tall_glyph",
                    "open": open_ascii,
                    "close": close_ascii,
                    "font_name": op.font_name,
                },
                confidence=0.92,
                constructed_node_type="DelimitedGlyphPair",
                validation_status="assembled_cmex",
            )
        )
        seq += 1

    # Flag any unpaired CMEX tall open/close control glyph conservatively (leave raw so gate rejects)
    for orphan in cmex_opens + cmex_closes:
        if orphan.glyph_id in used_open_ids or orphan.glyph_id in used_close_ids:
            continue
        decisions.append(
            ExtractionDecision(
                decision_id=f"{decision_prefix}_unp_{seq:03d}",
                candidate_type="cmex_delimiter",
                outcome=DecisionOutcome.AMBIGUOUS.value,
                source_glyph_ids=(orphan.glyph_id,),
                source_bboxes=(orphan.bbox,),
                evidence={
                    "mode": "paired_tall_glyph",
                    "raw_codepoint": f"U+{ord(orphan.text):04X}",
                    "font_name": orphan.font_name,
                },
                confidence=0.15,
                rejected_alternatives=("DelimitedGlyphPair",),
                validation_status="rejected_unpaired_cmex",
                uncertainty_reason="unpaired_cmex_tall_delimiter",
            )
        )
        seq += 1

    out_glyphs: list[GlyphBox] = []
    for g in glyphs:
        if g.glyph_id in consumed_ids:
            continue
        if g.glyph_id in replaced_first:
            out_glyphs.append(replaced_first[g.glyph_id])
        else:
            out_glyphs.append(g)
    return (tuple(out_glyphs), decisions)

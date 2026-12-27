"""Stage 15 C5a isolated PoC signed-exponent integrity guard.

Implements Gate B-approved specification (Draft v4 + rev3-rev8) with ZERO tuning:
- DEC-C01 / UI-04: explicit BaselineContext input contract + 6 fail-closed rules.
- OD-2 / M2 + UI-05: read-only MappingProxyType glyph_lookup with Layer 2 uniqueness
  checks and Option A interior-dot rule (`^[0-9]+(\\.[0-9]+)?$` for B1 base; dot
  strictly forbidden in exp).
- rev5 / rev6 Gate 3 partial threshold adoption (FB-SMALL + FB-BODY; deadzone 0.03
  across all 3 bands; G_BS_MAX, G_SE_MAX, G_DD_MIN, G_DD_MAX, and FB-LARGE positive
  calibration remain DEFERRED -> fail-closed AMBIGUOUS).
- OD-4 Option B: intercepted candidates return fail-closed AMBIGUOUS (zero native
  AST acceptance, zero BinaryOpNode(SUB|ADD) emission).
- OD-5 / DEC-C02: raised U+002B -> AMBIGUOUS (never ADD); U+207A stays Pass 2 only.
- DEC-C03 / DEC-C04 / OD-3: symbolic/B2 bases -> AMBIGUOUS (never REJECTED).

Strictly isolated PoC — NOT integrated into production modules (Gate E prohibited).
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from processors.math_extraction_poc.models import DecisionOutcome, GlyphBox

# Exact C5a sign code points (DEC-C02: U+207A intentionally EXCLUDED — Pass 2 only).
C5A_SIGN_CHARS: frozenset[str] = frozenset({"\u2212", "\u002d", "\u002b"})

# UI-05 Option A (rev7, Owner 2026-12-26): interior dot allowed in B1 base, forbidden in exp.
B1_BASE_RE: re.Pattern[str] = re.compile(r"^[0-9]+(\.[0-9]+)?$")
B1_EXP_RE: re.Pattern[str] = re.compile(r"^[0-9]+$")

# Gate 3 partially adopted OD-1 thresholds (rev5 / rev6, unit = ratio_to_font_size_eff_base).
# DO NOT TUNE against the frozen Gate C holdout.
ADOPTED_FB_SMALL_BODY_PARAMS: Mapping[str, float] = MappingProxyType(
    {
        "S_MAX_RATIO": 0.931,
        "S_DIFF_MAX": 0.05,
        "R_MIN_BASE": 0.1407,
        "R_MIN_CY": 0.0242,
        "H_TALL_RATIO": 1.7068,
        "R_MAX_BASE": 0.6613,
        "ALIGN_BASE_TOL": 0.05,
        "G_BS_MIN": -0.072,
        "G_SE_MIN": -0.1099,
    }
)
ADOPTED_BASELINE_JITTER_DEADZONE: float = 0.03  # Adopted across ALL 3 bands (Row 4 pass-through).

# Deferred OD-1 parameters (rev5 / rev6 — remain None / DEFERRED).
DEFERRED_OD1_PARAMS: tuple[str, ...] = ("G_BS_MAX", "G_SE_MAX", "G_DD_MIN", "G_DD_MAX")


class SignedExponentError(Exception):
    """Fail-closed exception carrying a DecisionOutcome and structured audit evidence."""

    def __init__(
        self,
        outcome: str,
        reason: str,
        candidate_type: str = "signed_exponent",
        evidence: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason
        self.candidate_type = candidate_type
        self.evidence = dict(evidence or {})


@dataclass(frozen=True)
class BaselineContext:
    """Explicit DEC-C01 / UI-04 baseline context scoped to one structural boundary."""

    state: str  # "VALID_EXPLICIT" | "MISSING" | "INCOMPLETE" | "UNRELIABLE"
    baseline_y: float | None
    ref_font_size: float | None
    post_coalesce_main_item_count: int
    structural_context_kind: str
    reason: str | None = None


@dataclass(frozen=True)
class C5aCheckpointResult:
    """Deterministic outcome from evaluating Draft v4 §11.2 at one sign position."""

    action: str  # "PASS_THROUGH" | "FAIL_CLOSED"
    outcome: str | None
    rule_id: str
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


def classify_font_band(font_size_eff: float) -> str:
    """Classify effective base font size into Gate 3 calibration font bands."""
    if not math.isfinite(font_size_eff) or font_size_eff <= 0.0:
        return "FB-TRANS"
    if font_size_eff <= 8.0:
        return "FB-SMALL"
    if 9.0 <= font_size_eff <= 11.0:
        return "FB-BODY"
    if font_size_eff >= 14.0:
        return "FB-LARGE"
    return "FB-TRANS"


def build_glyph_lookup(glyphs: Sequence[GlyphBox]) -> Mapping[str, GlyphBox]:
    """Build immutable OD-2 M2 glyph_lookup enforcing UI-05 Layer 2 uniqueness."""
    lookup: dict[str, GlyphBox] = {}
    for g in glyphs:
        gid = getattr(g, "glyph_id", None)
        if not isinstance(gid, str) or not gid:
            raise SignedExponentError(
                DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                "missing_glyph_id",
                "glyph_lookup",
            )
        if gid in lookup:
            raise SignedExponentError(
                DecisionOutcome.AMBIGUOUS.value,
                "duplicate_glyph_id_in_region",
                "glyph_lookup",
                {"glyph_id": gid},
            )
        lookup[gid] = g
    return MappingProxyType(lookup)


def _is_finite_bbox(bb: Any) -> bool:
    if not isinstance(bb, (tuple, list)) or len(bb) != 4:
        return False
    x0, y0, x1, y1 = bb
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in (x0, y0, x1, y1)):
        return False
    return float(x1) >= float(x0) and float(y1) >= float(y0)


def _is_valid_geom(item: Any) -> bool:
    if item is None:
        return False
    bb = getattr(item, "bbox", None)
    by = getattr(item, "baseline_y", None)
    fs = getattr(item, "font_size", None)
    return (
        _is_finite_bbox(bb)
        and isinstance(by, (int, float))
        and math.isfinite(float(by))
        and isinstance(fs, (int, float))
        and math.isfinite(float(fs))
        and float(fs) > 0.0
    )


def _is_valid_glyph_geom(g: GlyphBox) -> bool:
    return (
        _is_finite_bbox(g.bbox)
        and isinstance(g.baseline_y, (int, float))
        and math.isfinite(float(g.baseline_y))
        and isinstance(g.font_size, (int, float))
        and math.isfinite(float(g.font_size))
        and float(g.font_size) > 0.0
    )


def _is_text_geom(item: Any) -> bool:
    return getattr(item, "kind", None) in ("glyph", "number", "word") and _is_valid_geom(item)


def _extract_standalone_main_items(
    items: Sequence[Any],
    *,
    body_font_size: float,
) -> list[Any]:
    """Return coalesced non-script main-line items after excluding raised C5a & adjacent scripts."""
    deadzone = ADOPTED_BASELINE_JITTER_DEADZONE
    s_max_ratio = ADOPTED_FB_SMALL_BODY_PARAMS["S_MAX_RATIO"]
    excluded_indices: set[int] = set()

    # Stage 1a: exclude raised C5a (sign, exp) pairs (and any contiguous smaller raised terms)
    # so they cannot outvote the base in median baseline estimation.
    for i in range(1, len(items) - 1):
        base_it = items[i - 1]
        sign_it = items[i]
        exp_it = items[i + 1]
        if (
            getattr(sign_it, "kind", None) == "glyph"
            and getattr(sign_it, "text", "") in C5A_SIGN_CHARS
            and _is_text_geom(base_it)
            and _is_text_geom(sign_it)
            and _is_text_geom(exp_it)
        ):
            s_base = float(base_it.font_size)
            y_base = float(base_it.baseline_y)
            s_sign = float(sign_it.font_size)
            y_sign = float(sign_it.baseline_y)
            s_exp = float(exp_it.font_size)
            y_exp = float(exp_it.baseline_y)
            if (
                s_sign <= s_base
                and s_exp <= s_base
                and (y_base - y_sign) / s_base > deadzone
                and (y_base - y_exp) / s_base > deadzone
            ):
                excluded_indices.add(i)
                excluded_indices.add(i + 1)
                j = i + 2
                while (
                    j < len(items)
                    and _is_text_geom(items[j])
                    and float(items[j].font_size) <= s_max_ratio * s_base
                    and (y_base - float(items[j].baseline_y)) / s_base > deadzone
                ):
                    excluded_indices.add(j)
                    j += 1

    # Stage 1b: exclude adjacent vertically displaced smaller-size script tokens
    # (e.g. subscripted controls like K_p + P or superscripted x^2 - 1) relative to prior anchor.
    last_anchor_idx: int | None = None
    for k, it in enumerate(items):
        if k in excluded_indices:
            continue
        if not _is_text_geom(it):
            last_anchor_idx = None
            continue
        is_c5a_sign = getattr(it, "kind", None) == "glyph" and getattr(it, "text", "") in C5A_SIGN_CHARS
        if last_anchor_idx is not None and not is_c5a_sign:
            anc = items[last_anchor_idx]
            s_anc = float(anc.font_size)
            y_anc = float(anc.baseline_y)
            if (
                float(it.font_size) <= s_max_ratio * s_anc
                and abs(float(it.baseline_y) - y_anc) / s_anc > deadzone
            ):
                excluded_indices.add(k)
                continue
        last_anchor_idx = k

    return [
        it
        for idx, it in enumerate(items)
        if idx not in excluded_indices
        and _is_text_geom(it)
        and float(it.font_size) >= 0.78 * body_font_size
    ]


def build_baseline_context(
    items: Sequence[Any],
    *,
    body_font_size: float,
    structural_context_kind: str = "STANDALONE_INLINE",
) -> BaselineContext:
    """Construct explicit DEC-C01 / UI-04 BaselineContext after coalescing.

    Enforces UI-04 rules 1-6 conservatively:
    1. Exclude raised C5a sign+exponent pairs and adjacent displaced smaller
       scripts before counting standalone main items after coalescing.
    2. If fewer than 2 standalone main items remain -> INCOMPLETE (AMBIGUOUS).
    3. Never fabricate or infer missing context.
    4-6. Caller passes exact structural boundary kind (NESTED_FRACTION,
         MATRIX_CELL, BRACKETED_GROUP); enforce mutual baseline coherence
         within 2 * BASELINE_JITTER_DEADZONE * med_fs -> else UNRELIABLE.
    """
    if not math.isfinite(body_font_size) or body_font_size <= 0.0:
        return BaselineContext(
            state="MISSING",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=0,
            structural_context_kind=structural_context_kind,
            reason="invalid_body_font_size",
        )

    deadzone = ADOPTED_BASELINE_JITTER_DEADZONE
    main_items = _extract_standalone_main_items(items, body_font_size=body_font_size)
    count = len(main_items)
    if count < 2:
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="fewer_than_two_main_items_ui04_rule2",
        )

    # Stage 3: mutual baseline coherence check across remaining main items.
    ys = [float(it.baseline_y) for it in main_items]
    med_by = float(statistics.median(ys))
    med_fs = float(statistics.median(float(it.font_size) for it in main_items))
    if med_fs <= 0.0:
        return BaselineContext(
            state="UNRELIABLE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="non_positive_median_font_size",
        )

    full_span = max(ys) - min(ys)
    if full_span > 2.0 * deadzone * med_fs:
        # Incoherent baselines inside one context — never silently discard uncertain items.
        return BaselineContext(
            state="UNRELIABLE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="incoherent_main_item_baselines",
        )

    return BaselineContext(
        state="VALID_EXPLICIT",
        baseline_y=med_by,
        ref_font_size=med_fs,
        post_coalesce_main_item_count=count,
        structural_context_kind=structural_context_kind,
        reason=None,
    )


def build_line_context_baseline(
    items: Sequence[Any],
    line_context_glyphs: Sequence[GlyphBox],
    *,
    body_font_size: float,
    structural_context_kind: str = "LINE_CONTEXT_INLINE",
    glyph_lookup: Mapping[str, GlyphBox] | None = None,
) -> BaselineContext:
    """Option A line-context baseline threading with strict same-block and coherence guards."""
    if not math.isfinite(body_font_size) or body_font_size <= 0.0:
        return BaselineContext(
            state="MISSING",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=0,
            structural_context_kind=structural_context_kind,
            reason="invalid_body_font_size",
        )

    region_main = _extract_standalone_main_items(items, body_font_size=body_font_size)
    if not region_main or not line_context_glyphs:
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=len(region_main),
            structural_context_kind=structural_context_kind,
            reason="fewer_than_two_main_items_ui04_rule2",
        )

    # Never anchor if the only surviving region item is itself a candidate sign (prevents hijack).
    if len(region_main) == 1 and (
        getattr(region_main[0], "kind", None) == "glyph"
        and getattr(region_main[0], "text", "") in C5A_SIGN_CHARS
    ):
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=0,
            structural_context_kind=structural_context_kind,
            reason="sign_only_region_main_item",
        )

    # Collect block_ids of region_main and all gids in region items (prevent duplicate/cross-block leaks).
    region_gids: set[str] = set()
    for it in items:
        for gid in getattr(it, "glyph_ids", ()) or ():
            region_gids.add(gid)
    block_ids: list[str | None] = []
    for it in region_main:
        g_single = getattr(it, "glyph", None)
        if g_single is not None:
            block_ids.append(getattr(g_single, "block_id", None))
            continue
        gids = getattr(it, "glyph_ids", ()) or ()
        if not gids or glyph_lookup is None:
            block_ids.append(None)
            continue
        for gid in gids:
            rg = glyph_lookup.get(gid)
            block_ids.append(None if rg is None else rg.block_id)

    if not block_ids or any(b is None for b in block_ids) or len(set(block_ids)) != 1:
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=len(region_main),
            structural_context_kind=structural_context_kind,
            reason="missing_or_mixed_region_block_id",
        )
    req_block = block_ids[0]

    deadzone = ADOPTED_BASELINE_JITTER_DEADZONE
    ctx_glyphs = sorted(
        (
            g
            for g in line_context_glyphs
            if isinstance(g, GlyphBox)
            and _is_valid_glyph_geom(g)
            and g.block_id == req_block
            and bool(g.text)
            and not g.text.isspace()
            and g.glyph_id not in region_gids
            and float(g.font_size) >= 0.78 * body_font_size
        ),
        key=lambda g: (float(g.bbox[0]), float(g.bbox[1])),
    )
    if not ctx_glyphs:
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=len(region_main),
            structural_context_kind=structural_context_kind,
            reason="no_same_block_line_context",
        )

    # Coalesce adjacent context glyphs into word/number tokens (UI-04 Rule 1 post-coalesce count).
    tok_groups: list[list[GlyphBox]] = [[ctx_glyphs[0]]]
    for g in ctx_glyphs[1:]:
        prev = tok_groups[-1][-1]
        gap = float(g.bbox[0]) - float(prev.bbox[2])
        dy = abs(float(g.baseline_y) - float(prev.baseline_y))
        if (
            not g.explicit_space_before
            and gap <= 0.28 * body_font_size
            and dy <= 2.0 * deadzone * body_font_size
        ):
            tok_groups[-1].append(g)
        else:
            tok_groups.append([g])

    combined_ys = [float(it.baseline_y) for it in region_main] + [
        float(statistics.median(float(g.baseline_y) for g in grp)) for grp in tok_groups
    ]
    combined_fs = [float(it.font_size) for it in region_main] + [
        float(statistics.median(float(g.font_size) for g in grp)) for grp in tok_groups
    ]
    count = len(combined_ys)
    if count < 2:
        return BaselineContext(
            state="INCOMPLETE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="fewer_than_two_main_items_ui04_rule2",
        )

    med_by = float(statistics.median(combined_ys))
    med_fs = float(statistics.median(combined_fs))
    if med_fs <= 0.0:
        return BaselineContext(
            state="UNRELIABLE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="non_positive_median_font_size",
        )

    full_span = max(combined_ys) - min(combined_ys)
    if full_span > 2.0 * deadzone * med_fs:
        return BaselineContext(
            state="UNRELIABLE",
            baseline_y=None,
            ref_font_size=None,
            post_coalesce_main_item_count=count,
            structural_context_kind=structural_context_kind,
            reason="incoherent_line_context_baselines",
        )

    return BaselineContext(
        state="VALID_EXPLICIT",
        baseline_y=med_by,
        ref_font_size=med_fs,
        post_coalesce_main_item_count=count,
        structural_context_kind=structural_context_kind,
        reason=None,
    )


def inherit_baseline_context_if_coherent(
    local_ctx: BaselineContext,
    items: Sequence[Any],
    parent_ctx: BaselineContext | None,
    *,
    body_font_size: float,
    structural_context_kind: str,
) -> BaselineContext:
    """Inherit valid parent BaselineContext ONLY when a sub-slice's main token is co-baseline."""
    if local_ctx.state != "INCOMPLETE":
        return local_ctx
    if (
        parent_ctx is None
        or parent_ctx.state != "VALID_EXPLICIT"
        or parent_ctx.baseline_y is None
        or parent_ctx.ref_font_size is None
        or parent_ctx.ref_font_size <= 0.0
        or parent_ctx.post_coalesce_main_item_count < 2
    ):
        return local_ctx
    if not math.isfinite(body_font_size) or body_font_size <= 0.0:
        return local_ctx

    local_main = _extract_standalone_main_items(items, body_font_size=body_font_size)
    if len(local_main) != 1:
        return local_ctx
    sole = local_main[0]
    if getattr(sole, "kind", None) == "glyph" and getattr(sole, "text", "") in C5A_SIGN_CHARS:
        return local_ctx

    parent_by = float(parent_ctx.baseline_y)
    parent_fs = float(parent_ctx.ref_font_size)
    if abs(float(sole.baseline_y) - parent_by) > 2.0 * ADOPTED_BASELINE_JITTER_DEADZONE * parent_fs:
        return local_ctx

    return BaselineContext(
        state="VALID_EXPLICIT",
        baseline_y=parent_by,
        ref_font_size=parent_fs,
        post_coalesce_main_item_count=int(parent_ctx.post_coalesce_main_item_count),
        structural_context_kind=structural_context_kind,
        reason=None,
    )


def resolve_baseline_context(
    items: Sequence[Any],
    *,
    body_font_size: float,
    structural_context_kind: str = "STANDALONE_INLINE",
    line_context_glyphs: Sequence[GlyphBox] = (),
    parent_baseline_context: BaselineContext | None = None,
    glyph_lookup: Mapping[str, GlyphBox] | None = None,
) -> BaselineContext:
    """Resolve DEC-C01 / UI-04 BaselineContext via local, same-line, then coherent parent inheritance."""
    local_ctx = build_baseline_context(
        items,
        body_font_size=body_font_size,
        structural_context_kind=structural_context_kind,
    )
    if local_ctx.state == "VALID_EXPLICIT":
        return local_ctx
    if local_ctx.state == "INCOMPLETE" and line_context_glyphs:
        line_kind = "LINE_CONTEXT_INLINE" if structural_context_kind == "STANDALONE_INLINE" else structural_context_kind
        line_ctx = build_line_context_baseline(
            items,
            line_context_glyphs,
            body_font_size=body_font_size,
            structural_context_kind=line_kind,
            glyph_lookup=glyph_lookup,
        )
        if line_ctx.state in ("VALID_EXPLICIT", "UNRELIABLE"):
            return line_ctx
    if local_ctx.state == "INCOMPLETE" and parent_baseline_context is not None:
        return inherit_baseline_context_if_coherent(
            local_ctx,
            items,
            parent_baseline_context,
            body_font_size=body_font_size,
            structural_context_kind=structural_context_kind,
        )
    return local_ctx


def _resolve_token_glyphs(
    item: Any,
    glyph_lookup: Mapping[str, GlyphBox] | None,
    role: str,
    *,
    is_base: bool,
) -> tuple[list[GlyphBox] | None, C5aCheckpointResult | None]:
    """Resolve every constituent glyph_id via read-only OD-2 M2 glyph_lookup."""
    if glyph_lookup is None:
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_MISSING_GLYPH_LOOKUP",
            "missing_glyph_lookup",
            {"role": role},
        )
    gids = tuple(getattr(item, "glyph_ids", ()) or ())
    if not gids:
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_EMPTY_GLYPH_IDS",
            "empty_glyph_ids",
            {"role": role},
        )
    if len(set(gids)) != len(gids):
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_14_DUPLICATE_TOKEN_GLYPH_ID",
            "duplicate_glyph_id_in_token",
            {"role": role, "glyph_ids": list(gids)},
        )

    resolved: list[GlyphBox] = []
    for gid in gids:
        g = glyph_lookup.get(gid)
        if g is None:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                "ROW_07_MISSING_GLYPH_ID",
                "missing_glyph_id_in_lookup",
                {"role": role, "glyph_id": gid},
            )
        if g.glyph_id != gid:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.AMBIGUOUS.value,
                "ROW_14_GLYPH_ID_MISMATCH",
                "glyph_id_mismatch",
                {"role": role, "expected_gid": gid, "actual_gid": g.glyph_id},
            )
        if not _is_valid_glyph_geom(g):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                "ROW_06_INVALID_CONSTITUENT_GEOMETRY",
                "invalid_constituent_glyph_geometry",
                {"role": role, "glyph_id": gid},
            )
        resolved.append(g)

    concat = "".join(g.text for g in resolved)
    expected_text = str(getattr(item, "text", ""))
    if concat != expected_text:
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_14_TEXT_MISMATCH",
            "resolved_text_mismatch",
            {"role": role, "concat": concat, "expected": expected_text},
        )

    # Monotonic x0 ordering check across constituent glyphs
    for a, b in zip(resolved, resolved[1:]):
        if float(b.bbox[0]) < float(a.bbox[0]) - 1e-6:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.AMBIGUOUS.value,
                "ROW_14_NON_MONOTONIC_X0",
                "non_monotonic_constituent_x0",
                {"role": role, "prev_gid": a.glyph_id, "next_gid": b.glyph_id},
            )

    # UI-05 Option A (rev7): B1 base vs exp regex enforcement
    if is_base:
        if not B1_BASE_RE.match(expected_text):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.AMBIGUOUS.value,
                "ROW_12_NON_B1_BASE",
                "c5a_non_b1_base_preserved_uncertain",
                {"base_text": expected_text},
            )
    else:
        if not B1_EXP_RE.match(expected_text):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.AMBIGUOUS.value,
                "ROW_13_NON_DIGIT_EXP",
                "c5a_invalid_exp_chars_dot_forbidden",
                {"exp_text": expected_text},
            )

    return resolved, None


def evaluate_c5a_sign_position(
    collapsed: Sequence[Any],
    idx: int,
    *,
    glyph_lookup: Mapping[str, GlyphBox] | None,
    baseline_context: BaselineContext | None,
    layout_item_cls: type[Any],
    script_attachment_cls: type[Any] | None = None,
) -> C5aCheckpointResult:
    """Evaluate Draft v4 §11.2 active 19-row decision table at `collapsed[idx]`."""
    # Row 1: out of range, non-_LayoutItem, or sign not in {U+2212, U+002D, U+002B}
    if idx < 0 or idx >= len(collapsed):
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")
    tok = collapsed[idx]
    if not isinstance(tok, layout_item_cls):
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")
    sign_ch = getattr(tok, "text", "")
    if sign_ch not in C5A_SIGN_CHARS:
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")

    # Row 3: sign must have valid finite geometry and live GlyphBox
    sign_g: GlyphBox | None = getattr(tok, "glyph", None)
    if not _is_valid_geom(tok) or sign_g is None or not _is_valid_glyph_geom(sign_g):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_03_INVALID_SIGN_GEOMETRY",
            "invalid_sign_geometry",
            {"sign": sign_ch},
        )

    # Row 4 (ALL 3 BANDS under adopted BASELINE_JITTER_DEADZONE = 0.03):
    # Clearly baseline-aligned ordinary arithmetic / unary negation passes through unchanged.
    if (
        baseline_context is not None
        and baseline_context.state == "VALID_EXPLICIT"
        and baseline_context.baseline_y is not None
        and baseline_context.ref_font_size is not None
        and baseline_context.ref_font_size > 0.0
    ):
        sign_dev = abs(float(baseline_context.baseline_y) - float(sign_g.baseline_y)) / float(baseline_context.ref_font_size)
        if sign_dev <= ADOPTED_BASELINE_JITTER_DEADZONE:
            return C5aCheckpointResult(
                "PASS_THROUGH",
                None,
                "ROW_04_BASELINE_ALIGNED",
                evidence={"sign_dev_over_ref": round(sign_dev, 4)},
            )
    elif (
        idx == 0
        and len(collapsed) >= 2
        and isinstance(collapsed[1], layout_item_cls)
        and _is_valid_geom(collapsed[1])
    ):
        # Leading unary negation aligned with its operand (e.g., standalone `(-3)` or `-x`)
        nxt_fs = float(collapsed[1].font_size)
        if abs(float(collapsed[1].baseline_y) - float(sign_g.baseline_y)) / nxt_fs <= ADOPTED_BASELINE_JITTER_DEADZONE:
            return C5aCheckpointResult("PASS_THROUGH", None, "ROW_04_UNARY_BASELINE_ALIGNED")

    # Row 2: missing base or exponent neighbor
    if idx == 0 or (idx + 1) >= len(collapsed):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_02_MISSING_NEIGHBOR",
            "c5a_missing_base_or_exp_neighbor",
            {"idx": idx, "len": len(collapsed), "sign": sign_ch},
        )

    base_item = collapsed[idx - 1]
    exp_item = collapsed[idx + 1]

    # Pre-base subscript check (Draft v4 §11.2 Row 10): e.g. raised/unresolved sign after x_1
    if script_attachment_cls is not None and isinstance(base_item, script_attachment_cls):
        if getattr(base_item, "sub_items", None):
            return C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.AMBIGUOUS.value,
                "ROW_10_PRE_BASE_SUBSCRIPT",
                "c5a_pre_base_subscript_ambiguous",
                {"sign": sign_ch},
            )
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            "ROW_05_UNSUPPORTED_NEIGHBOR",
            "c5a_unsupported_neighbor_type",
            {"neighbor": "base", "type": type(base_item).__name__},
        )

    # Row 5: neighbor not an eligible _LayoutItem while sign is raised/unresolved
    if not isinstance(base_item, layout_item_cls) or not isinstance(exp_item, layout_item_cls):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            "ROW_05_UNSUPPORTED_NEIGHBOR",
            "c5a_unsupported_neighbor_type",
            {"base_type": type(base_item).__name__, "exp_type": type(exp_item).__name__},
        )

    # Row 6: invalid neighbor geometry
    if not _is_valid_geom(base_item) or not _is_valid_geom(exp_item):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_06_INVALID_NEIGHBOR_GEOMETRY",
            "c5a_invalid_neighbor_geometry",
        )

    # Row 10 (DEC-C01 + UI-04): check explicit baseline_context before accepting geometry
    # Note: still resolve block_id / lookup first if available to match §11.2 Rows 7-9 precedence!
    base_gs_prelim: list[GlyphBox] = []
    exp_gs_prelim: list[GlyphBox] = []
    if glyph_lookup is None:
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_MISSING_GLYPH_LOOKUP",
            "missing_glyph_lookup",
        )
    for role, it, bucket in (("base", base_item, base_gs_prelim), ("exp", exp_item, exp_gs_prelim)):
        gids = tuple(getattr(it, "glyph_ids", ()) or ())
        if not gids:
            return C5aCheckpointResult(
                "FAIL_CLOSED",
                DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                "ROW_07_EMPTY_GLYPH_IDS",
                "empty_glyph_ids",
                {"role": role},
            )
        for gid in gids:
            g = glyph_lookup.get(gid)
            if g is None:
                return C5aCheckpointResult(
                    "FAIL_CLOSED",
                    DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                    "ROW_07_MISSING_GLYPH_ID",
                    "missing_glyph_id_in_lookup",
                    {"role": role, "glyph_id": gid},
                )
            bucket.append(g)

    # Row 8 & Row 9: strict block_id verification across all resolved constituent glyphs
    all_resolved = base_gs_prelim + [sign_g] + exp_gs_prelim
    block_ids = [g.block_id for g in all_resolved]
    if any(b is None for b in block_ids):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_08_BLOCK_ID_NONE",
            "c5a_missing_block_id",
        )
    if len(set(block_ids)) > 1:
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_09_CROSS_BLOCK",
            "c5a_cross_block_conflict",
            {"block_ids": sorted(set(str(b) for b in block_ids))},
        )

    # Row 10: missing, incomplete (<2 main items), or unreliable baseline_context (DEC-C01 / UI-04)
    if (
        baseline_context is None
        or baseline_context.state != "VALID_EXPLICIT"
        or baseline_context.baseline_y is None
        or baseline_context.post_coalesce_main_item_count < 2
    ):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_10_UI04_BASELINE_CTX",
            "c5a_baseline_context_incomplete_or_unreliable",
            {
                "state": None if baseline_context is None else baseline_context.state,
                "main_item_count": None if baseline_context is None else baseline_context.post_coalesce_main_item_count,
                "structural_context_kind": None if baseline_context is None else baseline_context.structural_context_kind,
            },
        )

    y_ref = float(baseline_context.baseline_y)
    base_ref = base_gs_prelim[-1]
    s_base = float(base_ref.font_size)
    sign_rise_base = (y_ref - float(sign_g.baseline_y)) / s_base

    # Row 11: unresolved baseline-vs-raised transition band [0.03, 0.1407)
    if ADOPTED_BASELINE_JITTER_DEADZONE < sign_rise_base < ADOPTED_FB_SMALL_BODY_PARAMS["R_MIN_BASE"]:
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_11_TRANSITION_BAND",
            "c5a_transition_band_ambiguous",
            {"sign_rise_base": round(sign_rise_base, 4)},
        )

    # Rows 12, 13, 14: full M2 per-token validation + UI-05 Option A regex rules
    base_gs, err = _resolve_token_glyphs(base_item, glyph_lookup, "base", is_base=True)
    if err is not None:
        return err
    exp_gs, err = _resolve_token_glyphs(exp_item, glyph_lookup, "exp", is_base=False)
    if err is not None:
        return err
    assert base_gs is not None and exp_gs is not None

    # Row 15 (Clause 12): explicit_space_before breaks attachment proof on base[1:], sign, exp[0:]
    space_chain = list(base_gs[1:]) + [sign_g] + list(exp_gs)
    if any(bool(g.explicit_space_before) for g in space_chain):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_15_EXPLICIT_SPACE",
            "c5a_explicit_space_before",
        )

    # Deferred font-band guard (rev5 / rev6): FB-LARGE (>= 14 pt) & uncalibrated bands -> AMBIGUOUS
    band = classify_font_band(s_base)
    if band == "FB-LARGE":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "DEFERRED_FB_LARGE_FAIL_CLOSED_AMBIGUOUS",
            "c5a_deferred_fb_large_band",
            {"font_band": band, "base_font_size": round(s_base, 3)},
        )
    if band != "FB-SMALL" and band != "FB-BODY":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "DEFERRED_UNSUPPORTED_BAND_AMBIGUOUS",
            "c5a_uncalibrated_font_band",
            {"font_band": band, "base_font_size": round(s_base, 3)},
        )

    # Row 16: Adopted FB-SMALL / FB-BODY geometry bounds (rev5 / rev6; ZERO tuning)
    p = ADOPTED_FB_SMALL_BODY_PARAMS
    s_sign = float(sign_g.font_size)
    s_max_ratio = max([s_sign / s_base] + [float(g.font_size) / s_base for g in exp_gs])
    s_diff_max = max(abs(s_sign - float(g.font_size)) / s_base for g in exp_gs)
    r_min_base = min([sign_rise_base] + [(y_ref - float(g.baseline_y)) / s_base for g in exp_gs])
    r_max_base = max([sign_rise_base] + [(y_ref - float(g.baseline_y)) / s_base for g in exp_gs])
    base_cy = 0.5 * (float(base_ref.bbox[1]) + float(base_ref.bbox[3]))
    sign_cy = 0.5 * (float(sign_g.bbox[1]) + float(sign_g.bbox[3]))
    r_min_cy = min(
        [(base_cy - sign_cy) / s_base]
        + [(base_cy - 0.5 * (float(g.bbox[1]) + float(g.bbox[3]))) / s_base for g in exp_gs]
    )
    h_tall_ratio = (float(base_ref.bbox[3]) - float(base_ref.bbox[1])) / s_base
    align_base_tol = max(abs(float(sign_g.baseline_y) - float(g.baseline_y)) / s_base for g in exp_gs)
    g_bs = (float(sign_g.bbox[0]) - float(base_ref.bbox[2])) / s_base
    g_se = (float(exp_gs[0].bbox[0]) - float(sign_g.bbox[2])) / s_base

    fails: list[str] = []
    if s_max_ratio > p["S_MAX_RATIO"]:
        fails.append("S_MAX_RATIO")
    if s_diff_max > p["S_DIFF_MAX"]:
        fails.append("S_DIFF_MAX")
    if r_min_base < p["R_MIN_BASE"]:
        fails.append("R_MIN_BASE")
    if r_min_cy < p["R_MIN_CY"]:
        fails.append("R_MIN_CY")
    if h_tall_ratio > p["H_TALL_RATIO"]:
        fails.append("H_TALL_RATIO")
    if r_max_base > p["R_MAX_BASE"]:
        fails.append("R_MAX_BASE")
    if align_base_tol > p["ALIGN_BASE_TOL"]:
        fails.append("ALIGN_BASE_TOL")
    if g_bs < p["G_BS_MIN"]:
        fails.append("G_BS_MIN")
    if g_se < p["G_SE_MIN"]:
        fails.append("G_SE_MIN")

    evidence_base: dict[str, Any] = {
        "font_band": band,
        "deferred_params": list(DEFERRED_OD1_PARAMS),
        "S_MAX_RATIO": round(s_max_ratio, 4),
        "S_DIFF_MAX": round(s_diff_max, 4),
        "R_MIN_BASE": round(r_min_base, 4),
        "R_MIN_CY": round(r_min_cy, 4),
        "H_TALL_RATIO": round(h_tall_ratio, 4),
        "R_MAX_BASE": round(r_max_base, 4),
        "ALIGN_BASE_TOL": round(align_base_tol, 4),
        "G_BS": round(g_bs, 4),
        "G_SE": round(g_se, 4),
    }

    if fails:
        evidence_base["failed_params"] = fails
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_16_GEOMETRY_OUT_OF_BOUNDS",
            "c5a_geometry_out_of_bounds",
            evidence_base,
        )

    # Row 17 (§11.3 conservative trailing-continuation closure)
    if (idx + 2) < len(collapsed):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_17_TRAILING_SUCCESSOR",
            "c5a_trailing_successor_closure",
            evidence_base,
        )

    # Row 18 (OD-5): raised U+002B -> AMBIGUOUS, never BinaryOpNode(ADD)
    if sign_ch == "\u002b":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            DecisionOutcome.AMBIGUOUS.value,
            "ROW_18_OD5_RAISED_U002B_AMBIGUOUS",
            "c5a_raised_u002b_ambiguous",
            evidence_base,
        )

    # Row 19 (OD-4 Option B terminal): fail-closed AMBIGUOUS; zero BinaryOpNode(SUB|ADD)
    return C5aCheckpointResult(
        "FAIL_CLOSED",
        DecisionOutcome.AMBIGUOUS.value,
        "ROW_19_C5A_INTERCEPTED_OD4_OPTION_B",
        "c5a_intercepted_od4_option_b",
        evidence_base,
    )

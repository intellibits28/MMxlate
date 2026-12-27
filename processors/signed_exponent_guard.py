"""Stage 15 C5a production signed-exponent integrity guard (Gate E port of Gate D rev10).

Implements the Owner-approved Gate B specification (`Draft v4 + rev3–rev10`) verbatim
with ZERO threshold changes and fail-closed `OD-4` Option B uncertainty surfacing:

- DEC-C01 / UI-04: explicit `BaselineContext` input contract + 6 fail-closed rules and
  Option A same-block coherent line-context threading + `BRACKETED_GROUP` inheritance.
- OD-2 / M2 + UI-05: immutable `MappingProxyType` `glyph_lookup` with Layer 1/Layer 2
  `glyph_id` uniqueness checks and Option A interior-dot regexes (`B1_BASE_RE` /
  `B1_EXP_RE`).
- rev5 / rev6 Gate 3 partial threshold adoption (`FB-SMALL <= 8pt`, `FB-BODY 9–11pt`;
  `BASELINE_JITTER_DEADZONE = 0.03` across all 3 bands; `G_BS_MAX`, `G_SE_MAX`,
  `G_DD_MIN`, `G_DD_MAX`, and `FB-LARGE >= 14pt` remain DEFERRED -> fail-closed
  `AMBIGUOUS`).
- OD-4 Option B: intercepted C5a candidates fail closed as `AMBIGUOUS` (NEVER silently
  downgrade to baseline subtraction/addition; callers surface via `RASTER_FALLBACK` or
  `RECONSTRUCTION_FAILED`).
- OD-5 / DEC-C02: raised `U+002B` -> `AMBIGUOUS`; `U+207A` excluded from C5a (Pass 2 only).
- DEC-C03 / DEC-C04 / OD-3: symbolic/B2 bases -> `AMBIGUOUS` (never `REJECTED`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
import statistics
from types import MappingProxyType
from typing import Any, Mapping, Sequence


# Exact C5a sign code points (DEC-C02: U+207A intentionally EXCLUDED — Pass 2 only).
C5A_SIGN_CHARS: frozenset[str] = frozenset({"\u2212", "\u002d", "\u002b"})

# UI-05 Option A (rev7, Owner 2026-12-26): interior dot allowed in B1 base, forbidden in exp.
B1_BASE_RE: re.Pattern[str] = re.compile(r"^[0-9]+(\.[0-9]+)?$")
B1_EXP_RE: re.Pattern[str] = re.compile(r"^[0-9]+$")

# Gate 3 partially adopted OD-1 thresholds (rev5 / rev6, unit = ratio_to_font_size_eff_base).
# FROZEN: DO NOT TUNE.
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

# Deferred OD-1 parameters (rev5 / rev6 — remain DEFERRED).
DEFERRED_OD1_PARAMS: tuple[str, ...] = ("G_BS_MAX", "G_SE_MAX", "G_DD_MIN", "G_DD_MAX")

_CLOSE_FOR_OPEN: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSE_PARENS: frozenset[str] = frozenset({")", "]", "}"})
_LARGE_OP_FONT_RE: re.Pattern[str] = re.compile(
    r"(?:CMEX|LMMathExtension|STIXSize|MathExtension|MT-?Extra|Euclid\s*Extra)",
    re.IGNORECASE,
)
_NON_COALESCE_SINGLE: frozenset[str] = frozenset(
    {"(", ")", "[", "]", "{", "}", "|", "\u2016", ",", ";", ":"}
) | C5A_SIGN_CHARS
_BINARY_OR_REL_OPS: frozenset[str] = frozenset(
    {
        "=", "≠", "<", ">", "≤", "≥", "≈", "≡", "∈", "∉", "⊂", "⊆", "→", "⇒", "⇔",
        "+", "-", "−", "*", "·", "∙", "/", "∘", "⊙", "⊗", "⊘", "∪", "∩", "×",
        "±", "∓", ",", ";", ":", "(", "[", "{", ")", "]", "}", "|",
    }
)


class GuardOutcome(str, Enum):
    """Fail-closed uncertainty outcome taxonomy ported from MathIR PoC."""

    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_GEOMETRY = "insufficient_geometry"
    UNSUPPORTED_STRUCTURE = "unsupported_structure"


class SignedExponentError(Exception):
    """Fail-closed exception carrying a GuardOutcome and structured audit evidence."""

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
class ProdGlyphBox:
    """Normalized per-glyph geometry unit matching the Stage 15 PoC GlyphBox contract."""

    glyph_id: str
    text: str
    bbox: tuple[float, float, float, float]
    baseline_y: float
    font_size: float
    font_name: str = ""
    block_id: str | None = None
    explicit_space_before: bool = False


@dataclass(frozen=True)
class _ProdLayoutItem:
    kind: str  # "glyph" | "number" | "word" | "bracketed_group" | "script_attachment"
    bbox: tuple[float, float, float, float]
    baseline_y: float
    font_size: float
    glyph: ProdGlyphBox | None = None
    glyph_ids: tuple[str, ...] = ()
    text: str = ""


@dataclass(frozen=True)
class _ProdFractionPlaceholder:
    """Atomic placeholder kept in outer row sequences for folded 2D fractions."""

    kind: str  # always "fraction"
    bbox: tuple[float, float, float, float]
    baseline_y: float
    font_size: float
    bar_y: float
    glyph_ids: tuple[str, ...] = ()


class _ProdBracketedGroupItem:
    """Grouped balanced delimiter span."""

    def __init__(
        self,
        *,
        kind: str,
        bbox: tuple[float, float, float, float],
        baseline_y: float,
        font_size: float,
        glyph_ids: tuple[str, ...] = (),
    ) -> None:
        self.kind = kind
        self.bbox = bbox
        self.baseline_y = baseline_y
        self.font_size = font_size
        self.glyph_ids = glyph_ids


class _ProdScriptAttachment:
    """Folded 2D subscript/superscript run attached to a preceding base item."""

    def __init__(
        self,
        *,
        kind: str,
        bbox: tuple[float, float, float, float],
        baseline_y: float,
        font_size: float,
        sub_items: tuple[_ProdLayoutItem, ...] = (),
        sup_items: tuple[_ProdLayoutItem, ...] = (),
    ) -> None:
        self.kind = kind
        self.bbox = bbox
        self.baseline_y = baseline_y
        self.font_size = font_size
        self.sub_items = sub_items
        self.sup_items = sup_items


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


@dataclass(frozen=True)
class ProductionC5aGuardResult:
    """Structured guard decision consumed by production `mathematics.py` and `parsers/pdf.py`."""

    intercepted: bool
    outcome: str | None = None
    rule_id: str | None = None
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "intercepted": bool(self.intercepted),
            "outcome": self.outcome,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }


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


def build_glyph_lookup(glyphs: Sequence[ProdGlyphBox]) -> Mapping[str, ProdGlyphBox]:
    """Build immutable OD-2 M2 glyph_lookup enforcing UI-05 Layer 2 uniqueness."""
    lookup: dict[str, ProdGlyphBox] = {}
    for g in glyphs:
        gid = getattr(g, "glyph_id", None)
        if not isinstance(gid, str) or not gid:
            raise SignedExponentError(
                GuardOutcome.INSUFFICIENT_GEOMETRY.value,
                "missing_glyph_id",
                "glyph_lookup",
            )
        if gid in lookup:
            raise SignedExponentError(
                GuardOutcome.AMBIGUOUS.value,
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


def _is_valid_glyph_geom(g: ProdGlyphBox) -> bool:
    return (
        _is_finite_bbox(g.bbox)
        and isinstance(g.baseline_y, (int, float))
        and math.isfinite(float(g.baseline_y))
        and isinstance(g.font_size, (int, float))
        and math.isfinite(float(g.font_size))
        and float(g.font_size) > 0.0
    )


def _is_text_geom(item: Any) -> bool:
    if getattr(item, "kind", None) not in ("glyph", "number", "word", "script_attachment") or not _is_valid_geom(item):
        return False
    g_single = getattr(item, "glyph", None)
    if g_single is not None and _LARGE_OP_FONT_RE.search(getattr(g_single, "font_name", "") or ""):
        return False
    return True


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

    # Stage 1b: exclude adjacent vertically displaced smaller-size script tokens relative to prior anchor.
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
    """Construct explicit DEC-C01 / UI-04 BaselineContext after coalescing."""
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
    line_context_glyphs: Sequence[ProdGlyphBox],
    *,
    body_font_size: float,
    structural_context_kind: str = "LINE_CONTEXT_INLINE",
    glyph_lookup: Mapping[str, ProdGlyphBox] | None = None,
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
            if isinstance(g, ProdGlyphBox)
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

    tok_groups: list[list[ProdGlyphBox]] = [[ctx_glyphs[0]]]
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
    line_context_glyphs: Sequence[ProdGlyphBox] = (),
    parent_baseline_context: BaselineContext | None = None,
    glyph_lookup: Mapping[str, ProdGlyphBox] | None = None,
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
        line_kind = (
            "LINE_CONTEXT_INLINE"
            if structural_context_kind == "STANDALONE_INLINE"
            else structural_context_kind
        )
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
    glyph_lookup: Mapping[str, ProdGlyphBox] | None,
    role: str,
    *,
    is_base: bool,
) -> tuple[list[ProdGlyphBox] | None, C5aCheckpointResult | None]:
    """Resolve every constituent glyph_id via read-only OD-2 M2 glyph_lookup."""
    if glyph_lookup is None:
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_MISSING_GLYPH_LOOKUP",
            "missing_glyph_lookup",
            {"role": role},
        )
    gids = tuple(getattr(item, "glyph_ids", ()) or ())
    if not gids:
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_EMPTY_GLYPH_IDS",
            "empty_glyph_ids",
            {"role": role},
        )
    if len(set(gids)) != len(gids):
        return None, C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
            "ROW_14_DUPLICATE_TOKEN_GLYPH_ID",
            "duplicate_glyph_id_in_token",
            {"role": role, "glyph_ids": list(gids)},
        )

    resolved: list[ProdGlyphBox] = []
    for gid in gids:
        g = glyph_lookup.get(gid)
        if g is None:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.INSUFFICIENT_GEOMETRY.value,
                "ROW_07_MISSING_GLYPH_ID",
                "missing_glyph_id_in_lookup",
                {"role": role, "glyph_id": gid},
            )
        if g.glyph_id != gid:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.AMBIGUOUS.value,
                "ROW_14_GLYPH_ID_MISMATCH",
                "glyph_id_mismatch",
                {"role": role, "expected_gid": gid, "actual_gid": g.glyph_id},
            )
        if not _is_valid_glyph_geom(g):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.INSUFFICIENT_GEOMETRY.value,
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
            GuardOutcome.AMBIGUOUS.value,
            "ROW_14_TEXT_MISMATCH",
            "resolved_text_mismatch",
            {"role": role, "concat": concat, "expected": expected_text},
        )

    for a, b in zip(resolved, resolved[1:]):
        if float(b.bbox[0]) < float(a.bbox[0]) - 1e-6:
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.AMBIGUOUS.value,
                "ROW_14_NON_MONOTONIC_X0",
                "non_monotonic_constituent_x0",
                {"role": role, "prev_gid": a.glyph_id, "next_gid": b.glyph_id},
            )

    if is_base:
        if not B1_BASE_RE.match(expected_text):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.AMBIGUOUS.value,
                "ROW_12_NON_B1_BASE",
                "c5a_non_b1_base_preserved_uncertain",
                {"base_text": expected_text},
            )
    else:
        if not B1_EXP_RE.match(expected_text):
            return None, C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.AMBIGUOUS.value,
                "ROW_13_NON_DIGIT_EXP",
                "c5a_invalid_exp_chars_dot_forbidden",
                {"exp_text": expected_text},
            )

    return resolved, None


def evaluate_c5a_sign_position(
    collapsed: Sequence[Any],
    idx: int,
    *,
    glyph_lookup: Mapping[str, ProdGlyphBox] | None,
    baseline_context: BaselineContext | None,
    layout_item_cls: type[Any] = _ProdLayoutItem,
    script_attachment_cls: type[Any] | None = _ProdScriptAttachment,
) -> C5aCheckpointResult:
    """Evaluate Draft v4 §11.2 active 19-row decision table at `collapsed[idx]`."""
    # Row 1: out of range, non-layout item, or sign not in {U+2212, U+002D, U+002B}
    if idx < 0 or idx >= len(collapsed):
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")
    tok = collapsed[idx]
    if not isinstance(tok, layout_item_cls):
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")
    sign_ch = getattr(tok, "text", "")
    if sign_ch not in C5A_SIGN_CHARS:
        return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")

    # Row 3: sign must have valid finite geometry and live glyph
    sign_g: ProdGlyphBox | None = getattr(tok, "glyph", None)
    if not _is_valid_geom(tok) or sign_g is None or not _is_valid_glyph_geom(sign_g):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_03_INVALID_SIGN_GEOMETRY",
            "invalid_sign_geometry",
            {"sign": sign_ch},
        )

    # Row 4 (ALL 3 BANDS under adopted BASELINE_JITTER_DEADZONE = 0.03):
    if (
        baseline_context is not None
        and baseline_context.state == "VALID_EXPLICIT"
        and baseline_context.baseline_y is not None
        and baseline_context.ref_font_size is not None
        and baseline_context.ref_font_size > 0.0
    ):
        sign_dev = abs(float(baseline_context.baseline_y) - float(sign_g.baseline_y)) / float(
            baseline_context.ref_font_size
        )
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
        nxt_fs = float(collapsed[1].font_size)
        if (
            abs(float(collapsed[1].baseline_y) - float(sign_g.baseline_y)) / nxt_fs
            <= ADOPTED_BASELINE_JITTER_DEADZONE
        ):
            return C5aCheckpointResult("PASS_THROUGH", None, "ROW_04_UNARY_BASELINE_ALIGNED")

    # Row 2: missing base or exponent neighbor
    if idx == 0 or (idx + 1) >= len(collapsed):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_02_MISSING_NEIGHBOR",
            "c5a_missing_base_or_exp_neighbor",
            {"idx": idx, "len": len(collapsed), "sign": sign_ch},
        )

    base_item = collapsed[idx - 1]
    exp_item = collapsed[idx + 1]

    if script_attachment_cls is not None and isinstance(base_item, script_attachment_cls):
        if getattr(base_item, "sub_items", None):
            return C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.AMBIGUOUS.value,
                "ROW_10_PRE_BASE_SUBSCRIPT",
                "c5a_pre_base_subscript_ambiguous",
                {"sign": sign_ch},
            )
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.UNSUPPORTED_STRUCTURE.value,
            "ROW_05_UNSUPPORTED_NEIGHBOR",
            "c5a_unsupported_neighbor_type",
            {"neighbor": "base", "type": type(base_item).__name__},
        )

    # Row 5: neighbor not an eligible layout item while sign is raised/unresolved
    if not isinstance(base_item, layout_item_cls) or not isinstance(exp_item, layout_item_cls):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.UNSUPPORTED_STRUCTURE.value,
            "ROW_05_UNSUPPORTED_NEIGHBOR",
            "c5a_unsupported_neighbor_type",
            {"base_type": type(base_item).__name__, "exp_type": type(exp_item).__name__},
        )

    # Row 6: invalid neighbor geometry
    if not _is_valid_geom(base_item) or not _is_valid_geom(exp_item):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_06_INVALID_NEIGHBOR_GEOMETRY",
            "c5a_invalid_neighbor_geometry",
        )

    base_gs_prelim: list[ProdGlyphBox] = []
    exp_gs_prelim: list[ProdGlyphBox] = []
    if glyph_lookup is None:
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_07_MISSING_GLYPH_LOOKUP",
            "missing_glyph_lookup",
        )
    for role, it, bucket in (("base", base_item, base_gs_prelim), ("exp", exp_item, exp_gs_prelim)):
        gids = tuple(getattr(it, "glyph_ids", ()) or ())
        if not gids:
            return C5aCheckpointResult(
                "FAIL_CLOSED",
                GuardOutcome.INSUFFICIENT_GEOMETRY.value,
                "ROW_07_EMPTY_GLYPH_IDS",
                "empty_glyph_ids",
                {"role": role},
            )
        for gid in gids:
            g = glyph_lookup.get(gid)
            if g is None:
                return C5aCheckpointResult(
                    "FAIL_CLOSED",
                    GuardOutcome.INSUFFICIENT_GEOMETRY.value,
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
            GuardOutcome.INSUFFICIENT_GEOMETRY.value,
            "ROW_08_BLOCK_ID_NONE",
            "c5a_missing_block_id",
        )
    if len(set(block_ids)) > 1:
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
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
            GuardOutcome.AMBIGUOUS.value,
            "ROW_10_UI04_BASELINE_CTX",
            "c5a_baseline_context_incomplete_or_unreliable",
            {
                "state": None if baseline_context is None else baseline_context.state,
                "main_item_count": None
                if baseline_context is None
                else baseline_context.post_coalesce_main_item_count,
                "structural_context_kind": None
                if baseline_context is None
                else baseline_context.structural_context_kind,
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
            GuardOutcome.AMBIGUOUS.value,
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
            GuardOutcome.AMBIGUOUS.value,
            "ROW_15_EXPLICIT_SPACE",
            "c5a_explicit_space_before",
        )

    # Deferred font-band guard (rev5 / rev6): FB-LARGE (>= 14 pt) & uncalibrated bands -> AMBIGUOUS
    band = classify_font_band(s_base)
    if band == "FB-LARGE":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
            "DEFERRED_FB_LARGE_FAIL_CLOSED_AMBIGUOUS",
            "c5a_deferred_fb_large_band",
            {"font_band": band, "base_font_size": round(s_base, 3)},
        )
    if band != "FB-SMALL" and band != "FB-BODY":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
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
            GuardOutcome.AMBIGUOUS.value,
            "ROW_16_GEOMETRY_OUT_OF_BOUNDS",
            "c5a_geometry_out_of_bounds",
            evidence_base,
        )

    # Row 17 (§11.3 conservative trailing-continuation closure)
    if (idx + 2) < len(collapsed):
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
            "ROW_17_TRAILING_SUCCESSOR",
            "c5a_trailing_successor_closure",
            evidence_base,
        )

    # Row 18 (OD-5): raised U+002B -> AMBIGUOUS, never BinaryOpNode(ADD)
    if sign_ch == "\u002b":
        return C5aCheckpointResult(
            "FAIL_CLOSED",
            GuardOutcome.AMBIGUOUS.value,
            "ROW_18_OD5_RAISED_U002B_AMBIGUOUS",
            "c5a_raised_u002b_ambiguous",
            evidence_base,
        )

    # Row 19 (OD-4 Option B terminal): fail-closed AMBIGUOUS; zero BinaryOpNode(SUB|ADD)
    return C5aCheckpointResult(
        "FAIL_CLOSED",
        GuardOutcome.AMBIGUOUS.value,
        "ROW_19_C5A_INTERCEPTED_OD4_OPTION_B",
        "c5a_intercepted_od4_option_b",
        evidence_base,
    )


# ---------------------------------------------------------------------------
# Production Span/rawdict Bridge (PyMuPDF spans + line context -> Gate D rev10)
# ---------------------------------------------------------------------------


def _union_bb(items: Sequence[Any]) -> tuple[float, float, float, float]:
    return (
        min(float(it.bbox[0]) for it in items),
        min(float(it.bbox[1]) for it in items),
        max(float(it.bbox[2]) for it in items),
        max(float(it.bbox[3]) for it in items),
    )


def _extract_rawdict_chars_for_spans(
    page: Any,
    spans: Sequence[Mapping[str, Any]],
    *,
    block_id: str,
    gid_prefix: str,
    gid_counter: list[int],
) -> list[ProdGlyphBox] | None:
    """Match exact per-character MuPDF `rawdict` geometry to `spans` without line bleed."""
    if page is None or not hasattr(page, "get_text"):
        return None
    valid_boxes = [
        sp.get("bbox")
        for sp in spans
        if sp.get("bbox") and len(sp["bbox"]) == 4 and str(sp.get("text", "")).strip()
    ]
    if not valid_boxes:
        return []
    clip_pad = 4.0
    try:
        import pymupdf as fitz  # local import keeps bridge lightweight in non-PDF unit tests

        clip_r = fitz.Rect(
            min(float(b[0]) for b in valid_boxes) - clip_pad,
            min(float(b[1]) for b in valid_boxes) - clip_pad,
            max(float(b[2]) for b in valid_boxes) + clip_pad,
            max(float(b[3]) for b in valid_boxes) + clip_pad,
        )
        raw = page.get_text("rawdict", clip=clip_r) or {}
    except Exception:
        return None

    # Flatten rawdict characters in geometric order along with leading-space state.
    raw_chars: list[dict[str, Any]] = []
    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for rsp in ln.get("spans", []):
                r_font = str(rsp.get("font", ""))
                r_size = float(rsp.get("size", 0.0) or 0.0)
                chars = rsp.get("chars") or []
                pending_space = False
                for ch_d in chars:
                    ch_t = str(ch_d.get("c", ""))
                    if not ch_t:
                        continue
                    if ch_t.isspace():
                        pending_space = True
                        continue
                    cbb = ch_d.get("bbox")
                    if not cbb or len(cbb) != 4:
                        continue
                    orig = ch_d.get("origin")
                    oy = float(orig[1]) if (orig and len(orig) >= 2) else float(cbb[3])
                    raw_chars.append(
                        {
                            "c": ch_t,
                            "bbox": (float(cbb[0]), float(cbb[1]), float(cbb[2]), float(cbb[3])),
                            "cx": 0.5 * (float(cbb[0]) + float(cbb[2])),
                            "cy": 0.5 * (float(cbb[1]) + float(cbb[3])),
                            "oy": oy,
                            "font": r_font,
                            "size": r_size,
                            "space_before": pending_space,
                        }
                    )
                    pending_space = False

    if not raw_chars:
        return None

    out: list[ProdGlyphBox] = []
    used_indices: set[int] = set()
    ordered_spans = sorted(
        (sp for sp in spans if sp.get("bbox") and len(sp["bbox"]) == 4 and str(sp.get("text", "")).strip()),
        key=lambda sp: (float(sp["bbox"][1]), float(sp["bbox"][0])),
    )
    for sp in ordered_spans:
        sx0, sy0, sx1, sy1 = [float(v) for v in sp["bbox"]]
        s_txt = str(sp.get("text", ""))
        s_nonws = "".join(ch for ch in s_txt if not ch.isspace())
        s_font = str(sp.get("font", ""))
        s_size = float(sp.get("size", 0.0) or 0.0)
        matched_this_span: list[int] = []
        for idx, rc in enumerate(raw_chars):
            if idx in used_indices:
                continue
            if (
                sx0 - 0.6 <= rc["cx"] <= sx1 + 0.6
                and sy0 - 0.8 <= rc["cy"] <= sy1 + 0.8
                and (not s_size or abs(rc["size"] - s_size) <= max(0.35, 0.05 * s_size))
                and (not s_font or rc["font"] == s_font)
            ):
                matched_this_span.append(idx)

        matched_text = "".join(raw_chars[i]["c"] for i in matched_this_span)
        if matched_this_span and (
            matched_text == s_nonws
            or (len(matched_text) >= len(s_nonws) and s_nonws in matched_text)
        ):
            lead_sp = s_txt[: len(s_txt) - len(s_txt.lstrip())]
            prev_raw_x1: float | None = None
            first_emitted = False
            for idx in matched_this_span:
                rc = raw_chars[idx]
                used_indices.add(idx)
                exp_space = bool(rc["space_before"])
                if (not first_emitted) and bool(lead_sp):
                    exp_space = True
                if prev_raw_x1 is not None and (rc["bbox"][0] - prev_raw_x1) > 0.25 * max(rc["size"], 1.0):
                    exp_space = True
                gid_counter[0] += 1
                out.append(
                    ProdGlyphBox(
                        glyph_id=f"{gid_prefix}_{gid_counter[0]:05d}",
                        text=rc["c"],
                        bbox=rc["bbox"],
                        baseline_y=rc["oy"],
                        font_size=rc["size"] if rc["size"] > 0.0 else s_size,
                        font_name=rc["font"] or s_font,
                        block_id=block_id,
                        explicit_space_before=exp_space,
                    )
                )
                prev_raw_x1 = rc["bbox"][2]
                first_emitted = True
        else:
            # Clean per-span fallback when span was synthetically split/peeled.
            out.extend(_spans_to_glyphs([sp], block_id=block_id, gid_prefix=gid_prefix, gid_counter=gid_counter))
    return out


def _spans_to_glyphs(
    spans: Sequence[Mapping[str, Any]],
    *,
    block_id: str,
    gid_prefix: str,
    gid_counter: list[int],
) -> list[ProdGlyphBox]:
    """Synthesize per-character `ProdGlyphBox` items from PyMuPDF-style span dicts."""
    out: list[ProdGlyphBox] = []
    for sp in spans:
        txt = str(sp.get("text", ""))
        if not txt or not txt.strip():
            continue
        bb = sp.get("bbox")
        if not bb or len(bb) != 4:
            continue
        sx0, sy0, sx1, sy1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        if not all(math.isfinite(v) for v in (sx0, sy0, sx1, sy1)) or sx1 < sx0 or sy1 < sy0:
            continue
        fs = float(sp.get("size", 0.0) or 0.0)
        if fs <= 0.0:
            continue
        orig = sp.get("origin")
        oy = float(orig[1]) if (orig and len(orig) >= 2 and math.isfinite(float(orig[1]))) else sy1
        fn = str(sp.get("font", ""))
        n_total = max(1, len(txt))
        sw = max(0.0, sx1 - sx0)
        pending_space = bool(sp.get("explicit_space_before", False))
        for ci, ch in enumerate(txt):
            if ch.isspace():
                pending_space = True
                continue
            cx0 = sx0 + (sw * ci) / n_total
            cx1 = sx0 + (sw * (ci + 1)) / n_total
            gid_counter[0] += 1
            out.append(
                ProdGlyphBox(
                    glyph_id=f"{gid_prefix}_{gid_counter[0]:05d}",
                    text=ch,
                    bbox=(cx0, sy0, cx1, sy1),
                    baseline_y=oy,
                    font_size=fs,
                    font_name=fn,
                    block_id=block_id,
                    explicit_space_before=pending_space,
                )
            )
            pending_space = False
    return out


def _coalesce_glyphs(
    glyphs: Sequence[Any],
    body_font_size: float,
) -> list[Any]:
    """Coalesce adjacent digits/decimals and alpha words while passing through placeholders."""
    ordered = sorted(glyphs, key=lambda g: (float(g.bbox[0]), float(g.bbox[1])))
    deadzone = ADOPTED_BASELINE_JITTER_DEADZONE

    def _to_item(grp: list[ProdGlyphBox], kind: str) -> _ProdLayoutItem:
        if len(grp) == 1 and kind == "glyph":
            g = grp[0]
            return _ProdLayoutItem(
                kind="glyph",
                bbox=g.bbox,
                baseline_y=float(g.baseline_y),
                font_size=float(g.font_size),
                glyph=g,
                glyph_ids=(g.glyph_id,),
                text=g.text,
            )
        return _ProdLayoutItem(
            kind=kind,
            bbox=_union_bb(grp),
            baseline_y=float(statistics.median(float(g.baseline_y) for g in grp)),
            font_size=float(statistics.median(float(g.font_size) for g in grp)),
            glyph=None,
            glyph_ids=tuple(g.glyph_id for g in grp),
            text="".join(g.text for g in grp),
        )

    out: list[Any] = []
    i = 0
    n = len(ordered)
    while i < n:
        obj = ordered[i]
        if not isinstance(obj, ProdGlyphBox):
            out.append(obj)
            i += 1
            continue
        g = obj
        ch = g.text
        if ch in _NON_COALESCE_SINGLE:
            out.append(_to_item([g], "glyph"))
            i += 1
            continue

        if ch.isdigit():
            grp = [g]
            j = i + 1
            while j < n and isinstance(ordered[j], ProdGlyphBox):
                nxt = ordered[j]
                nc = nxt.text
                if nc in _NON_COALESCE_SINGLE or nxt.explicit_space_before:
                    break
                gap = float(nxt.bbox[0]) - float(grp[-1].bbox[2])
                dy = abs(float(nxt.baseline_y) - float(grp[-1].baseline_y))
                ref_fs = max(float(grp[-1].font_size), float(nxt.font_size), 1.0)
                if gap > 0.35 * ref_fs or dy > 2.0 * deadzone * ref_fs:
                    break
                if nc.isdigit():
                    grp.append(nxt)
                    j += 1
                    continue
                if (
                    nc == "."
                    and not any(x.text == "." for x in grp)
                    and (j + 1) < n
                    and isinstance(ordered[j + 1], ProdGlyphBox)
                    and ordered[j + 1].text.isdigit()
                    and not ordered[j + 1].explicit_space_before
                ):
                    grp.append(nxt)
                    j += 1
                    continue
                break
            out.append(_to_item(grp, "number" if len(grp) > 1 or grp[0].text.isdigit() else "glyph"))
            i = j
            continue

        if ch.isalpha() and ch.isascii():
            grp = [g]
            j = i + 1
            while j < n and isinstance(ordered[j], ProdGlyphBox):
                nxt = ordered[j]
                if (
                    nxt.text in _NON_COALESCE_SINGLE
                    or nxt.explicit_space_before
                    or not (nxt.text.isalpha() and nxt.text.isascii())
                ):
                    break
                gap = float(nxt.bbox[0]) - float(grp[-1].bbox[2])
                dy = abs(float(nxt.baseline_y) - float(grp[-1].baseline_y))
                ref_fs = max(float(grp[-1].font_size), float(nxt.font_size), 1.0)
                if gap > 0.35 * ref_fs or dy > 2.0 * deadzone * ref_fs:
                    break
                grp.append(nxt)
                j += 1
            out.append(_to_item(grp, "word" if len(grp) >= 2 else "glyph"))
            i = j
            continue

        out.append(_to_item([g], "glyph"))
        i += 1
    return out


def _fold_non_c5a_script_runs(
    collapsed: Sequence[Any],
    body_font_size: float,
) -> tuple[list[Any], list[list[_ProdLayoutItem]]]:
    """Fold 2D subscripts/superscripts started by non-sign script atoms (e.g. `w_{t+1}`, `x_{n+1}`).

    Never folds a sign in `C5A_SIGN_CHARS` that immediately follows a base (`10⁻⁶`, `K⁺`),
    so all C5a signed-exponent and B2 symbolic charge candidates stay directly in `seq_out`
    for `evaluate_c5a_sign_position`. Returns `(folded_seq, inner_script_slices)`.
    """
    deadzone = ADOPTED_BASELINE_JITTER_DEADZONE
    s_max_ratio = ADOPTED_FB_SMALL_BODY_PARAMS["S_MAX_RATIO"]
    folded: list[Any] = []
    script_slices: list[list[_ProdLayoutItem]] = []
    i = 0
    n = len(collapsed)
    while i < n:
        tok = collapsed[i]
        is_op_or_delim = (
            isinstance(tok, _ProdLayoutItem)
            and tok.kind == "glyph"
            and tok.text in (_BINARY_OR_REL_OPS | C5A_SIGN_CHARS)
        )
        can_attach = (
            bool(folded)
            and isinstance(tok, _ProdLayoutItem)
            and not is_op_or_delim
            and not (
                isinstance(folded[-1], _ProdLayoutItem)
                and folded[-1].kind == "glyph"
                and folded[-1].text in _BINARY_OR_REL_OPS
            )
        )
        if can_attach:
            anc = folded[-1]
            anc_fs = float(anc.font_size)
            anc_by = float(anc.baseline_y)
            tok_fs = float(tok.font_size)
            tok_by = float(tok.baseline_y)
            dx = float(tok.bbox[0]) - float(anc.bbox[2])
            is_script_sz = tok_fs <= s_max_ratio * anc_fs or tok_fs <= 0.86 * body_font_size
            # Require genuine subscript drop OR non-numeric/non-sign superscript start
            # (never absorb a standalone C5a base+sign like `10` followed by `−6`).
            is_sub = tok_by - anc_by > max(1.0, 2.0 * deadzone * anc_fs)
            is_sup_non_num = (
                (not B1_BASE_RE.match(tok.text))
                and (anc_by - tok_by > max(1.0, 2.0 * deadzone * anc_fs))
            )
            if -0.25 * anc_fs <= dx <= 0.70 * anc_fs and is_script_sz and (is_sub or is_sup_non_num):
                run: list[_ProdLayoutItem] = [tok]
                k = i + 1
                while k < n and isinstance(collapsed[k], _ProdLayoutItem):
                    nxt = collapsed[k]
                    gap = float(nxt.bbox[0]) - float(run[-1].bbox[2])
                    dy_script = abs(float(nxt.baseline_y) - tok_by)
                    if (
                        -0.15 * tok_fs <= gap <= 0.55 * tok_fs
                        and float(nxt.font_size) <= max(tok_fs + 1.2, s_max_ratio * anc_fs)
                        and dy_script <= max(1.4, 2.0 * deadzone * max(tok_fs, body_font_size * 0.7))
                        and nxt.text not in ("=", "≠", "<", ">", "≤", "≥", ")", "]", "}", ",")
                    ):
                        run.append(nxt)
                        k += 1
                    else:
                        break
                if any(it.text in C5A_SIGN_CHARS for it in run):
                    script_slices.append(list(run))
                if isinstance(anc, _ProdScriptAttachment):
                    if is_sub:
                        anc.sub_items = anc.sub_items + tuple(run)
                    else:
                        anc.sup_items = anc.sup_items + tuple(run)
                    anc.bbox = _union_bb([anc, *run])
                else:
                    folded[-1] = _ProdScriptAttachment(
                        kind="script_attachment",
                        bbox=_union_bb([anc, *run]),
                        baseline_y=anc_by,
                        font_size=anc_fs,
                        sub_items=tuple(run) if is_sub else (),
                        sup_items=() if is_sub else tuple(run),
                    )
                i = k
                continue
        folded.append(tok)
        i += 1
    return folded, script_slices


def _group_brackets_and_evaluate(
    seq: Sequence[Any],
    *,
    body_font_size: float,
    structural_context_kind: str,
    line_context_glyphs: Sequence[ProdGlyphBox],
    glyph_lookup: Mapping[str, ProdGlyphBox],
    parent_baseline_context: BaselineContext | None,
) -> C5aCheckpointResult:
    """Group balanced delimiters and attached scripts like `builder.py`, then evaluate C5a."""
    # Step 1: Collapse balanced `( ... )`, `[ ... ]`, `{ ... }` into `_ProdBracketedGroupItem`
    collapsed: list[Any] = []
    inner_slices: list[tuple[str, list[Any]]] = []

    idx = 0
    while idx < len(seq):
        cur = seq[idx]
        if isinstance(cur, _ProdLayoutItem) and cur.kind == "glyph" and cur.text in _CLOSE_FOR_OPEN:
            open_ch = cur.text
            close_ch = _CLOSE_FOR_OPEN[open_ch]
            depth = 1
            j = idx + 1
            close_idx = -1
            while j < len(seq):
                t = seq[j]
                if isinstance(t, _ProdLayoutItem) and t.kind == "glyph":
                    if t.text in _CLOSE_FOR_OPEN:
                        depth += 1
                    elif t.text in _CLOSE_PARENS:
                        depth -= 1
                        if depth == 0:
                            close_idx = j
                            break
                j += 1
            if close_idx > idx + 1 and isinstance(seq[close_idx], _ProdLayoutItem) and seq[close_idx].text == close_ch:
                sub = list(seq[idx + 1 : close_idx])
                span_items = list(seq[idx : close_idx + 1])
                span_bb = _union_bb(span_items)
                inner_slices.append(("BRACKETED_GROUP", sub))
                collapsed.append(
                    _ProdBracketedGroupItem(
                        kind="bracketed_group",
                        bbox=span_bb,
                        baseline_y=float(cur.baseline_y),
                        font_size=float(cur.font_size),
                        glyph_ids=tuple(gid for it in span_items for gid in getattr(it, "glyph_ids", ()) or ()),
                    )
                )
                idx = close_idx + 1
                continue
        collapsed.append(cur)
        idx += 1

    # Step 1b: Fold non-C5a-sign 2D subscript/superscript runs (`w_{t+1}`, `x_{n+1}`) before baseline resolve.
    folded, script_slices = _fold_non_c5a_script_runs(collapsed, body_font_size)

    # Step 2: Resolve explicit DEC-C01 / UI-04 baseline_context for this level
    bctx = resolve_baseline_context(
        folded,
        body_font_size=body_font_size,
        structural_context_kind=structural_context_kind,
        line_context_glyphs=line_context_glyphs,
        parent_baseline_context=parent_baseline_context,
        glyph_lookup=glyph_lookup,
    )

    # Step 3: Evaluate C5a at each surviving top-level sign position
    s_idx = 0
    while s_idx < len(folded):
        tok = folded[s_idx]
        if isinstance(tok, _ProdLayoutItem) and tok.kind == "glyph" and tok.text in C5A_SIGN_CHARS:
            # Baseline math-axis fraction-join pass-through: full-body-size `+` / `−`
            # centered vertically on an adjacent fraction bar axis between stacked fractions.
            adj_frac = None
            if s_idx > 0 and isinstance(folded[s_idx - 1], _ProdFractionPlaceholder):
                adj_frac = folded[s_idx - 1]
            elif (s_idx + 1) < len(folded) and isinstance(folded[s_idx + 1], _ProdFractionPlaceholder):
                adj_frac = folded[s_idx + 1]
            if adj_frac is not None and float(tok.font_size) >= 0.88 * body_font_size:
                sign_cy = 0.5 * (float(tok.bbox[1]) + float(tok.bbox[3]))
                if abs(sign_cy - float(adj_frac.bar_y)) <= 0.42 * body_font_size:
                    s_idx += 1
                    continue

            res = evaluate_c5a_sign_position(
                folded,
                s_idx,
                glyph_lookup=glyph_lookup,
                baseline_context=bctx,
                layout_item_cls=_ProdLayoutItem,
                script_attachment_cls=_ProdScriptAttachment,
            )
            if res.action == "FAIL_CLOSED":
                return res
        s_idx += 1

    # Step 3b: Evaluate each folded script slice against its OWN local script baseline (`w_{t+1}` vs `e^{10⁻⁵}`)
    for scr_slice in script_slices:
        scr_fs = max(float(statistics.median(float(it.font_size) for it in scr_slice)), 1.0)
        scr_res = _group_brackets_and_evaluate(
            scr_slice,
            body_font_size=scr_fs,
            structural_context_kind="SCRIPT_SLICE",
            line_context_glyphs=(),
            glyph_lookup=glyph_lookup,
            parent_baseline_context=None,
        )
        if scr_res.action == "FAIL_CLOSED":
            return scr_res

    # Step 4: Recursively evaluate bracketed inner slices (with bounded coherent parent inheritance
    # and comma-split tuple/interval arguments matching `builder.py`!).
    for sub_kind, sub_items in inner_slices:
        parts: list[list[Any]] = []
        cur_part: list[Any] = []
        d = 0
        for it in sub_items:
            if isinstance(it, _ProdLayoutItem) and it.kind == "glyph":
                if it.text in _CLOSE_FOR_OPEN:
                    d += 1
                elif it.text in _CLOSE_PARENS and d > 0:
                    d -= 1
                elif it.text == "," and d == 0:
                    parts.append(cur_part)
                    cur_part = []
                    continue
            cur_part.append(it)
        parts.append(cur_part)
        for part in parts:
            if not part:
                continue
            sub_res = _group_brackets_and_evaluate(
                part,
                body_font_size=body_font_size,
                structural_context_kind=sub_kind,
                line_context_glyphs=(),
                glyph_lookup=glyph_lookup,
                parent_baseline_context=bctx,
            )
            if sub_res.action == "FAIL_CLOSED":
                return sub_res

    return C5aCheckpointResult("PASS_THROUGH", None, "ROW_01_NON_C5A_SIGN")


def _partition_by_fraction_bars_and_limits(
    glyphs: Sequence[ProdGlyphBox],
    hbars: Sequence[Mapping[str, Any]],
    body_font_size: float,
) -> tuple[list[Any], list[tuple[str, list[ProdGlyphBox]]]]:
    """Replace vector fraction bars with atomic placeholders and extract stacked big-op limits.

    Returns `(top_sequence_with_placeholders, [(slice_kind, slice_glyphs), ...])`.
    Keeping atomic `_ProdFractionPlaceholder` items in `top_sequence` guarantees that outer
    operators like `+` in `∂f₁/∂g₁ + ∂f₂/∂g₂` retain left/right neighbors instead of starting at idx=0.
    """
    assigned: set[str] = set()
    placeholders: list[_ProdFractionPlaceholder] = []
    sub_slices: list[tuple[str, list[ProdGlyphBox]]] = []

    norm_bars: list[tuple[float, float, float]] = []
    for hb in hbars or ():
        rect = hb.get("rect")
        if rect is None:
            continue
        bx0, by0, bx1, by1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        if (by1 - by0) <= 2.2 and (bx1 - bx0) >= 3.5:
            norm_bars.append((bx0, 0.5 * (by0 + by1), bx1))

    if norm_bars and glyphs:
        gx0 = min(float(g.bbox[0]) for g in glyphs)
        gy0 = min(float(g.bbox[1]) for g in glyphs)
        gx1 = max(float(g.bbox[2]) for g in glyphs)
        gy1 = max(float(g.bbox[3]) for g in glyphs)
        local_bars = sorted(
            (
                b
                for b in norm_bars
                if b[2] >= gx0 - 2.0 and b[0] <= gx1 + 2.0 and gy0 - 2.0 <= b[1] <= gy1 + 2.0
            ),
            key=lambda b: (b[2] - b[0], b[1], b[0]),
        )
        max_bar_span = 1.15 * body_font_size
        anchor_gap = 0.55 * body_font_size
        for b_idx, (bx0, by_mid, bx1) in enumerate(local_bars):
            bw = bx1 - bx0
            upper_wall = max(
                (ob[1] for oi, ob in enumerate(local_bars) if oi != b_idx and ob[1] < by_mid - 2.0 and ob[2] >= bx0 - 2.0 and ob[0] <= bx1 + 2.0),
                default=float("-inf"),
            )
            lower_wall = min(
                (ob[1] for oi, ob in enumerate(local_bars) if oi != b_idx and ob[1] > by_mid + 2.0 and ob[2] >= bx0 - 2.0 and ob[0] <= bx1 + 2.0),
                default=float("inf"),
            )
            cand_above: list[ProdGlyphBox] = []
            cand_below: list[ProdGlyphBox] = []
            for g in glyphs:
                if g.glyph_id in assigned or _LARGE_OP_FONT_RE.search(g.font_name):
                    continue
                gx0_g, gy0_g, gx1_g, gy1_g = g.bbox
                cx = 0.5 * (gx0_g + gx1_g)
                cy = 0.5 * (gy0_g + gy1_g)
                if not ((bx0 - 2.5) <= cx <= (bx1 + 2.5) and (gx1_g - gx0_g) <= max(bw + 8.0, bw * 1.6)):
                    continue
                if cy < by_mid and gy1_g <= by_mid + 2.5 and (by_mid - gy1_g) <= max_bar_span and cy > upper_wall + 1.0:
                    cand_above.append(g)
                elif cy > by_mid and gy0_g >= by_mid - 2.5 and (gy0_g - by_mid) <= max_bar_span and cy < lower_wall - 1.0:
                    cand_below.append(g)
            # Tight anchor growth from glyphs directly adjacent to `by_mid`
            num_anchors = [g for g in cand_above if (by_mid - float(g.bbox[3])) <= anchor_gap]
            den_anchors = [g for g in cand_below if (float(g.bbox[1]) - by_mid) <= anchor_gap]
            if not num_anchors or not den_anchors:
                continue
            band_top = min(float(g.bbox[1]) for g in num_anchors)
            num: list[ProdGlyphBox] = []
            for g in sorted(cand_above, key=lambda item: -float(item.bbox[3])):
                if float(g.bbox[3]) >= band_top - 0.5:
                    num.append(g)
                    band_top = min(band_top, float(g.bbox[1]))
            band_bot = max(float(g.bbox[3]) for g in den_anchors)
            den: list[ProdGlyphBox] = []
            for g in sorted(cand_below, key=lambda item: float(item.bbox[1])):
                if float(g.bbox[1]) <= band_bot + 0.5:
                    den.append(g)
                    band_bot = max(band_bot, float(g.bbox[3]))
            if num and den:
                frac_all = num + den
                for g in frac_all:
                    assigned.add(g.glyph_id)
                sub_slices.append(("NESTED_FRACTION", num))
                sub_slices.append(("NESTED_FRACTION", den))
                placeholders.append(
                    _ProdFractionPlaceholder(
                        kind="fraction",
                        bbox=_union_bb(frac_all),
                        baseline_y=by_mid + 0.28 * body_font_size,
                        font_size=body_font_size,
                        bar_y=by_mid,
                        glyph_ids=tuple(g.glyph_id for g in frac_all),
                    )
                )

    # Extract stacked limits strictly above/below large operators (`\sum_{i=1}^N`, up to 1.02 * body_font_size)
    large_ops = [g for g in glyphs if g.glyph_id not in assigned and _LARGE_OP_FONT_RE.search(g.font_name)]
    for op in large_ops:
        ox0, oy0, ox1, oy1 = op.bbox
        ocx = 0.5 * (ox0 + ox1)
        upper: list[ProdGlyphBox] = []
        lower: list[ProdGlyphBox] = []
        for g in glyphs:
            if g.glyph_id in assigned or g.glyph_id == op.glyph_id:
                continue
            if _LARGE_OP_FONT_RE.search(g.font_name) or float(g.font_size) > 1.02 * body_font_size:
                continue
            gcx = 0.5 * (float(g.bbox[0]) + float(g.bbox[2]))
            horiz_lim = (
                0.85 * body_font_size
                if float(g.font_size) > 0.88 * body_font_size
                else max(14.0, 1.4 * body_font_size)
            )
            if abs(gcx - ocx) <= horiz_lim:
                if float(g.bbox[3]) <= oy0 + 3.0 and (oy0 - float(g.bbox[3])) <= 1.2 * body_font_size:
                    upper.append(g)
                elif float(g.bbox[1]) >= oy1 - 3.0 and (float(g.bbox[1]) - oy1) <= 1.2 * body_font_size:
                    lower.append(g)
        if upper:
            for g in upper:
                assigned.add(g.glyph_id)
            sub_slices.append(("BIG_OP_LIMIT", upper))
        if lower:
            for g in lower:
                assigned.add(g.glyph_id)
            sub_slices.append(("BIG_OP_LIMIT", lower))

    top_seq: list[Any] = [g for g in glyphs if g.glyph_id not in assigned] + placeholders
    return top_seq, sub_slices


def _cluster_glyphs_by_visual_lines(
    seq: Sequence[Any],
    body_font_size: float,
) -> list[list[Any]]:
    """Group multi-line elements and stacked matrix rows cleanly into visual baseline lines."""
    if not seq:
        return []
    main_g = [
        g
        for g in seq
        if isinstance(g, ProdGlyphBox)
        and (not _LARGE_OP_FONT_RE.search(g.font_name))
        and (g.text not in C5A_SIGN_CHARS)
        and float(g.font_size) >= body_font_size * 0.86
    ]
    if not main_g:
        main_g = [
            g
            for g in seq
            if isinstance(g, ProdGlyphBox)
            and (not _LARGE_OP_FONT_RE.search(g.font_name))
            and (g.text not in C5A_SIGN_CHARS)
        ]
    if not main_g:
        return [list(seq)]

    band_ys: list[float] = []
    for g in sorted(main_g, key=lambda x: float(x.baseline_y)):
        by = float(g.baseline_y)
        if not band_ys or abs(by - band_ys[-1]) > body_font_size * 0.42:
            band_ys.append(by)
        else:
            band_ys[-1] = 0.7 * band_ys[-1] + 0.3 * by

    if len(band_ys) <= 1:
        return [list(seq)]

    lines: list[list[Any]] = [[] for _ in band_ys]
    for obj in seq:
        cy = 0.5 * (float(obj.bbox[1]) + float(obj.bbox[3]))
        if isinstance(obj, ProdGlyphBox) and (not _LARGE_OP_FONT_RE.search(obj.font_name)) and float(obj.font_size) >= body_font_size * 0.86:
            ref_y = float(obj.baseline_y)
        elif isinstance(obj, ProdGlyphBox):
            ref_y = cy + body_font_size * 0.20
        else:
            ref_y = float(obj.baseline_y)
        best_li = min(range(len(band_ys)), key=lambda li: abs(band_ys[li] - ref_y))
        lines[best_li].append(obj)
    return [ln for ln in lines if ln]


def evaluate_production_spans_c5a(
    spans: Sequence[Mapping[str, Any]],
    *,
    line_context_spans: Sequence[Mapping[str, Any]] = (),
    body_font_size: float = 10.5,
    page: Any | None = None,
    region_bbox: Sequence[float] | None = None,
    hbars: Sequence[Mapping[str, Any]] = (),
    page_number: int = 1,
    block_id: str = "blk_0",
    structural_context_kind: str = "STANDALONE_INLINE",
    pre_built_glyphs: Sequence[ProdGlyphBox] | None = None,
    pre_built_line_context: Sequence[ProdGlyphBox] = (),
) -> ProductionC5aGuardResult:
    """Evaluate production PDF spans against accepted Stage 15 C5a Gate D (`rev10`) rules.

    Returns `ProductionC5aGuardResult(intercepted=False)` if no C5a sign fails closed, or
    `ProductionC5aGuardResult(intercepted=True, ...)` whenever C5a / DEC-C01 / UI-04 / UI-05 /
    OD-4 / OD-5 fails closed (`AMBIGUOUS` / `INSUFFICIENT_GEOMETRY` / `UNSUPPORTED_STRUCTURE`).
    """
    del page_number  # reserved for provenance parity

    if pre_built_glyphs is None:
        if not spans:
            return ProductionC5aGuardResult(intercepted=False)
        joined_text = "".join(str(sp.get("text", "")) for sp in spans)
        if not any(ch in C5A_SIGN_CHARS for ch in joined_text):
            return ProductionC5aGuardResult(intercepted=False)

    gid_counter = [0]
    if pre_built_glyphs is not None:
        glyphs = list(pre_built_glyphs)
        ctx_glyphs = list(pre_built_line_context)
    else:
        raw_g = _extract_rawdict_chars_for_spans(
            page, spans, block_id=block_id, gid_prefix=f"{block_id}_reg", gid_counter=gid_counter
        )
        if raw_g is not None and raw_g:
            glyphs = raw_g
        else:
            glyphs = _spans_to_glyphs(
                spans, block_id=block_id, gid_prefix=f"{block_id}_reg", gid_counter=gid_counter
            )

        # Build same-line context glyphs excluding spans overlapping the target `region_bbox`.
        ctx_glyphs = []
        if line_context_spans:
            reg_bb = tuple(float(v) for v in region_bbox) if (region_bbox and len(region_bbox) == 4) else None
            filtered_ctx_spans: list[Mapping[str, Any]] = []
            for csp in line_context_spans:
                cbb = csp.get("bbox")
                if not cbb or len(cbb) != 4 or not str(csp.get("text", "")).strip():
                    continue
                if reg_bb is not None:
                    cx0, cy0, cx1, cy1 = [float(v) for v in cbb]
                    ix0, iy0, ix1, iy1 = max(cx0, reg_bb[0]), max(cy0, reg_bb[1]), min(cx1, reg_bb[2]), min(cy1, reg_bb[3])
                    area_c = max(1e-6, (cx1 - cx0) * (cy1 - cy0))
                    if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) / area_c >= 0.40:
                        continue
                filtered_ctx_spans.append(csp)
            if filtered_ctx_spans:
                raw_ctx = _extract_rawdict_chars_for_spans(
                    page,
                    filtered_ctx_spans,
                    block_id=block_id,
                    gid_prefix=f"{block_id}_ctx",
                    gid_counter=gid_counter,
                )
                if raw_ctx is not None:
                    ctx_glyphs = raw_ctx
                else:
                    ctx_glyphs = _spans_to_glyphs(
                        filtered_ctx_spans,
                        block_id=block_id,
                        gid_prefix=f"{block_id}_ctx",
                        gid_counter=gid_counter,
                    )

    if not glyphs:
        return ProductionC5aGuardResult(intercepted=False)

    # Filter any context glyphs accidentally duplicating region glyph bboxes.
    if ctx_glyphs:
        reg_coords = {
            (g.text, round(g.bbox[0], 1), round(g.bbox[1], 1), round(g.bbox[2], 1), round(g.bbox[3], 1))
            for g in glyphs
        }
        ctx_glyphs = [
            g
            for g in ctx_glyphs
            if (g.text, round(g.bbox[0], 1), round(g.bbox[1], 1), round(g.bbox[2], 1), round(g.bbox[3], 1))
            not in reg_coords
        ]

    # UI-05 Layer 2 glyph_id uniqueness validation across the region's lookup.
    try:
        glyph_lookup = build_glyph_lookup(glyphs)
    except SignedExponentError as exc:
        return ProductionC5aGuardResult(
            intercepted=True,
            outcome=exc.outcome,
            rule_id="UI05_GLYPH_ID_INTEGRITY",
            reason=exc.reason,
            evidence=exc.evidence,
        )

    # Partition around horizontal fraction bars & big-op stacked limits FIRST while keeping
    # atomic `_ProdFractionPlaceholder` items in the outer row sequence.
    top_seq, sub_slices = _partition_by_fraction_bars_and_limits(glyphs, hbars, body_font_size)
    top_lines = _cluster_glyphs_by_visual_lines(top_seq, body_font_size) if top_seq else []
    anchor_line_contexts: list[tuple[float, BaselineContext]] = []

    for line_elems in top_lines:
        line_glyphs = [e for e in line_elems if isinstance(e, ProdGlyphBox)]
        top_items = _coalesce_glyphs(line_elems, body_font_size)
        line_ctx = resolve_baseline_context(
            top_items,
            body_font_size=body_font_size,
            structural_context_kind=structural_context_kind,
            line_context_glyphs=ctx_glyphs if len(top_lines) == 1 else (),
            glyph_lookup=glyph_lookup,
        )
        if line_glyphs:
            line_y = float(statistics.median(float(g.baseline_y) for g in line_glyphs))
            anchor_line_contexts.append((line_y, line_ctx))

        if not any(g.text in C5A_SIGN_CHARS for g in line_glyphs):
            continue
        res = _group_brackets_and_evaluate(
            top_items,
            body_font_size=body_font_size,
            structural_context_kind=structural_context_kind,
            line_context_glyphs=ctx_glyphs if len(top_lines) == 1 else (),
            glyph_lookup=glyph_lookup,
            parent_baseline_context=None,
        )
        if res.action == "FAIL_CLOSED":
            return ProductionC5aGuardResult(
                intercepted=True,
                outcome=res.outcome,
                rule_id=res.rule_id,
                reason=res.reason,
                evidence=res.evidence,
            )

    for slice_kind, slice_glyphs in sub_slices:
        if not any(g.text in C5A_SIGN_CHARS for g in slice_glyphs):
            continue
        slice_y = float(statistics.median(float(g.baseline_y) for g in slice_glyphs))
        nearest_parent: BaselineContext | None = None
        if anchor_line_contexts:
            _, nearest_parent = min(anchor_line_contexts, key=lambda pair: abs(pair[0] - slice_y))
        eff_fs = (
            max(float(statistics.median(float(g.font_size) for g in slice_glyphs)), 1.0)
            if slice_kind == "BIG_OP_LIMIT"
            else body_font_size
        )
        items = _coalesce_glyphs(slice_glyphs, eff_fs)
        res = _group_brackets_and_evaluate(
            items,
            body_font_size=eff_fs,
            structural_context_kind=slice_kind,
            line_context_glyphs=(),
            glyph_lookup=glyph_lookup,
            parent_baseline_context=nearest_parent if slice_kind == "NESTED_FRACTION" else None,
        )
        if res.action == "FAIL_CLOSED":
            return ProductionC5aGuardResult(
                intercepted=True,
                outcome=res.outcome,
                rule_id=res.rule_id,
                reason=res.reason,
                evidence=res.evidence,
            )

    return ProductionC5aGuardResult(intercepted=False)


def evaluate_production_1d_nodes_c5a(
    nodes: Sequence[Mapping[str, Any]],
    *,
    body_font_size: float = 10.5,
    page: Any | None = None,
    line_context_spans: Sequence[Mapping[str, Any]] = (),
    block_id: str = "blk_0",
    structural_context_kind: str = "DISPLAY_EQUATION",
) -> ProductionC5aGuardResult:
    """Evaluate a single 1D leaf node list (row, cell, fraction num/den, limit) via Gate D rev10.

    Reuses `mathematics.py`'s recursive 2D decomposition (`_fold_fraction_bars`,
    `_fold_delimiters_and_cases`, `_fold_big_ops`, `_cluster_nodes_by_rows`) so complex
    matrices, stacked summations, and fractions are cleanly isolated per leaf before C5a.
    """
    raw_spans: list[dict[str, Any]] = []
    atom_placeholders: list[_ProdFractionPlaceholder] = []
    for n in nodes:
        kind = n.get("kind")
        if kind == "raw":
            if n.get("is_cmex"):
                # Already-unpaired tall CMEX bracket/op treated as atomic placeholder
                atom_placeholders.append(
                    _ProdFractionPlaceholder(
                        kind="atom",
                        bbox=(float(n["x0"]), float(n["y0"]), float(n["x1"]), float(n["y1"])),
                        baseline_y=float(n.get("oy", n["y1"])),
                        font_size=float(body_font_size),
                        bar_y=float(n.get("cy", 0.5 * (float(n["y0"]) + float(n["y1"])))),
                        glyph_ids=(),
                    )
                )
                continue
            txt = str(n.get("text", ""))
            if not txt.strip():
                continue
            raw_spans.append(
                {
                    "text": txt,
                    "font": str(n.get("font", "")),
                    "size": float(n.get("size", body_font_size) or body_font_size),
                    "bbox": [float(n["x0"]), float(n["y0"]), float(n["x1"]), float(n["y1"])],
                    "origin": (float(n["x0"]), float(n.get("oy", n["y1"]))),
                }
            )
        elif kind in ("atom", "cmex_delim"):
            atom_placeholders.append(
                _ProdFractionPlaceholder(
                    kind="atom",
                    bbox=(float(n["x0"]), float(n["y0"]), float(n["x1"]), float(n["y1"])),
                    baseline_y=float(n.get("oy", n["y1"])),
                    font_size=float(body_font_size),
                    bar_y=float(n.get("cy", 0.5 * (float(n["y0"]) + float(n["y1"])))),
                    glyph_ids=(),
                )
            )

    if not raw_spans:
        return ProductionC5aGuardResult(intercepted=False)
    if not any(ch in C5A_SIGN_CHARS for sp in raw_spans for ch in sp["text"]):
        return ProductionC5aGuardResult(intercepted=False)

    gid_counter = [0]
    raw_g = _extract_rawdict_chars_for_spans(
        page, raw_spans, block_id=block_id, gid_prefix=f"{block_id}_leaf", gid_counter=gid_counter
    )
    glyphs = raw_g if (raw_g is not None and raw_g) else _spans_to_glyphs(
        raw_spans, block_id=block_id, gid_prefix=f"{block_id}_leaf", gid_counter=gid_counter
    )
    if not glyphs:
        return ProductionC5aGuardResult(intercepted=False)

    # Matrix column-separator cell: a single isolated full-body-size operator cell (e.g.
    # `mat(frac1, +, frac2)`) has no operands to form a signed exponent and is unambiguous.
    if (
        structural_context_kind == "MATRIX_CELL"
        and not atom_placeholders
        and len(glyphs) == 1
        and glyphs[0].text in C5A_SIGN_CHARS
        and float(glyphs[0].font_size) >= 0.88 * body_font_size
    ):
        return ProductionC5aGuardResult(intercepted=False)

    ctx_glyphs: list[ProdGlyphBox] = []
    if line_context_spans:
        reg_bb = (
            min(float(sp["bbox"][0]) for sp in raw_spans),
            min(float(sp["bbox"][1]) for sp in raw_spans),
            max(float(sp["bbox"][2]) for sp in raw_spans),
            max(float(sp["bbox"][3]) for sp in raw_spans),
        )
        filtered_ctx = []
        for csp in line_context_spans:
            cbb = csp.get("bbox")
            if not cbb or len(cbb) != 4 or not str(csp.get("text", "")).strip():
                continue
            cx0, cy0, cx1, cy1 = [float(v) for v in cbb]
            ix0, iy0, ix1, iy1 = max(cx0, reg_bb[0]), max(cy0, reg_bb[1]), min(cx1, reg_bb[2]), min(cy1, reg_bb[3])
            area_c = max(1e-6, (cx1 - cx0) * (cy1 - cy0))
            if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) / area_c >= 0.40:
                continue
            filtered_ctx.append(csp)
        if filtered_ctx:
            raw_ctx = _extract_rawdict_chars_for_spans(
                page, filtered_ctx, block_id=block_id, gid_prefix=f"{block_id}_lctx", gid_counter=gid_counter
            )
            ctx_glyphs = raw_ctx if raw_ctx is not None else _spans_to_glyphs(
                filtered_ctx, block_id=block_id, gid_prefix=f"{block_id}_lctx", gid_counter=gid_counter
            )
        if ctx_glyphs:
            reg_coords = {
                (g.text, round(g.bbox[0], 1), round(g.bbox[1], 1), round(g.bbox[2], 1), round(g.bbox[3], 1))
                for g in glyphs
            }
            ctx_glyphs = [
                g
                for g in ctx_glyphs
                if (g.text, round(g.bbox[0], 1), round(g.bbox[1], 1), round(g.bbox[2], 1), round(g.bbox[3], 1))
                not in reg_coords
            ]

    try:
        glyph_lookup = build_glyph_lookup(glyphs)
    except SignedExponentError as exc:
        return ProductionC5aGuardResult(
            intercepted=True,
            outcome=exc.outcome,
            rule_id="UI05_GLYPH_ID_INTEGRITY",
            reason=exc.reason,
            evidence=exc.evidence,
        )

    seq: list[Any] = list(glyphs) + list(atom_placeholders)
    for sub_seq in _cluster_glyphs_by_visual_lines(seq, body_font_size):
        sub_glyphs = [x for x in sub_seq if isinstance(x, ProdGlyphBox)]
        if not any(g.text in C5A_SIGN_CHARS for g in sub_glyphs):
            continue
        items = _coalesce_glyphs(sub_seq, body_font_size)
        res = _group_brackets_and_evaluate(
            items,
            body_font_size=body_font_size,
            structural_context_kind=structural_context_kind,
            line_context_glyphs=ctx_glyphs,
            glyph_lookup=glyph_lookup,
            parent_baseline_context=None,
        )
        if res.action == "FAIL_CLOSED":
            return ProductionC5aGuardResult(
                intercepted=True,
                outcome=res.outcome,
                rule_id=res.rule_id,
                reason=res.reason,
                evidence=res.evidence,
            )
    return ProductionC5aGuardResult(intercepted=False)

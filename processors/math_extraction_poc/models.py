"""Typed geometry input, normalized coordinate, and audit decision models for Stage 8 PoC."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from processors.math_extraction_poc.font_registry import is_dedicated_math_font
from processors.math_ir import MathExpression


class DecisionOutcome(str, Enum):
    """Explicit auditable outcome categories for geometric extraction decisions."""

    ACCEPTED = "accepted"
    AMBIGUOUS = "ambiguous"
    REJECTED = "rejected"
    INSUFFICIENT_GEOMETRY = "insufficient_geometry"
    UNSUPPORTED_STRUCTURE = "unsupported_structure"


def union_bboxes(bboxes: Sequence[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    """Return the enclosing bounding box for a non-empty sequence of boxes."""
    if not bboxes:
        raise ValueError("union_bboxes requires at least one bounding box")
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


@dataclass(frozen=True)
class GlyphBox:
    """Minimal dependency-light glyph input preserving geometry, font, and provenance."""

    glyph_id: str
    text: str
    bbox: tuple[float, float, float, float]
    baseline_y: float
    font_size: float
    font_name: str
    font_flags: int = 0
    page_number: int = 1
    reading_order: int = 0
    line_dir: tuple[float, float] = (1.0, 0.0)
    block_id: str | None = None
    source_text: str | None = None
    explicit_space_before: bool = False

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def is_bold(self) -> bool:
        fn = self.font_name.lower()
        return bool(self.font_flags & 16) or ("bold" in fn) or ("-bd" in fn)

    @property
    def is_italic(self) -> bool:
        fn = self.font_name.lower()
        return bool(self.font_flags & 2) or ("italic" in fn) or ("oblique" in fn)

    @property
    def is_math_font(self) -> bool:
        return is_dedicated_math_font(self.font_name)


@dataclass(frozen=True)
class VectorLine:
    """Extracted vector stroke or thin filled rule (candidate fraction bar or bracket segment)."""

    line_id: str
    bbox: tuple[float, float, float, float]
    stroke_width: float
    page_number: int = 1
    orientation: str = "horizontal"

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def effective_thickness(self) -> float:
        return max(self.height if self.orientation == "horizontal" else self.width, self.stroke_width, 0.2)

    @property
    def aspect_ratio(self) -> float:
        span = self.width if self.orientation == "horizontal" else self.height
        return span / self.effective_thickness


@dataclass(frozen=True)
class PageGeometryMetadata:
    """Page-level coordinate frame, rotation, CropBox/MediaBox offsets, and layout info."""

    page_number: int
    rotation: int
    mediabox: tuple[float, float, float, float]
    cropbox: tuple[float, float, float, float]
    page_rect: tuple[float, float, float, float]
    cropbox_offset: tuple[float, float]
    normalized_angle: int
    body_font_size: float
    column_gutter_x: float | None = None
    column_count: int = 1


@dataclass(frozen=True)
class NormalizedPageGeometry:
    """Normalized page glyphs and vector lines in consistent upright page coordinates."""

    metadata: PageGeometryMetadata
    glyphs: tuple[GlyphBox, ...]
    vector_lines: tuple[VectorLine, ...]
    dropped_glyph_count: int = 0


@dataclass(frozen=True)
class ExtractionDecision:
    """Auditable record of a structural extraction step, evidence, and uncertainty."""

    decision_id: str
    candidate_type: str
    outcome: str
    source_glyph_ids: tuple[str, ...]
    source_bboxes: tuple[tuple[float, float, float, float], ...]
    evidence: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    confidence_calibrated: bool = False
    rejected_alternatives: tuple[str, ...] = ()
    constructed_node_type: str | None = None
    validation_status: str = "not_run"
    uncertainty_reason: str | None = None


@dataclass(frozen=True)
class MathRegionCandidate:
    """Isolated mathematical expression region grouped from normalized 2D geometry."""

    region_id: str
    page_number: int
    column_index: int
    bbox: tuple[float, float, float, float]
    glyphs: tuple[GlyphBox, ...]
    vector_lines: tuple[VectorLine, ...]
    source_text: str
    is_inline: bool = False
    block_id: str | None = None
    pre_decisions: tuple[ExtractionDecision, ...] = ()
    line_context_glyphs: tuple[GlyphBox, ...] = ()


@dataclass(frozen=True)
class RegionExtractionResult:
    """Extraction outcome, constructed MathIR tree (if unambiguous), and audit decisions."""

    region_id: str
    page_number: int
    column_index: int
    bbox: tuple[float, float, float, float]
    source_text: str
    outcome: str
    expression: MathExpression | None
    typst_output: str | None
    validation_issues: tuple[str, ...]
    decisions: tuple[ExtractionDecision, ...]
    uncertainty_reason: str | None = None
    is_inline: bool = False


@dataclass(frozen=True)
class PageExtractionResult:
    """All extracted mathematical regions and audit decisions for one PDF page."""

    page_number: int
    metadata: PageGeometryMetadata
    regions: tuple[RegionExtractionResult, ...]
    all_decisions: tuple[ExtractionDecision, ...]

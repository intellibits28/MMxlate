"""Separate Hybrid Document Layout IR v1.0 (completely independent of MathIR v1.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


HYBRID_LAYOUT_IR_SCHEMA_VERSION = "hybrid_layout_ir_v1.0"


class ElementKind(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    DISPLAY_FORMULA = "display_formula"
    INLINE_MATH = "inline_math"
    TABLE = "table"
    TABLE_CELL = "table_cell"
    STRUCTURAL_NOTE = "structural_note"


class LayoutPolicy(str, Enum):
    REFLOW_BURMESE = "reflow_burmese"
    NATIVE_TYPST_VERIFIED = "native_typst_verified"
    IMAGE_FALLBACK_300DPI = "image_fallback_300dpi"
    PRESERVE_TABLE_STRUCTURE = "preserve_table_structure"


class VerificationStatus(str, Enum):
    REFLOW_VALIDATED = "reflow_validated"
    VERIFIED_OVERRIDE = "verified_override"
    VERIFIED_TYPST_PROBE = "verified_typst_probe"
    UNVERIFIED_FALLBACK = "unverified_fallback"


@dataclass(frozen=True)
class SourceProvenance:
    """Immutable provenance linking a hybrid block/element back to source PDF geometry."""

    source_sha256: str
    source_page: int
    block_id: str
    element_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    token: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_sha256": self.source_sha256,
            "source_page": self.source_page,
            "block_id": self.block_id,
            "element_id": self.element_id,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "token": self.token,
        }


@dataclass(frozen=True)
class LayoutDecision:
    """Policy resolution record with explicit innermost-wins override trace."""

    policy: LayoutPolicy
    verification_status: VerificationStatus
    granularity: str  # "block" | "element"
    rule_source: str  # e.g., "default_paragraph", "innermost_inline_math", "override_registry", "typst_probe", "fail_closed_fallback"
    overridden_parent_policy: LayoutPolicy | None = None
    override_id: str | None = None
    reason_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.value,
            "verification_status": self.verification_status.value,
            "granularity": self.granularity,
            "rule_source": self.rule_source,
            "overridden_parent_policy": (
                self.overridden_parent_policy.value if self.overridden_parent_policy is not None else None
            ),
            "override_id": self.override_id,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class UncertaintyEntry:
    """Explicit uncertainty record emitted whenever native Typst cannot be verified."""

    entry_id: str
    block_id: str
    element_id: str | None
    element_kind: str
    source_page: int
    policy_taken: str
    reason_code: str
    detail: str
    crop_path: str | None = None
    crop_dpi: int | None = None
    fallback_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "block_id": self.block_id,
            "element_id": self.element_id,
            "element_kind": self.element_kind,
            "source_page": self.source_page,
            "policy_taken": self.policy_taken,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "crop_path": self.crop_path,
            "crop_dpi": self.crop_dpi,
            "fallback_text": self.fallback_text,
        }


@dataclass
class LayoutElement:
    """Fine-grained child element inside a block (inline math token or table cell)."""

    element_id: str
    kind: ElementKind
    provenance: SourceProvenance
    decision: LayoutDecision
    source_text: str = ""
    translated_text: str = ""
    typst_expr: str = ""
    fallback_text: str = ""
    crop_path: str | None = None
    crop_dpi: int | None = None
    crop_width_px: int | None = None
    crop_height_px: int | None = None
    baseline_ratio: float | None = None
    row_idx: int | None = None
    col_idx: int | None = None
    is_header: bool = False
    children: list[LayoutElement] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "kind": self.kind.value,
            "provenance": self.provenance.to_dict(),
            "decision": self.decision.to_dict(),
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "typst_expr": self.typst_expr,
            "fallback_text": self.fallback_text,
            "crop_path": self.crop_path,
            "crop_dpi": self.crop_dpi,
            "crop_width_px": self.crop_width_px,
            "crop_height_px": self.crop_height_px,
            "baseline_ratio": self.baseline_ratio,
            "row_idx": self.row_idx,
            "col_idx": self.col_idx,
            "is_header": self.is_header,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class LayoutBlock:
    """Top-level document unit carrying outer block policy plus innermost child elements."""

    block_id: str
    order_index: int
    kind: ElementKind
    provenance: SourceProvenance
    decision: LayoutDecision
    source_text: str = ""
    translated_text: str = ""
    typst_expr: str = ""
    fallback_text: str = ""
    crop_path: str | None = None
    crop_dpi: int | None = None
    crop_width_px: int | None = None
    crop_height_px: int | None = None
    table_num_cols: int = 0
    elements: list[LayoutElement] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "order_index": self.order_index,
            "kind": self.kind.value,
            "provenance": self.provenance.to_dict(),
            "decision": self.decision.to_dict(),
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "typst_expr": self.typst_expr,
            "fallback_text": self.fallback_text,
            "crop_path": self.crop_path,
            "crop_dpi": self.crop_dpi,
            "crop_width_px": self.crop_width_px,
            "crop_height_px": self.crop_height_px,
            "table_num_cols": self.table_num_cols,
            "elements": [e.to_dict() for e in self.elements],
        }


@dataclass
class HybridLayoutDocument:
    """Root container for the Hybrid Layout IR v1.0 layer."""

    doc_id: str
    title: str
    source_path: str
    source_sha256: str
    pages: tuple[int, ...]
    schema_version: str = HYBRID_LAYOUT_IR_SCHEMA_VERSION
    blocks: list[LayoutBlock] = field(default_factory=list)
    uncertainty_entries: list[UncertaintyEntry] = field(default_factory=list)
    override_decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "doc_id": self.doc_id,
            "title": self.title,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "pages": list(self.pages),
            "blocks": [b.to_dict() for b in self.blocks],
            "uncertainty_entries": [u.to_dict() for u in self.uncertainty_entries],
            "override_decisions": list(self.override_decisions),
        }

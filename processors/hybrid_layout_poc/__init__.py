"""Isolated Hybrid Layout Preservation + Reflow Proof of Concept.

Keeps Document Layout IR completely separate from MathIR v1.0 and production
exporters/parsers. Designed for block + element granularity with innermost-wins
policy resolution, fail-closed 300 DPI image fallback, and uncertainty reporting.
"""

from processors.hybrid_layout_poc.ir import (
    HYBRID_LAYOUT_IR_SCHEMA_VERSION,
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
from processors.hybrid_layout_poc.metrics import (
    compute_hybrid_metrics,
    detect_zawgyi_or_orphan_marks,
)
from processors.hybrid_layout_poc.override_registry import (
    HYBRID_OVERRIDE_SCHEMA_VERSION,
    HybridOverrideDecision,
    HybridOverrideEntry,
    HybridOverrideRegistry,
    build_matrix_calculus_hybrid_registry,
    compute_hybrid_content_hash,
)
from processors.hybrid_layout_poc.renderer import (
    compile_hybrid_pdf,
    rasterize_pdf_pages_300dpi,
    render_hybrid_document_typst,
)
from processors.hybrid_layout_poc.router import (
    build_hybrid_document,
    probe_typst_math,
    render_crop_300dpi,
    resolve_innermost_policy,
)

__all__ = [
    "ElementKind",
    "HYBRID_LAYOUT_IR_SCHEMA_VERSION",
    "HYBRID_OVERRIDE_SCHEMA_VERSION",
    "HybridLayoutDocument",
    "HybridOverrideDecision",
    "HybridOverrideEntry",
    "HybridOverrideRegistry",
    "LayoutBlock",
    "LayoutDecision",
    "LayoutElement",
    "LayoutPolicy",
    "SourceProvenance",
    "UncertaintyEntry",
    "VerificationStatus",
    "build_hybrid_document",
    "build_matrix_calculus_hybrid_registry",
    "compile_hybrid_pdf",
    "compute_hybrid_content_hash",
    "compute_hybrid_metrics",
    "detect_zawgyi_or_orphan_marks",
    "probe_typst_math",
    "rasterize_pdf_pages_300dpi",
    "render_crop_300dpi",
    "render_hybrid_document_typst",
    "resolve_innermost_policy",
]

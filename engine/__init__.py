"""Core engine package for Agy Document Translator."""

from .ir import (
    BLOCK_TYPES,
    CHAPTER_STATUSES,
    PDF_CLASSIFICATIONS,
    TRANSLATION_STATUSES,
    VALIDATION_STATUSES,
    BlockType,
    ChapterInfo,
    ContentBlock,
    DocumentIR,
    StateStore,
    TranslationStatus,
    ValidationStatus,
    compute_sha256,
)

__all__ = [
    "BLOCK_TYPES",
    "CHAPTER_STATUSES",
    "PDF_CLASSIFICATIONS",
    "TRANSLATION_STATUSES",
    "VALIDATION_STATUSES",
    "BlockType",
    "ChapterInfo",
    "ContentBlock",
    "DocumentIR",
    "StateStore",
    "TranslationStatus",
    "ValidationStatus",
    "compute_sha256",
]

"""Canonical Intermediate Representation (IR) and SQLite WAL state store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence


SCHEMA_VERSION = 3


def compute_source_text_sha256(source_text: str) -> str:
    """Compute canonical SHA-256 digest of normalized-trimmed block source_text."""
    return hashlib.sha256((source_text or "").strip().encode("utf-8")).hexdigest()


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    FIGURE = "figure"
    IMAGE = "image"
    CAPTION = "caption"
    EQUATION = "equation"
    CODE = "code"
    FOOTNOTE = "footnote"
    CITATION = "citation"
    HEADER = "header"
    FOOTER = "footer"


class TranslationStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    TRANSLATED = "translated"
    SKIPPED = "skipped"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"


class ValidationStatus(str, Enum):
    UNCHECKED = "unchecked"
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class MathStatus(str, Enum):
    NATIVE_VERIFIED = "native_verified"
    NATIVE_UNVERIFIED = "native_unverified"
    SOURCE_PRESERVED = "source_preserved"
    RASTER_FALLBACK = "raster_fallback"
    RECONSTRUCTION_FAILED = "reconstruction_failed"


BLOCK_TYPES: tuple[str, ...] = tuple(member.value for member in BlockType)
TRANSLATION_STATUSES: tuple[str, ...] = tuple(member.value for member in TranslationStatus)
VALIDATION_STATUSES: tuple[str, ...] = tuple(member.value for member in ValidationStatus)
MATH_STATUSES: frozenset[str] = frozenset(member.value for member in MathStatus)
CHAPTER_STATUSES: tuple[str, ...] = TRANSLATION_STATUSES


def set_math_status(
    formatting: dict[str, Any],
    status: MathStatus | str,
    *,
    reason: str | None = None,
    requires_verification: bool | None = None,
) -> dict[str, Any]:
    """Attach explicit math processing status metadata inside a formatting dict."""
    status_val = status.value if isinstance(status, MathStatus) else str(status or "").strip()
    if status_val not in MATH_STATUSES:
        raise ValueError(f"Unsupported math_status: {status!r}")
    formatting["math_status"] = status_val
    clean_reason = str(reason).strip() if reason is not None else ""
    if clean_reason:
        formatting["math_fallback_reason"] = clean_reason
    elif status_val == MathStatus.NATIVE_VERIFIED.value:
        formatting.pop("math_fallback_reason", None)
    if requires_verification is None:
        formatting["math_requires_verification"] = status_val != MathStatus.NATIVE_VERIFIED.value
    else:
        formatting["math_requires_verification"] = bool(requires_verification)
    return formatting


def get_math_status(formatting: dict[str, Any] | None) -> str | None:
    """Return a validated math_status value from formatting metadata, or None if absent/invalid."""
    if not isinstance(formatting, dict):
        return None
    raw = formatting.get("math_status")
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    return val if val in MATH_STATUSES else None


def has_explicit_raster_fallback(
    formatting: dict[str, Any] | None,
    *,
    source_page: int | None = None,
) -> bool:
    """Return True iff formatting explicitly documents a source-preserving raster fallback with provenance."""
    if not isinstance(formatting, dict):
        return False
    if get_math_status(formatting) != MathStatus.RASTER_FALLBACK.value:
        return False
    if not str(formatting.get("math_fallback_reason") or "").strip():
        return False
    if formatting.get("math_requires_verification") is not True:
        return False
    has_provenance = (
        source_page is not None
        or formatting.get("source_page") is not None
        or bool(formatting.get("bbox"))
        or bool(formatting.get("source_bbox"))
    )
    return has_provenance
PDF_CLASSIFICATIONS: tuple[str, ...] = ("digital", "scanned", "mixed", "unknown")
DETECTION_SOURCES: tuple[str, ...] = (
    "toc",
    "epub_nav",
    "epub_spine",
    "docx_heading",
    "heading_pattern",
    "font_hierarchy",
    "fallback_single",
    "unknown",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ContentBlock:
    """Single structural block extracted from a source document."""

    block_id: str
    order_index: int
    block_type: str
    chapter_id: str = "ch_001"
    section_id: Optional[str] = None
    source_page: Optional[int] = None
    source_text: str = ""
    asset_path: Optional[str] = None
    translated_text: Optional[str] = None
    formatting: dict[str, Any] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)
    translation_status: str = TranslationStatus.PENDING.value
    validation_status: str = ValidationStatus.UNCHECKED.value
    notes: Optional[str] = None
    style_sha256: str = ""
    glossary_sha256: str = ""
    config_hash: str = ""
    retry_count: int = 0
    last_error: Optional[str] = None
    invalidated_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.block_type, BlockType):
            self.block_type = self.block_type.value
        if isinstance(self.translation_status, TranslationStatus):
            self.translation_status = self.translation_status.value
        if isinstance(self.validation_status, ValidationStatus):
            self.validation_status = self.validation_status.value

        if self.block_type not in BLOCK_TYPES:
            raise ValueError(f"Invalid block_type: {self.block_type!r}. Must be one of {BLOCK_TYPES}")
        if self.translation_status not in TRANSLATION_STATUSES:
            raise ValueError(
                f"Invalid translation_status: {self.translation_status!r}. Must be one of {TRANSLATION_STATUSES}"
            )
        if self.validation_status not in VALIDATION_STATUSES:
            raise ValueError(
                f"Invalid validation_status: {self.validation_status!r}. Must be one of {VALIDATION_STATUSES}"
            )
        if self.formatting is None:
            self.formatting = {}
        if self.references is None:
            self.references = []
        if self.style_sha256 is None:
            self.style_sha256 = ""
        if self.glossary_sha256 is None:
            self.glossary_sha256 = ""
        if self.config_hash is None:
            self.config_hash = ""
        self.retry_count = int(self.retry_count or 0)
        if self.retry_count < 0:
            raise ValueError(f"retry_count must be >= 0, got {self.retry_count}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "order_index": self.order_index,
            "block_type": self.block_type,
            "chapter_id": self.chapter_id,
            "section_id": self.section_id,
            "source_page": self.source_page,
            "source_text": self.source_text,
            "asset_path": self.asset_path,
            "translated_text": self.translated_text,
            "formatting": dict(self.formatting),
            "references": list(self.references),
            "translation_status": self.translation_status,
            "validation_status": self.validation_status,
            "notes": self.notes,
            "style_sha256": self.style_sha256,
            "glossary_sha256": self.glossary_sha256,
            "config_hash": self.config_hash,
            "retry_count": self.retry_count,
            "last_error": self.last_error,
            "invalidated_reason": self.invalidated_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContentBlock:
        return cls(
            block_id=str(data["block_id"]),
            order_index=int(data["order_index"]),
            block_type=str(data["block_type"]),
            chapter_id=str(data.get("chapter_id", "ch_001")),
            section_id=data.get("section_id"),
            source_page=data.get("source_page"),
            source_text=str(data.get("source_text", "")),
            asset_path=data.get("asset_path"),
            translated_text=data.get("translated_text"),
            formatting=dict(data.get("formatting") or {}),
            references=list(data.get("references") or []),
            translation_status=str(data.get("translation_status", TranslationStatus.PENDING.value)),
            validation_status=str(data.get("validation_status", ValidationStatus.UNCHECKED.value)),
            notes=data.get("notes"),
            style_sha256=str(data.get("style_sha256") or ""),
            glossary_sha256=str(data.get("glossary_sha256") or ""),
            config_hash=str(data.get("config_hash") or ""),
            retry_count=int(data.get("retry_count") or 0),
            last_error=data.get("last_error"),
            invalidated_reason=data.get("invalidated_reason"),
        )


@dataclass
class ChapterInfo:
    """Chapter-level metadata, detection provenance, and progress state."""

    chapter_id: str
    title: str
    translated_title: Optional[str] = None
    order_index: int = 0
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    status: str = TranslationStatus.PENDING.value
    detection_source: str = "unknown"
    confidence: float = 1.0
    heading_level: int = 1
    start_block_id: Optional[str] = None
    end_block_id: Optional[str] = None
    validation_status: str = ValidationStatus.UNCHECKED.value
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.status, TranslationStatus):
            self.status = self.status.value
        if isinstance(self.validation_status, ValidationStatus):
            self.validation_status = self.validation_status.value
        if self.status not in CHAPTER_STATUSES:
            raise ValueError(f"Invalid chapter status: {self.status!r}. Must be one of {CHAPTER_STATUSES}")
        if self.validation_status not in VALIDATION_STATUSES:
            raise ValueError(
                f"Invalid chapter validation_status: {self.validation_status!r}. Must be one of {VALIDATION_STATUSES}"
            )
        if self.detection_source not in DETECTION_SOURCES:
            raise ValueError(
                f"Invalid detection_source: {self.detection_source!r}. Must be one of {DETECTION_SOURCES}"
            )
        self.confidence = float(self.confidence)
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {self.confidence}")
        self.heading_level = int(self.heading_level)
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapter_id": self.chapter_id,
            "title": self.title,
            "translated_title": self.translated_title,
            "order_index": self.order_index,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "status": self.status,
            "detection_source": self.detection_source,
            "confidence": self.confidence,
            "heading_level": self.heading_level,
            "start_block_id": self.start_block_id,
            "end_block_id": self.end_block_id,
            "validation_status": self.validation_status,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChapterInfo:
        return cls(
            chapter_id=str(data["chapter_id"]),
            title=str(data.get("title", "")),
            translated_title=data.get("translated_title"),
            order_index=int(data.get("order_index", 0)),
            start_page=data.get("start_page"),
            end_page=data.get("end_page"),
            status=str(data.get("status", TranslationStatus.PENDING.value)),
            detection_source=str(data.get("detection_source", "unknown")),
            confidence=float(data.get("confidence", 1.0)),
            heading_level=int(data.get("heading_level", 1)),
            start_block_id=data.get("start_block_id"),
            end_block_id=data.get("end_block_id"),
            validation_status=str(data.get("validation_status", ValidationStatus.UNCHECKED.value)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class DocumentIR:
    """Canonical Intermediate Representation of an extracted document."""

    doc_id: str
    source_path: str
    source_sha256: str
    source_format: str = "pdf"
    pdf_classification: Optional[str] = "digital"
    title: str = ""
    translated_title: Optional[str] = None
    page_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    chapters: list[ChapterInfo] = field(default_factory=list)
    blocks: list[ContentBlock] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pdf_classification == "":
            self.pdf_classification = None
        if self.pdf_classification is not None and self.pdf_classification not in PDF_CLASSIFICATIONS:
            raise ValueError(
                f"Invalid pdf_classification: {self.pdf_classification!r}. Must be one of {PDF_CLASSIFICATIONS} or None"
            )
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_format": self.source_format,
            "pdf_classification": self.pdf_classification,
            "title": self.title,
            "translated_title": self.translated_title,
            "page_count": self.page_count,
            "metadata": dict(self.metadata),
            "chapters": [ch.to_dict() for ch in self.chapters],
            "blocks": [blk.to_dict() for blk in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentIR:
        source_format = str(data.get("source_format", "pdf"))
        default_cls = "digital" if source_format == "pdf" else None
        raw_cls = data.get("pdf_classification", default_cls)
        if raw_cls == "":
            raw_cls = None
        return cls(
            doc_id=str(data["doc_id"]),
            source_path=str(data["source_path"]),
            source_sha256=str(data["source_sha256"]),
            source_format=source_format,
            pdf_classification=raw_cls,
            title=str(data.get("title", "")),
            translated_title=data.get("translated_title"),
            page_count=int(data.get("page_count", 0)),
            metadata=dict(data.get("metadata") or {}),
            chapters=[ChapterInfo.from_dict(ch) for ch in (data.get("chapters") or [])],
            blocks=[ContentBlock.from_dict(blk) for blk in (data.get("blocks") or [])],
        )

    def save_json(self, path: str | Path) -> Path:
        """Atomically serialize this DocumentIR to UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> DocumentIR:
        """Load a DocumentIR from a UTF-8 JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS project_meta (
        doc_id TEXT PRIMARY KEY,
        source_path TEXT NOT NULL,
        source_sha256 TEXT NOT NULL,
        source_format TEXT NOT NULL,
        pdf_classification TEXT NOT NULL,
        title TEXT NOT NULL,
        translated_title TEXT,
        page_count INTEGER NOT NULL DEFAULT 0,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        style_sha256 TEXT NOT NULL DEFAULT '',
        config_hash TEXT NOT NULL DEFAULT '',
        glossary_version TEXT NOT NULL DEFAULT '1.0',
        glossary_sha256 TEXT NOT NULL DEFAULT '',
        chapter_detection_json TEXT NOT NULL DEFAULT '{}',
        tone_profile_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chapters (
        chapter_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        translated_title TEXT,
        order_index INTEGER NOT NULL,
        start_page INTEGER,
        end_page INTEGER,
        status TEXT NOT NULL DEFAULT 'pending',
        detection_source TEXT NOT NULL DEFAULT 'unknown',
        confidence REAL NOT NULL DEFAULT 1.0,
        heading_level INTEGER NOT NULL DEFAULT 1,
        start_block_id TEXT,
        end_block_id TEXT,
        validation_status TEXT NOT NULL DEFAULT 'unchecked',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS blocks (
        block_id TEXT PRIMARY KEY,
        order_index INTEGER NOT NULL,
        block_type TEXT NOT NULL,
        chapter_id TEXT NOT NULL,
        section_id TEXT,
        source_page INTEGER,
        source_text TEXT NOT NULL,
        source_text_sha256 TEXT NOT NULL DEFAULT '',
        asset_path TEXT,
        translated_text TEXT,
        formatting_json TEXT NOT NULL DEFAULT '{}',
        references_json TEXT NOT NULL DEFAULT '[]',
        translation_status TEXT NOT NULL DEFAULT 'pending',
        validation_status TEXT NOT NULL DEFAULT 'unchecked',
        notes TEXT,
        style_sha256 TEXT NOT NULL DEFAULT '',
        glossary_sha256 TEXT NOT NULL DEFAULT '',
        config_hash TEXT NOT NULL DEFAULT '',
        retry_count INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        invalidated_reason TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_blocks_order ON blocks(order_index)",
    "CREATE INDEX IF NOT EXISTS idx_blocks_chapter_status ON blocks(chapter_id, translation_status)",
    """
    CREATE TRIGGER IF NOT EXISTS trg_blocks_immutable_source_text
    BEFORE UPDATE OF source_text ON blocks
    FOR EACH ROW
    WHEN NEW.source_text IS NOT OLD.source_text
    BEGIN
        SELECT RAISE(ABORT, 'source_text is immutable and cannot be modified');
    END
    """,
    """
    CREATE TABLE IF NOT EXISTS qa_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope TEXT NOT NULL,
        status TEXT NOT NULL,
        report_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS outputs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope TEXT NOT NULL,
        output_path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS glossary_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        glossary_sha256 TEXT NOT NULL,
        glossary_version TEXT NOT NULL,
        entries_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS translation_notes (
        note_id TEXT PRIMARY KEY,
        category TEXT NOT NULL,
        severity TEXT NOT NULL DEFAULT 'warning',
        needs_review INTEGER NOT NULL DEFAULT 1,
        origin TEXT NOT NULL,
        confirmed INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'open',
        chapter_id TEXT NOT NULL,
        block_id TEXT NOT NULL,
        source_page INTEGER,
        source_excerpt TEXT NOT NULL,
        asset_ref TEXT,
        literal_rendering TEXT NOT NULL DEFAULT '',
        note_burmese TEXT NOT NULL,
        suggested_term TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_translation_notes_scope ON translation_notes(chapter_id, block_id, status)",
)

_MIGRATION_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "project_meta": (
        ("glossary_sha256", "TEXT NOT NULL DEFAULT ''"),
        ("chapter_detection_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("tone_profile_json", "TEXT NOT NULL DEFAULT '{}'"),
    ),
    "chapters": (
        ("detection_source", "TEXT NOT NULL DEFAULT 'unknown'"),
        ("confidence", "REAL NOT NULL DEFAULT 1.0"),
        ("heading_level", "INTEGER NOT NULL DEFAULT 1"),
        ("start_block_id", "TEXT"),
        ("end_block_id", "TEXT"),
        ("validation_status", "TEXT NOT NULL DEFAULT 'unchecked'"),
        ("metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
    ),
    "blocks": (
        ("source_text_sha256", "TEXT NOT NULL DEFAULT ''"),
        ("style_sha256", "TEXT NOT NULL DEFAULT ''"),
        ("glossary_sha256", "TEXT NOT NULL DEFAULT ''"),
        ("config_hash", "TEXT NOT NULL DEFAULT ''"),
        ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
        ("last_error", "TEXT"),
        ("invalidated_reason", "TEXT"),
    ),
}

_NUMERIC_SELECTOR_RE = re.compile(
    r"^\s*(?:chapter|ch\.?|part|section|sec\.?|အခန်း)?\s*#?\s*(\d+)\s*$",
    re.IGNORECASE,
)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _normalize_glossary_map(
    entries: list[dict[str, Any]],
) -> dict[str, tuple[str, str, bool, str, tuple[str, ...], tuple[str, ...]]]:
    """Map canonical key -> (source_term, target_term, case_sensitive, context_scope, exclude_patterns, aliases)."""
    result: dict[str, tuple[str, str, bool, str, tuple[str, ...], tuple[str, ...]]] = {}
    for entry in entries or []:
        source_term = str(entry.get("source_term", "")).strip()
        if not source_term:
            continue
        target_term = str(entry.get("target_term", "")).strip()
        case_sensitive = bool(entry.get("case_sensitive", False))
        context_scope = str(entry.get("context_scope") or "any").strip().lower()
        if context_scope not in {"any", "heading_only"}:
            context_scope = "any"
        raw_ex = entry.get("exclude_patterns") or []
        if isinstance(raw_ex, str):
            raw_ex = [raw_ex]
        exclude_patterns = tuple(str(p).strip() for p in raw_ex if str(p).strip())
        raw_al = entry.get("aliases") or []
        if isinstance(raw_al, str):
            raw_al = [raw_al]
        aliases = tuple(str(a).strip() for a in raw_al if str(a).strip())
        key = source_term if case_sensitive else source_term.casefold()
        result[key] = (
            source_term,
            target_term,
            case_sensitive,
            context_scope,
            exclude_patterns,
            aliases,
        )
    return result


class StateStore:
    """SQLite WAL-backed resumable state store for DocumentIR and translation runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._tx_depth = 0
        self._configure_connection()
        self._migrate_schema()

    def _configure_connection(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Re-entrant atomic transaction manager using BEGIN IMMEDIATE / SAVEPOINT."""
        if self._tx_depth == 0:
            self._conn.execute("BEGIN IMMEDIATE")
            self._tx_depth = 1
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                self._tx_depth = 0
                raise
            else:
                self._conn.execute("COMMIT")
                self._tx_depth = 0
        else:
            sp_name = f"sp_{self._tx_depth}"
            self._conn.execute(f"SAVEPOINT {sp_name}")
            self._tx_depth += 1
            try:
                yield self._conn
            except Exception:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                self._tx_depth -= 1
                raise
            else:
                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                self._tx_depth -= 1

    def get_schema_version(self) -> int:
        row = self._conn.execute("PRAGMA user_version;").fetchone()
        return int(row[0]) if row is not None else 0

    def _migrate_schema(self) -> None:
        """Create tables and idempotently migrate Phase 1 (v0) DBs to Phase 2 (v2)."""
        with self.transaction():
            for stmt in _DDL_STATEMENTS:
                self._conn.execute(stmt)

            for table_name, columns in _MIGRATION_COLUMNS.items():
                existing_cols = {
                    row["name"]
                    for row in self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                }
                for col_name, col_def in columns:
                    if col_name not in existing_cols:
                        self._conn.execute(
                            f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"
                        )

            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_blocks_source_hash ON blocks(source_text_sha256)"
            )

            current_version = self.get_schema_version()
            if current_version < SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _row_to_chapter(row: sqlite3.Row) -> ChapterInfo:
        return ChapterInfo(
            chapter_id=row["chapter_id"],
            title=row["title"],
            translated_title=row["translated_title"],
            order_index=row["order_index"],
            start_page=row["start_page"],
            end_page=row["end_page"],
            status=row["status"],
            detection_source=row["detection_source"] or "unknown",
            confidence=float(row["confidence"] if row["confidence"] is not None else 1.0),
            heading_level=int(row["heading_level"] if row["heading_level"] is not None else 1),
            start_block_id=row["start_block_id"],
            end_block_id=row["end_block_id"],
            validation_status=row["validation_status"] or ValidationStatus.UNCHECKED.value,
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_block(row: sqlite3.Row) -> ContentBlock:
        return ContentBlock(
            block_id=row["block_id"],
            order_index=row["order_index"],
            block_type=row["block_type"],
            chapter_id=row["chapter_id"],
            section_id=row["section_id"],
            source_page=row["source_page"],
            source_text=row["source_text"],
            asset_path=row["asset_path"],
            translated_text=row["translated_text"],
            formatting=json.loads(row["formatting_json"] or "{}"),
            references=json.loads(row["references_json"] or "[]"),
            translation_status=row["translation_status"],
            validation_status=row["validation_status"],
            notes=row["notes"],
            style_sha256=row["style_sha256"] or "",
            glossary_sha256=row["glossary_sha256"] or "",
            config_hash=row["config_hash"] or "",
            retry_count=int(row["retry_count"] or 0),
            last_error=row["last_error"],
            invalidated_reason=row["invalidated_reason"],
        )

    @staticmethod
    def _chapter_summary(ch: ChapterInfo) -> dict[str, Any]:
        return {
            "chapter_id": ch.chapter_id,
            "order_index": ch.order_index,
            "title": ch.title,
            "translated_title": ch.translated_title,
            "start_page": ch.start_page,
            "end_page": ch.end_page,
            "status": ch.status,
            "validation_status": ch.validation_status,
            "detection_source": ch.detection_source,
            "confidence": ch.confidence,
        }

    def upsert_document(
        self,
        ir: DocumentIR,
        style_sha256: str = "",
        config_hash: str = "",
        glossary_version: str = "1.0",
        glossary_sha256: str = "",
        preserve_translations: bool = True,
    ) -> dict[str, Any]:
        """Persist DocumentIR metadata, chapters, and blocks with source-change invalidation.

        When source_sha256 is unchanged, source_text immutability is strictly enforced and
        existing translations are preserved when preserve_translations=True.
        When source_sha256 changes, verified translations are preserved only for blocks
        whose (chapter_id, source_text) or exact source_text match cleanly; changed/new
        blocks are marked with invalidated_reason='source_changed' and affected chapters
        have validation_status reset to 'unchecked'.
        """
        now = _utc_now_iso()
        chapter_detection_json = json.dumps(
            ir.metadata.get("chapter_detection") or {}, ensure_ascii=False
        )

        with self.transaction():
            existing_meta = self._conn.execute("SELECT * FROM project_meta LIMIT 1").fetchone()
            source_changed = False

            if existing_meta is not None:
                source_changed = existing_meta["source_sha256"] != ir.source_sha256
                if not source_changed and existing_meta["doc_id"] != ir.doc_id:
                    raise ValueError(
                        f"StateStore already tracks doc_id={existing_meta['doc_id']!r}; cannot upsert {ir.doc_id!r}"
                    )
                old_meta = json.loads(existing_meta["metadata_json"] or "{}")
                old_parser_ver = str(old_meta.get("parser_version") or "1.0.0")
                new_parser_ver = str((ir.metadata or {}).get("parser_version") or "1.0.0")
                parser_upgraded = (not source_changed) and (old_parser_ver != new_parser_ver)
            else:
                parser_upgraded = False

            if existing_meta is None:
                self._conn.execute(
                    """
                    INSERT INTO project_meta (
                        doc_id, source_path, source_sha256, source_format, pdf_classification,
                        title, translated_title, page_count, metadata_json,
                        style_sha256, config_hash, glossary_version, glossary_sha256,
                        chapter_detection_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ir.doc_id,
                        ir.source_path,
                        ir.source_sha256,
                        ir.source_format,
                        ir.pdf_classification or "",
                        ir.title,
                        ir.translated_title,
                        ir.page_count,
                        json.dumps(ir.metadata, ensure_ascii=False),
                        style_sha256,
                        config_hash,
                        glossary_version,
                        glossary_sha256,
                        chapter_detection_json,
                        now,
                        now,
                    ),
                )
                for ch in ir.chapters:
                    self._insert_chapter_row(ch, now)
                for blk in ir.blocks:
                    self._insert_block_row(blk, now)
                return {
                    "source_changed": False,
                    "preserved_blocks": 0,
                    "invalidated_blocks": 0,
                    "new_blocks": len(ir.blocks),
                    "removed_blocks": 0,
                }

            # Existing DB: update project_meta (preserving existing doc_id PK if source changed in place)
            target_doc_id = existing_meta["doc_id"]
            self._conn.execute(
                """
                UPDATE project_meta SET
                    source_path = ?,
                    source_sha256 = ?,
                    source_format = ?,
                    pdf_classification = ?,
                    title = ?,
                    translated_title = COALESCE(?, translated_title),
                    page_count = ?,
                    metadata_json = ?,
                    style_sha256 = CASE WHEN ? != '' THEN ? ELSE style_sha256 END,
                    config_hash = CASE WHEN ? != '' THEN ? ELSE config_hash END,
                    glossary_version = CASE WHEN ? != '' THEN ? ELSE glossary_version END,
                    glossary_sha256 = CASE WHEN ? != '' THEN ? ELSE glossary_sha256 END,
                    chapter_detection_json = CASE WHEN ? != '{}' THEN ? ELSE chapter_detection_json END,
                    updated_at = ?
                WHERE doc_id = ?
                """,
                (
                    ir.source_path,
                    ir.source_sha256,
                    ir.source_format,
                    ir.pdf_classification or "",
                    ir.title,
                    ir.translated_title,
                    ir.page_count,
                    json.dumps(ir.metadata, ensure_ascii=False),
                    style_sha256,
                    style_sha256,
                    config_hash,
                    config_hash,
                    glossary_version,
                    glossary_version,
                    glossary_sha256,
                    glossary_sha256,
                    chapter_detection_json,
                    chapter_detection_json,
                    now,
                    target_doc_id,
                ),
            )

            if not source_changed and not parser_upgraded:
                return self._upsert_same_source(ir, now, preserve_translations)

            inv_reason = "parser_upgraded" if parser_upgraded else "source_changed"
            res = self._upsert_changed_source(
                ir,
                now,
                preserve_translations,
                invalidation_reason=inv_reason,
            )
            res["parser_upgraded"] = parser_upgraded
            return res

    def _insert_chapter_row(self, ch: ChapterInfo, now: str) -> None:
        self._conn.execute(
            """
            INSERT INTO chapters (
                chapter_id, title, translated_title, order_index, start_page, end_page,
                status, detection_source, confidence, heading_level,
                start_block_id, end_block_id, validation_status, metadata_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ch.chapter_id,
                ch.title,
                ch.translated_title,
                ch.order_index,
                ch.start_page,
                ch.end_page,
                ch.status,
                ch.detection_source,
                ch.confidence,
                ch.heading_level,
                ch.start_block_id,
                ch.end_block_id,
                ch.validation_status,
                json.dumps(ch.metadata, ensure_ascii=False),
                now,
            ),
        )

    def _insert_block_row(self, blk: ContentBlock, now: str) -> None:
        self._conn.execute(
            """
            INSERT INTO blocks (
                block_id, order_index, block_type, chapter_id, section_id,
                source_page, source_text, source_text_sha256, asset_path, translated_text,
                formatting_json, references_json, translation_status,
                validation_status, notes, style_sha256, glossary_sha256,
                config_hash, retry_count, last_error, invalidated_reason, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                blk.block_id,
                blk.order_index,
                blk.block_type,
                blk.chapter_id,
                blk.section_id,
                blk.source_page,
                blk.source_text,
                compute_source_text_sha256(blk.source_text),
                blk.asset_path,
                blk.translated_text,
                json.dumps(blk.formatting, ensure_ascii=False),
                json.dumps(blk.references, ensure_ascii=False),
                blk.translation_status,
                blk.validation_status,
                blk.notes,
                blk.style_sha256,
                blk.glossary_sha256,
                blk.config_hash,
                blk.retry_count,
                blk.last_error,
                blk.invalidated_reason,
                now,
            ),
        )

    def _upsert_same_source(
        self,
        ir: DocumentIR,
        now: str,
        preserve_translations: bool,
    ) -> dict[str, Any]:
        for ch in ir.chapters:
            existing_ch = self._conn.execute(
                "SELECT * FROM chapters WHERE chapter_id = ?", (ch.chapter_id,)
            ).fetchone()
            if existing_ch is None:
                self._insert_chapter_row(ch, now)
            else:
                keep_status = (
                    preserve_translations
                    and existing_ch["status"] == TranslationStatus.TRANSLATED.value
                    and ch.status == TranslationStatus.PENDING.value
                )
                keep_val = (
                    preserve_translations
                    and existing_ch["validation_status"] != ValidationStatus.UNCHECKED.value
                    and ch.validation_status == ValidationStatus.UNCHECKED.value
                )
                self._conn.execute(
                    """
                    UPDATE chapters SET
                        title = ?,
                        translated_title = COALESCE(?, translated_title),
                        order_index = ?,
                        start_page = ?,
                        end_page = ?,
                        status = ?,
                        detection_source = CASE WHEN ? != 'unknown' THEN ? ELSE detection_source END,
                        confidence = ?,
                        heading_level = ?,
                        start_block_id = COALESCE(?, start_block_id),
                        end_block_id = COALESCE(?, end_block_id),
                        validation_status = ?,
                        metadata_json = ?,
                        updated_at = ?
                    WHERE chapter_id = ?
                    """,
                    (
                        ch.title,
                        ch.translated_title,
                        ch.order_index,
                        ch.start_page,
                        ch.end_page,
                        existing_ch["status"] if keep_status else ch.status,
                        ch.detection_source,
                        ch.detection_source,
                        ch.confidence,
                        ch.heading_level,
                        ch.start_block_id,
                        ch.end_block_id,
                        existing_ch["validation_status"] if keep_val else ch.validation_status,
                        json.dumps(ch.metadata, ensure_ascii=False),
                        now,
                        ch.chapter_id,
                    ),
                )

        preserved_blocks = 0
        new_blocks = 0
        for blk in ir.blocks:
            existing_row = self._conn.execute(
                "SELECT * FROM blocks WHERE block_id = ?", (blk.block_id,)
            ).fetchone()
            if existing_row is None:
                self._insert_block_row(blk, now)
                new_blocks += 1
                continue

            if existing_row["source_text"] != blk.source_text:
                raise ValueError(
                    f"Immutable source_text mismatch for block_id={blk.block_id!r}"
                )

            preserve_this = (
                preserve_translations
                and existing_row["translation_status"]
                in (TranslationStatus.TRANSLATED.value, TranslationStatus.SKIPPED.value)
                and blk.translation_status == TranslationStatus.PENDING.value
            )
            if preserve_this:
                preserved_blocks += 1

            new_translated_text = (
                existing_row["translated_text"]
                if (preserve_translations and blk.translated_text is None)
                else blk.translated_text
            )
            new_tstatus = existing_row["translation_status"] if preserve_this else blk.translation_status
            new_vstatus = (
                existing_row["validation_status"]
                if (
                    preserve_translations
                    and existing_row["validation_status"] != ValidationStatus.UNCHECKED.value
                    and blk.validation_status == ValidationStatus.UNCHECKED.value
                )
                else blk.validation_status
            )
            self._conn.execute(
                """
                UPDATE blocks SET
                    order_index = ?,
                    block_type = ?,
                    chapter_id = ?,
                    section_id = ?,
                    source_page = ?,
                    asset_path = ?,
                    translated_text = ?,
                    formatting_json = ?,
                    references_json = ?,
                    translation_status = ?,
                    validation_status = ?,
                    notes = COALESCE(?, notes),
                    style_sha256 = CASE WHEN ? != '' THEN ? ELSE style_sha256 END,
                    glossary_sha256 = CASE WHEN ? != '' THEN ? ELSE glossary_sha256 END,
                    config_hash = CASE WHEN ? != '' THEN ? ELSE config_hash END,
                    updated_at = ?
                WHERE block_id = ?
                """,
                (
                    blk.order_index,
                    blk.block_type,
                    blk.chapter_id,
                    blk.section_id,
                    blk.source_page,
                    blk.asset_path,
                    new_translated_text,
                    json.dumps(blk.formatting, ensure_ascii=False),
                    json.dumps(blk.references, ensure_ascii=False),
                    new_tstatus,
                    new_vstatus,
                    blk.notes,
                    blk.style_sha256,
                    blk.style_sha256,
                    blk.glossary_sha256,
                    blk.glossary_sha256,
                    blk.config_hash,
                    blk.config_hash,
                    now,
                    blk.block_id,
                ),
            )

        return {
            "source_changed": False,
            "preserved_blocks": preserved_blocks,
            "invalidated_blocks": 0,
            "new_blocks": new_blocks,
            "removed_blocks": 0,
        }

    def _upsert_changed_source(
        self,
        ir: DocumentIR,
        now: str,
        preserve_translations: bool,
        *,
        invalidation_reason: str = "source_changed",
    ) -> dict[str, Any]:
        old_chapters = {
            row["chapter_id"]: self._row_to_chapter(row)
            for row in self._conn.execute("SELECT * FROM chapters").fetchall()
        }
        old_blocks_list = [
            self._row_to_block(row)
            for row in self._conn.execute(
                "SELECT * FROM blocks ORDER BY order_index ASC, block_id ASC"
            ).fetchall()
        ]
        old_blocks_by_id = {b.block_id: b for b in old_blocks_list}

        def _imath_sig(blk_obj: ContentBlock) -> str:
            fmt = blk_obj.formatting or {}
            return json.dumps(fmt.get("inline_math") or [], sort_keys=True, ensure_ascii=False)

        by_chap_text: dict[tuple[str, str, str], deque[ContentBlock]] = {}
        by_text: dict[tuple[str, str], deque[ContentBlock]] = {}
        reusable_statuses = {TranslationStatus.TRANSLATED.value, TranslationStatus.SKIPPED.value}
        for ob in old_blocks_list:
            if ob.translation_status in reusable_statuses:
                sig = _imath_sig(ob)
                by_chap_text.setdefault((ob.chapter_id, ob.source_text, sig), deque()).append(ob)
                by_text.setdefault((ob.source_text, sig), deque()).append(ob)

        matched_old_ids: set[str] = set()
        resolved_blocks: list[ContentBlock] = []
        affected_chapters: set[str] = set()
        preserved_blocks = 0
        invalidated_blocks = 0
        new_blocks = 0

        def _pop_unused(pool: deque[ContentBlock]) -> Optional[ContentBlock]:
            while pool:
                cand = pool.popleft()
                if cand.block_id not in matched_old_ids:
                    matched_old_ids.add(cand.block_id)
                    return cand
            return None

        # Pass 1: exact (block_id, source_text, inline_math) matches first so identical blocks stay anchored
        exact_matches: dict[str, ContentBlock] = {}
        if preserve_translations:
            for blk in ir.blocks:
                old_same = old_blocks_by_id.get(blk.block_id)
                if (
                    old_same is not None
                    and old_same.source_text == blk.source_text
                    and _imath_sig(old_same) == _imath_sig(blk)
                    and old_same.translation_status in reusable_statuses
                ):
                    matched_old_ids.add(old_same.block_id)
                    exact_matches[blk.block_id] = old_same

        # Pass 2: match remaining blocks by (chapter_id, source_text, sig) then (source_text, sig)
        for blk in ir.blocks:
            matched_old: Optional[ContentBlock] = exact_matches.get(blk.block_id)
            sig = _imath_sig(blk)
            if matched_old is None and preserve_translations:
                pool = by_chap_text.get((blk.chapter_id, blk.source_text, sig))
                if pool:
                    matched_old = _pop_unused(pool)
                if matched_old is None:
                    pool2 = by_text.get((blk.source_text, sig))
                    if pool2:
                        matched_old = _pop_unused(pool2)

            if matched_old is not None:
                preserved_blocks += 1
                carried = ContentBlock(
                    block_id=blk.block_id,
                    order_index=blk.order_index,
                    block_type=blk.block_type,
                    chapter_id=blk.chapter_id,
                    section_id=blk.section_id,
                    source_page=blk.source_page,
                    source_text=blk.source_text,
                    asset_path=blk.asset_path,
                    translated_text=matched_old.translated_text,
                    formatting=blk.formatting,
                    references=blk.references,
                    translation_status=matched_old.translation_status,
                    validation_status=matched_old.validation_status,
                    notes=blk.notes if blk.notes is not None else matched_old.notes,
                    style_sha256=matched_old.style_sha256,
                    glossary_sha256=matched_old.glossary_sha256,
                    config_hash=matched_old.config_hash,
                    retry_count=0,
                    last_error=None,
                    invalidated_reason=None,
                )
                resolved_blocks.append(carried)
            else:
                affected_chapters.add(blk.chapter_id)
                if blk.block_id in old_blocks_by_id:
                    invalidated_blocks += 1
                else:
                    new_blocks += 1
                fresh = ContentBlock(
                    block_id=blk.block_id,
                    order_index=blk.order_index,
                    block_type=blk.block_type,
                    chapter_id=blk.chapter_id,
                    section_id=blk.section_id,
                    source_page=blk.source_page,
                    source_text=blk.source_text,
                    asset_path=blk.asset_path,
                    translated_text=None,
                    formatting=blk.formatting,
                    references=blk.references,
                    translation_status=(
                        blk.translation_status
                        if blk.translation_status == TranslationStatus.SKIPPED.value
                        else TranslationStatus.PENDING.value
                    ),
                    validation_status=ValidationStatus.UNCHECKED.value,
                    notes=blk.notes,
                    style_sha256="",
                    glossary_sha256="",
                    config_hash="",
                    retry_count=0,
                    last_error=None,
                    invalidated_reason=invalidation_reason,
                )
                resolved_blocks.append(fresh)

        incoming_ids = {b.block_id for b in ir.blocks}
        removed_blocks = 0
        for old_id, old_blk in old_blocks_by_id.items():
            if old_id not in matched_old_ids and old_id not in incoming_ids:
                removed_blocks += 1
                affected_chapters.add(old_blk.chapter_id)
                if old_blk.translation_status == TranslationStatus.TRANSLATED.value:
                    invalidated_blocks += 1

        # Replace blocks and chapters cleanly (trigger only blocks UPDATE OF source_text)
        self._conn.execute("DELETE FROM blocks")
        self._conn.execute("DELETE FROM chapters")

        # Prune stale translation notes tied to removed or non-anchored blocks (preserving user overrides on retained IDs)
        note_rows = self._conn.execute(
            "SELECT note_id, block_id, origin FROM translation_notes"
        ).fetchall()
        stale_note_ids = [
            row["note_id"]
            for row in note_rows
            if (row["block_id"] not in incoming_ids)
            or (row["origin"] != "user_override" and row["block_id"] not in exact_matches)
        ]
        for start_idx in range(0, len(stale_note_ids), 400):
            batch = stale_note_ids[start_idx : start_idx + 400]
            placeholders = ",".join("?" for _ in batch)
            self._conn.execute(
                f"DELETE FROM translation_notes WHERE note_id IN ({placeholders})",
                batch,
            )

        chapter_block_statuses: dict[str, list[str]] = {}
        for blk in resolved_blocks:
            chapter_block_statuses.setdefault(blk.chapter_id, []).append(blk.translation_status)

        for ch in ir.chapters:
            old_ch = old_chapters.get(ch.chapter_id)
            statuses = chapter_block_statuses.get(ch.chapter_id, [])
            is_affected = ch.chapter_id in affected_chapters or old_ch is None
            if is_affected:
                has_translated = any(s == TranslationStatus.TRANSLATED.value for s in statuses)
                has_incomplete = any(
                    s in (TranslationStatus.PENDING.value, TranslationStatus.FAILED.value)
                    for s in statuses
                )
                if not has_incomplete and statuses:
                    new_status = TranslationStatus.TRANSLATED.value
                elif has_translated:
                    new_status = TranslationStatus.IN_PROGRESS.value
                else:
                    new_status = TranslationStatus.PENDING.value
                new_val = ValidationStatus.UNCHECKED.value
                trans_title = ch.translated_title or (old_ch.translated_title if old_ch else None)
            else:
                new_status = old_ch.status if preserve_translations else ch.status
                new_val = old_ch.validation_status if preserve_translations else ValidationStatus.UNCHECKED.value
                trans_title = ch.translated_title or old_ch.translated_title

            updated_ch = ChapterInfo(
                chapter_id=ch.chapter_id,
                title=ch.title,
                translated_title=trans_title,
                order_index=ch.order_index,
                start_page=ch.start_page,
                end_page=ch.end_page,
                status=new_status,
                detection_source=ch.detection_source,
                confidence=ch.confidence,
                heading_level=ch.heading_level,
                start_block_id=ch.start_block_id,
                end_block_id=ch.end_block_id,
                validation_status=new_val,
                metadata=ch.metadata,
            )
            self._insert_chapter_row(updated_ch, now)

        for blk in resolved_blocks:
            self._insert_block_row(blk, now)

        return {
            "source_changed": True,
            "preserved_blocks": preserved_blocks,
            "invalidated_blocks": invalidated_blocks,
            "new_blocks": new_blocks,
            "removed_blocks": removed_blocks,
        }

    def get_project_meta(self) -> dict[str, Any]:
        """Return project_meta row as a dict."""
        row = self._conn.execute("SELECT * FROM project_meta LIMIT 1").fetchone()
        if row is None:
            raise LookupError(f"No document found in state store: {self.db_path}")
        result = dict(row)
        result["pdf_classification"] = result["pdf_classification"] or None
        result["metadata"] = json.loads(result.pop("metadata_json") or "{}")
        result["chapter_detection"] = json.loads(result.pop("chapter_detection_json") or "{}")
        result["tone_profile"] = json.loads(result.pop("tone_profile_json", None) or "{}")
        return result

    def update_project_meta(
        self,
        *,
        translated_title: Optional[str] = None,
        style_sha256: Optional[str] = None,
        config_hash: Optional[str] = None,
        glossary_version: Optional[str] = None,
        glossary_sha256: Optional[str] = None,
        chapter_detection: Optional[dict[str, Any]] = None,
        tone_profile: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update mutable project metadata fields."""
        updates: list[str] = []
        params: list[Any] = []
        if translated_title is not None:
            updates.append("translated_title = ?")
            params.append(translated_title)
        if style_sha256 is not None:
            updates.append("style_sha256 = ?")
            params.append(style_sha256)
        if config_hash is not None:
            updates.append("config_hash = ?")
            params.append(config_hash)
        if glossary_version is not None:
            updates.append("glossary_version = ?")
            params.append(glossary_version)
        if glossary_sha256 is not None:
            updates.append("glossary_sha256 = ?")
            params.append(glossary_sha256)
        if chapter_detection is not None:
            updates.append("chapter_detection_json = ?")
            params.append(json.dumps(chapter_detection, ensure_ascii=False))
        if tone_profile is not None:
            updates.append("tone_profile_json = ?")
            params.append(json.dumps(tone_profile, ensure_ascii=False))
        if not updates:
            return
        updates.append("updated_at = ?")
        params.append(_utc_now_iso())
        with self.transaction():
            cur = self._conn.execute(f"UPDATE project_meta SET {', '.join(updates)}", params)
            if cur.rowcount == 0:
                raise LookupError(f"No document found in state store: {self.db_path}")

    def load_document(self) -> DocumentIR:
        """Reconstruct the complete DocumentIR from SQLite."""
        meta_row = self._conn.execute("SELECT * FROM project_meta LIMIT 1").fetchone()
        if meta_row is None:
            raise LookupError(f"No document found in state store: {self.db_path}")

        chapter_rows = self._conn.execute(
            "SELECT * FROM chapters ORDER BY order_index ASC, chapter_id ASC"
        ).fetchall()
        chapters = [self._row_to_chapter(row) for row in chapter_rows]
        blocks = self.get_blocks()

        return DocumentIR(
            doc_id=meta_row["doc_id"],
            source_path=meta_row["source_path"],
            source_sha256=meta_row["source_sha256"],
            source_format=meta_row["source_format"],
            pdf_classification=meta_row["pdf_classification"] or None,
            title=meta_row["title"],
            translated_title=meta_row["translated_title"],
            page_count=meta_row["page_count"],
            metadata=json.loads(meta_row["metadata_json"] or "{}"),
            chapters=chapters,
            blocks=blocks,
        )

    def get_chapter(self, chapter_id: str) -> Optional[ChapterInfo]:
        """Return a single ChapterInfo by chapter_id, or None if not found."""
        row = self._conn.execute(
            "SELECT * FROM chapters WHERE chapter_id = ?", (chapter_id,)
        ).fetchone()
        return self._row_to_chapter(row) if row is not None else None

    def get_chapters(self) -> list[ChapterInfo]:
        """Return all chapters in canonical order."""
        rows = self._conn.execute(
            "SELECT * FROM chapters ORDER BY order_index ASC, chapter_id ASC"
        ).fetchall()
        return [self._row_to_chapter(row) for row in rows]

    def get_blocks(self, chapter_id: Optional[str] = None) -> list[ContentBlock]:
        """Return all blocks (optionally filtered by chapter_id) in canonical reading order."""
        if chapter_id is None:
            rows = self._conn.execute(
                "SELECT * FROM blocks ORDER BY order_index ASC, block_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM blocks WHERE chapter_id = ? ORDER BY order_index ASC, block_id ASC",
                (chapter_id,),
            ).fetchall()
        return [self._row_to_block(row) for row in rows]

    def get_pending_blocks(self, chapter_id: Optional[str] = None) -> list[ContentBlock]:
        """Return blocks whose translation_status is 'pending' (optionally filtered by chapter_id)."""
        if chapter_id is None:
            rows = self._conn.execute(
                "SELECT * FROM blocks WHERE translation_status = 'pending' ORDER BY order_index ASC, block_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM blocks
                WHERE chapter_id = ? AND translation_status = 'pending'
                ORDER BY order_index ASC, block_id ASC
                """,
                (chapter_id,),
            ).fetchall()
        return [self._row_to_block(row) for row in rows]

    def get_failed_blocks(self, chapter_id: Optional[str] = None) -> list[ContentBlock]:
        """Return blocks whose translation_status is 'failed' (optionally filtered by chapter_id)."""
        if chapter_id is None:
            rows = self._conn.execute(
                "SELECT * FROM blocks WHERE translation_status = 'failed' ORDER BY order_index ASC, block_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM blocks
                WHERE chapter_id = ? AND translation_status = 'failed'
                ORDER BY order_index ASC, block_id ASC
                """,
                (chapter_id,),
            ).fetchall()
        return [self._row_to_block(row) for row in rows]

    def update_block_translation(
        self,
        block_id: str,
        translated_text: Optional[str],
        translation_status: str,
        notes: Optional[str] = None,
        *,
        style_sha256: Optional[str] = None,
        glossary_sha256: Optional[str] = None,
        config_hash: Optional[str] = None,
        reset_error: bool = True,
    ) -> None:
        """Update a block's translated_text, translation_status, and provenance hashes."""
        if isinstance(translation_status, TranslationStatus):
            translation_status = translation_status.value
        if translation_status not in TRANSLATION_STATUSES:
            raise ValueError(
                f"Invalid translation_status: {translation_status!r}. Must be one of {TRANSLATION_STATUSES}"
            )
        now = _utc_now_iso()
        set_clauses = [
            "translated_text = ?",
            "translation_status = ?",
            "updated_at = ?",
        ]
        params: list[Any] = [translated_text, translation_status, now]

        if notes is not None:
            set_clauses.append("notes = ?")
            params.append(notes)
        if style_sha256 is not None:
            set_clauses.append("style_sha256 = ?")
            params.append(style_sha256)
        if glossary_sha256 is not None:
            set_clauses.append("glossary_sha256 = ?")
            params.append(glossary_sha256)
        if config_hash is not None:
            set_clauses.append("config_hash = ?")
            params.append(config_hash)
        if reset_error:
            set_clauses.append("last_error = NULL")
        if translation_status in (TranslationStatus.TRANSLATED.value, TranslationStatus.SKIPPED.value):
            set_clauses.append("invalidated_reason = NULL")

        params.append(block_id)
        with self.transaction():
            cur = self._conn.execute(
                f"UPDATE blocks SET {', '.join(set_clauses)} WHERE block_id = ?",
                params,
            )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown block_id: {block_id!r}")

    def record_block_failure(self, block_id: str, error_msg: str) -> int:
        """Atomically increment retry_count, set last_error, and mark block failed."""
        now = _utc_now_iso()
        with self.transaction():
            row = self._conn.execute(
                "SELECT chapter_id, retry_count FROM blocks WHERE block_id = ?",
                (block_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown block_id: {block_id!r}")
            new_retry_count = int(row["retry_count"] or 0) + 1
            self._conn.execute(
                """
                UPDATE blocks
                SET retry_count = ?,
                    last_error = ?,
                    translation_status = 'failed',
                    validation_status = 'unchecked',
                    updated_at = ?
                WHERE block_id = ?
                """,
                (new_retry_count, str(error_msg), now, block_id),
            )
            # Ensure owning chapter is never left marked translated/passed while a block failed
            self._conn.execute(
                """
                UPDATE chapters
                SET status = CASE WHEN status = 'translated' THEN 'failed' ELSE status END,
                    validation_status = 'unchecked',
                    updated_at = ?
                WHERE chapter_id = ?
                """,
                (now, row["chapter_id"]),
            )
            return new_retry_count

    def update_block_validation(
        self,
        block_id: str,
        validation_status: str,
        notes: Optional[str] = None,
    ) -> None:
        """Update a block's validation_status and optional notes."""
        if isinstance(validation_status, ValidationStatus):
            validation_status = validation_status.value
        if validation_status not in VALIDATION_STATUSES:
            raise ValueError(
                f"Invalid validation_status: {validation_status!r}. Must be one of {VALIDATION_STATUSES}"
            )
        now = _utc_now_iso()
        with self.transaction():
            if notes is None:
                cur = self._conn.execute(
                    """
                    UPDATE blocks
                    SET validation_status = ?, updated_at = ?
                    WHERE block_id = ?
                    """,
                    (validation_status, now, block_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE blocks
                    SET validation_status = ?, notes = ?, updated_at = ?
                    WHERE block_id = ?
                    """,
                    (validation_status, notes, now, block_id),
                )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown block_id: {block_id!r}")

    def update_chapter_status(
        self,
        chapter_id: str,
        status: str,
        translated_title: Optional[str] = None,
    ) -> None:
        """Update chapter status and optional translated_title."""
        if isinstance(status, TranslationStatus):
            status = status.value
        if status not in CHAPTER_STATUSES:
            raise ValueError(f"Invalid chapter status: {status!r}. Must be one of {CHAPTER_STATUSES}")
        now = _utc_now_iso()
        with self.transaction():
            if translated_title is None:
                cur = self._conn.execute(
                    "UPDATE chapters SET status = ?, updated_at = ? WHERE chapter_id = ?",
                    (status, now, chapter_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE chapters
                    SET status = ?, translated_title = ?, updated_at = ?
                    WHERE chapter_id = ?
                    """,
                    (status, translated_title, now, chapter_id),
                )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown chapter_id: {chapter_id!r}")

    def mark_chapter_verified(self, chapter_id: str, validation_status: str) -> None:
        """Record QA validation_status for a chapter.

        Refuses to mark a chapter 'passed' if any block in the chapter is still
        pending, in_progress, or failed.
        """
        if isinstance(validation_status, ValidationStatus):
            validation_status = validation_status.value
        if validation_status not in VALIDATION_STATUSES:
            raise ValueError(
                f"Invalid validation_status: {validation_status!r}. Must be one of {VALIDATION_STATUSES}"
            )
        now = _utc_now_iso()
        with self.transaction():
            ch_row = self._conn.execute(
                "SELECT chapter_id FROM chapters WHERE chapter_id = ?",
                (chapter_id,),
            ).fetchone()
            if ch_row is None:
                raise KeyError(f"Unknown chapter_id: {chapter_id!r}")

            if validation_status == ValidationStatus.PASSED.value:
                incomplete_count = int(
                    self._conn.execute(
                        """
                        SELECT COUNT(*) FROM blocks
                        WHERE chapter_id = ?
                          AND translation_status IN ('pending', 'in_progress', 'failed')
                        """,
                        (chapter_id,),
                    ).fetchone()[0]
                )
                if incomplete_count > 0:
                    raise ValueError(
                        f"Cannot mark chapter {chapter_id!r} as 'passed': "
                        f"{incomplete_count} pending/in_progress/failed block(s) remain"
                    )

            self._conn.execute(
                "UPDATE chapters SET validation_status = ?, updated_at = ? WHERE chapter_id = ?",
                (validation_status, now, chapter_id),
            )

    def record_glossary_snapshot(
        self,
        glossary_version: str,
        glossary_sha256: str,
        entries: list[dict[str, Any]],
    ) -> int:
        """Persist a glossary snapshot for future selective diff invalidation."""
        now = _utc_now_iso()
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO glossary_snapshots (glossary_sha256, glossary_version, entries_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    glossary_sha256,
                    glossary_version,
                    json.dumps(entries, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.execute(
                """
                UPDATE project_meta
                SET glossary_version = ?, glossary_sha256 = ?, updated_at = ?
                """,
                (glossary_version, glossary_sha256, now),
            )
            return int(cur.lastrowid)

    def get_latest_glossary_snapshot(self) -> Optional[dict[str, Any]]:
        """Return the most recent glossary snapshot or None if none exists."""
        row = self._conn.execute(
            "SELECT * FROM glossary_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "glossary_sha256": row["glossary_sha256"],
            "glossary_version": row["glossary_version"],
            "entries": json.loads(row["entries_json"] or "[]"),
            "created_at": row["created_at"],
        }

    def _reset_affected_chapters(self, affected_chapters: set[str], now: str) -> None:
        for ch_id in sorted(affected_chapters):
            remaining_translated = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) FROM blocks
                    WHERE chapter_id = ? AND translation_status = 'translated'
                    """,
                    (ch_id,),
                ).fetchone()[0]
            )
            new_status = (
                TranslationStatus.IN_PROGRESS.value
                if remaining_translated > 0
                else TranslationStatus.PENDING.value
            )
            self._conn.execute(
                """
                UPDATE chapters
                SET status = ?, validation_status = 'unchecked', updated_at = ?
                WHERE chapter_id = ?
                """,
                (new_status, now, ch_id),
            )

    def invalidate_for_style_change(self, new_style_sha256: str) -> dict[str, Any]:
        """Invalidate translated blocks whose style_sha256 no longer matches new_style_sha256."""
        now = _utc_now_iso()
        with self.transaction():
            meta_row = self._conn.execute("SELECT style_sha256 FROM project_meta LIMIT 1").fetchone()
            if meta_row is None:
                raise LookupError(f"No document found in state store: {self.db_path}")

            stored_style = meta_row["style_sha256"] or ""
            meta_changed = bool(stored_style and stored_style != new_style_sha256)

            translated_rows = self._conn.execute(
                """
                SELECT block_id, chapter_id, style_sha256
                FROM blocks
                WHERE translation_status = 'translated'
                ORDER BY order_index ASC, block_id ASC
                """
            ).fetchall()

            invalidated_block_ids: list[str] = []
            affected_chapters: set[str] = set()

            for row in translated_rows:
                blk_style = row["style_sha256"] or ""
                mismatch = False
                if blk_style:
                    mismatch = blk_style != new_style_sha256
                elif meta_changed:
                    # Phase 1 baseline block inherited project_meta.style_sha256
                    mismatch = True

                if mismatch:
                    invalidated_block_ids.append(row["block_id"])
                    affected_chapters.add(row["chapter_id"])

            if invalidated_block_ids:
                for blk_id in invalidated_block_ids:
                    self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = NULL,
                            translation_status = 'pending',
                            validation_status = 'unchecked',
                            invalidated_reason = 'style_changed',
                            updated_at = ?
                        WHERE block_id = ?
                        """,
                        (now, blk_id),
                    )
                self._reset_affected_chapters(affected_chapters, now)

            self._conn.execute(
                "UPDATE project_meta SET style_sha256 = ?, updated_at = ?",
                (new_style_sha256, now),
            )

            return {
                "changed": bool(meta_changed or invalidated_block_ids),
                "invalidated_block_ids": invalidated_block_ids,
                "affected_chapters": sorted(affected_chapters),
            }

    def invalidate_for_glossary_change(
        self,
        new_glossary_version: str,
        new_glossary_sha256: str,
        new_entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Diff glossary entries against latest snapshot and selectively invalidate matching blocks."""
        now = _utc_now_iso()
        with self.transaction():
            meta_row = self._conn.execute(
                "SELECT glossary_sha256 FROM project_meta LIMIT 1"
            ).fetchone()
            if meta_row is None:
                raise LookupError(f"No document found in state store: {self.db_path}")

            translated_rows = self._conn.execute(
                """
                SELECT block_id, chapter_id, block_type, source_text
                FROM blocks
                WHERE translation_status = 'translated'
                ORDER BY order_index ASC, block_id ASC
                """
            ).fetchall()

            latest = self.get_latest_glossary_snapshot()
            if latest is None:
                self.record_glossary_snapshot(new_glossary_version, new_glossary_sha256, new_entries)
                return {
                    "changed": False,
                    "changed_terms": [],
                    "invalidated_block_ids": [],
                    "unaffected_blocks": len(translated_rows),
                    "affected_chapters": [],
                }

            if latest["glossary_sha256"] == new_glossary_sha256:
                if (meta_row["glossary_sha256"] or "") != new_glossary_sha256:
                    self._conn.execute(
                        "UPDATE project_meta SET glossary_sha256 = ?, glossary_version = ?, updated_at = ?",
                        (new_glossary_sha256, new_glossary_version, now),
                    )
                return {
                    "changed": False,
                    "changed_terms": [],
                    "invalidated_block_ids": [],
                    "unaffected_blocks": len(translated_rows),
                    "affected_chapters": [],
                }

            old_map = _normalize_glossary_map(latest["entries"])
            new_map = _normalize_glossary_map(new_entries)

            def _compile_entry_matcher(
                spec: tuple[str, str, bool, str, tuple[str, ...], tuple[str, ...]]
            ) -> dict[str, Any]:
                term, _, case_sens, scope, ex_pats, aliases = spec
                term_pats: list[re.Pattern[str]] = []
                for p in (term, *aliases):
                    escaped = re.escape(p)
                    pre = r"(?<![A-Za-z0-9_])" if (p and (p[0].isalnum() or p[0] == "_")) else ""
                    suf = r"(?![A-Za-z0-9_])" if (p and (p[-1].isalnum() or p[-1] == "_")) else ""
                    term_pats.append(re.compile(f"{pre}{escaped}{suf}", 0 if case_sens else re.IGNORECASE))
                ex_compiled: list[re.Pattern[str]] = []
                for ep in ex_pats:
                    try:
                        ex_compiled.append(re.compile(ep, re.IGNORECASE))
                    except re.error:
                        continue
                return {"scope": scope, "term_pats": term_pats, "exclude_pats": ex_compiled}

            changed_matchers: list[dict[str, Any]] = []
            changed_terms: list[str] = []
            seen_terms: set[str] = set()

            for key in sorted(set(old_map.keys()) | set(new_map.keys())):
                old_val = old_map.get(key)
                new_val = new_map.get(key)
                if old_val == new_val:
                    continue
                spec_for_name = new_val if new_val is not None else old_val
                assert spec_for_name is not None
                term = spec_for_name[0]
                if term not in seen_terms:
                    seen_terms.add(term)
                    changed_terms.append(term)
                if old_val is not None:
                    changed_matchers.append(_compile_entry_matcher(old_val))
                if new_val is not None:
                    changed_matchers.append(_compile_entry_matcher(new_val))

            def _matcher_hits_block(matcher: dict[str, Any], block_type: str, src_text: str) -> bool:
                if matcher["scope"] == "heading_only" and block_type != "heading":
                    return False
                masked = src_text
                for ex_re in matcher["exclude_pats"]:
                    masked = ex_re.sub(" ", masked)
                return any(tp.search(masked) for tp in matcher["term_pats"])

            invalidated_block_ids: list[str] = []
            unaffected_block_ids: list[str] = []
            affected_chapters: set[str] = set()

            for row in translated_rows:
                src = row["source_text"] or ""
                btype = str(row["block_type"] or "")
                if any(_matcher_hits_block(m, btype, src) for m in changed_matchers):
                    invalidated_block_ids.append(row["block_id"])
                    affected_chapters.add(row["chapter_id"])
                else:
                    unaffected_block_ids.append(row["block_id"])

            for blk_id in invalidated_block_ids:
                self._conn.execute(
                    """
                    UPDATE blocks
                    SET translated_text = NULL,
                        translation_status = 'pending',
                        validation_status = 'unchecked',
                        invalidated_reason = 'glossary_changed',
                        updated_at = ?
                    WHERE block_id = ?
                    """,
                    (now, blk_id),
                )

            # Unaffected blocks are proven clean under the new glossary hash
            for blk_id in unaffected_block_ids:
                self._conn.execute(
                    """
                    UPDATE blocks
                    SET glossary_sha256 = ?, updated_at = ?
                    WHERE block_id = ?
                    """,
                    (new_glossary_sha256, now, blk_id),
                )

            if affected_chapters:
                self._reset_affected_chapters(affected_chapters, now)

            self.record_glossary_snapshot(new_glossary_version, new_glossary_sha256, new_entries)

            return {
                "changed": True,
                "changed_terms": changed_terms,
                "invalidated_block_ids": invalidated_block_ids,
                "unaffected_blocks": len(unaffected_block_ids),
                "affected_chapters": sorted(affected_chapters),
            }

    def is_chapter_reusable(
        self,
        chapter_id: str,
        *,
        source_sha256: str,
        style_sha256: str,
        glossary_sha256: str,
        config_hash: str = "",
    ) -> tuple[bool, str]:
        """Return (True, 'verified_cache') iff chapter is verified and valid for all current hashes."""
        meta_row = self._conn.execute("SELECT * FROM project_meta LIMIT 1").fetchone()
        if meta_row is None:
            return (False, "no_document")
        if meta_row["source_sha256"] != source_sha256:
            return (False, "source_sha256_mismatch")

        ch_row = self._conn.execute(
            "SELECT * FROM chapters WHERE chapter_id = ?", (chapter_id,)
        ).fetchone()
        if ch_row is None:
            return (False, "chapter_not_found")
        if ch_row["validation_status"] != ValidationStatus.PASSED.value:
            return (False, f"chapter_not_verified:{ch_row['validation_status']}")

        blocks = self.get_blocks(chapter_id=chapter_id)
        if not blocks:
            return (False, "no_blocks")

        incomplete_statuses = {
            TranslationStatus.PENDING.value,
            TranslationStatus.IN_PROGRESS.value,
            TranslationStatus.FAILED.value,
            TranslationStatus.NEEDS_REVIEW.value,
        }
        incomplete_count = sum(1 for b in blocks if b.translation_status in incomplete_statuses)
        if incomplete_count > 0:
            return (False, f"incomplete_blocks:{incomplete_count}")

        if any(b.invalidated_reason for b in blocks):
            return (False, "invalidated_blocks")

        meta_style = meta_row["style_sha256"] or ""
        meta_glossary = meta_row["glossary_sha256"] or ""
        meta_cfg = meta_row["config_hash"] or ""

        for blk in blocks:
            if blk.translation_status != TranslationStatus.TRANSLATED.value:
                continue
            if not (blk.translated_text or "").strip():
                return (False, f"empty_translation:{blk.block_id}")

            eff_style = blk.style_sha256 or meta_style
            if style_sha256 and eff_style != style_sha256:
                return (False, "style_sha256_mismatch")

            eff_glossary = blk.glossary_sha256 or meta_glossary
            if glossary_sha256 and eff_glossary != glossary_sha256:
                return (False, "glossary_sha256_mismatch")

            if config_hash:
                eff_cfg = blk.config_hash or meta_cfg
                if eff_cfg and eff_cfg != config_hash:
                    return (False, "config_hash_mismatch")

        return (True, "verified_cache")

    def resolve_chapter_selector(self, selector: str) -> dict[str, Any]:
        """Resolve chapter selector by chapter_id, 1-based number, or title/substring.

        Returns one of:
          - {'status': 'matched', 'chapter': ChapterInfo}
          - {'status': 'ambiguous', 'candidates': list[dict], 'reason': str}
          - {'status': 'not_found', 'available': list[dict]}
        """
        chapters = self.get_chapters()
        available = [self._chapter_summary(ch) for ch in chapters]
        raw = (selector or "").strip()
        if not raw:
            return {"status": "not_found", "selector": selector, "available": available}

        raw_cf = raw.casefold()

        # 1. Exact chapter_id match
        for ch in chapters:
            if ch.chapter_id.casefold() == raw_cf:
                return {"status": "matched", "chapter": ch}

        # 2. Numeric selector ("2", "Chapter 2", "ch 2", "Part 2", "အခန်း 2")
        num_match = _NUMERIC_SELECTOR_RE.match(raw)
        if num_match is not None:
            num = int(num_match.group(1))
            title_num_re = re.compile(
                rf"^\s*(?:chapter|ch\.?|part|section|sec\.?|အခန်း)?\s*#?\s*0*{num}(?:\b|[:.\-\s])",
                re.IGNORECASE,
            )
            title_hits = [
                ch
                for ch in chapters
                if title_num_re.match(ch.title or "")
                or (ch.translated_title and title_num_re.match(ch.translated_title))
            ]
            if len(title_hits) == 1:
                return {"status": "matched", "chapter": title_hits[0]}
            if len(title_hits) > 1:
                return {
                    "status": "ambiguous",
                    "selector": selector,
                    "candidates": [self._chapter_summary(c) for c in title_hits],
                    "reason": f"Numeric selector {raw!r} matched {len(title_hits)} chapters by title.",
                }

            id_candidate = f"ch_{num:03d}"
            for ch in chapters:
                if ch.chapter_id.casefold() == id_candidate:
                    return {"status": "matched", "chapter": ch}

            # 1-based positional fallback (excluding frontmatter ch_000 when num >= 1)
            numbered = [ch for ch in chapters if ch.chapter_id.casefold() != "ch_000"]
            if 1 <= num <= len(numbered):
                return {"status": "matched", "chapter": numbered[num - 1]}
            if num == 0:
                for ch in chapters:
                    if ch.chapter_id.casefold() == "ch_000":
                        return {"status": "matched", "chapter": ch}
            return {"status": "not_found", "selector": selector, "available": available}

        # 3. Exact normalized title / translated_title match
        norm_raw = _normalize_text(raw)
        exact_title_hits = [
            ch
            for ch in chapters
            if _normalize_text(ch.title or "") == norm_raw
            or (ch.translated_title and _normalize_text(ch.translated_title) == norm_raw)
        ]
        if len(exact_title_hits) == 1:
            return {"status": "matched", "chapter": exact_title_hits[0]}
        if len(exact_title_hits) > 1:
            return {
                "status": "ambiguous",
                "selector": selector,
                "candidates": [self._chapter_summary(c) for c in exact_title_hits],
                "reason": f"Exact title {raw!r} matched {len(exact_title_hits)} chapters.",
            }

        # 4. Case-insensitive substring match against title or translated_title
        sub_hits = [
            ch
            for ch in chapters
            if norm_raw in _normalize_text(ch.title or "")
            or (ch.translated_title and norm_raw in _normalize_text(ch.translated_title))
        ]
        if len(sub_hits) == 1:
            return {"status": "matched", "chapter": sub_hits[0]}
        if len(sub_hits) > 1:
            return {
                "status": "ambiguous",
                "selector": selector,
                "candidates": [self._chapter_summary(c) for c in sub_hits],
                "reason": (
                    f"Selector {raw!r} matched {len(sub_hits)} chapters; "
                    "specify an exact chapter_id, chapter number, or more specific title."
                ),
            }

        return {"status": "not_found", "selector": selector, "available": available}

    def get_progress_summary(self) -> dict[str, Any]:
        """Return overall and per-chapter block, retry, validation, and cache statistics."""
        meta = self.get_project_meta()
        chapters = self.get_chapters()
        blocks = self.get_blocks()

        by_tstatus: dict[str, int] = {s: 0 for s in TRANSLATION_STATUSES}
        by_vstatus: dict[str, int] = {s: 0 for s in VALIDATION_STATUSES}
        blocks_by_chapter: dict[str, list[ContentBlock]] = {ch.chapter_id: [] for ch in chapters}
        total_retries = 0
        total_invalidated = 0

        for blk in blocks:
            by_tstatus[blk.translation_status] = by_tstatus.get(blk.translation_status, 0) + 1
            by_vstatus[blk.validation_status] = by_vstatus.get(blk.validation_status, 0) + 1
            total_retries += blk.retry_count
            if blk.invalidated_reason:
                total_invalidated += 1
            blocks_by_chapter.setdefault(blk.chapter_id, []).append(blk)

        chapter_summaries: list[dict[str, Any]] = []
        translated_chapters = 0
        verified_chapters = 0
        for ch in chapters:
            c_blocks = blocks_by_chapter.get(ch.chapter_id, [])
            c_counts: dict[str, int] = {s: 0 for s in TRANSLATION_STATUSES}
            c_retries = 0
            c_invalidated = 0
            for blk in c_blocks:
                c_counts[blk.translation_status] += 1
                c_retries += blk.retry_count
                if blk.invalidated_reason:
                    c_invalidated += 1
            if ch.status == TranslationStatus.TRANSLATED.value:
                translated_chapters += 1
            if ch.validation_status == ValidationStatus.PASSED.value:
                verified_chapters += 1
            chapter_summaries.append(
                {
                    "chapter_id": ch.chapter_id,
                    "order_index": ch.order_index,
                    "title": ch.title,
                    "translated_title": ch.translated_title,
                    "start_page": ch.start_page,
                    "end_page": ch.end_page,
                    "status": ch.status,
                    "validation_status": ch.validation_status,
                    "detection_source": ch.detection_source,
                    "confidence": ch.confidence,
                    "total_blocks": len(c_blocks),
                    "translated_blocks": c_counts["translated"],
                    "pending_blocks": c_counts["pending"],
                    "in_progress_blocks": c_counts["in_progress"],
                    "skipped_blocks": c_counts["skipped"],
                    "failed_blocks": c_counts["failed"],
                    "needs_review_blocks": c_counts["needs_review"],
                    "invalidated_blocks": c_invalidated,
                    "total_retries": c_retries,
                }
            )

        total_blocks = len(blocks)
        done_blocks = by_tstatus["translated"] + by_tstatus["skipped"]
        completion_pct = round((done_blocks / total_blocks) * 100.0, 2) if total_blocks > 0 else 0.0

        return {
            "doc_id": meta["doc_id"],
            "source_sha256": meta["source_sha256"],
            "style_sha256": meta["style_sha256"],
            "glossary_sha256": meta["glossary_sha256"],
            "glossary_version": meta["glossary_version"],
            "schema_version": self.get_schema_version(),
            "overall": {
                "total_chapters": len(chapters),
                "translated_chapters": translated_chapters,
                "verified_chapters": verified_chapters,
                "total_blocks": total_blocks,
                "by_translation_status": by_tstatus,
                "by_validation_status": by_vstatus,
                "failed_blocks": by_tstatus["failed"],
                "invalidated_blocks": total_invalidated,
                "total_retries": total_retries,
                "completion_pct": completion_pct,
            },
            "chapters": chapter_summaries,
        }

    def record_qa_report(self, scope: str, status: str, report_dict: dict[str, Any]) -> int:
        """Insert a QA report snapshot and return its row id."""
        if isinstance(status, ValidationStatus):
            status = status.value
        if status not in VALIDATION_STATUSES:
            raise ValueError(f"Invalid QA status: {status!r}. Must be one of {VALIDATION_STATUSES}")
        now = _utc_now_iso()
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO qa_reports (scope, status, report_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (scope, status, json.dumps(report_dict, ensure_ascii=False), now),
            )
            return int(cur.lastrowid)

    def get_qa_reports(self, scope: Optional[str] = None) -> list[dict[str, Any]]:
        """Retrieve QA reports, newest first."""
        if scope is None:
            rows = self._conn.execute("SELECT * FROM qa_reports ORDER BY id DESC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM qa_reports WHERE scope = ? ORDER BY id DESC", (scope,)
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["report"] = json.loads(item.pop("report_json") or "{}")
            results.append(item)
        return results

    def record_output(self, scope: str, output_path: str | Path, sha256: str) -> int:
        """Record a generated output file artifact and its SHA-256 digest."""
        now = _utc_now_iso()
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO outputs (scope, output_path, sha256, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (scope, str(output_path), sha256, now),
            )
            return int(cur.lastrowid)

    def get_outputs(self, scope: Optional[str] = None) -> list[dict[str, Any]]:
        """Retrieve recorded outputs, newest first."""
        if scope is None:
            rows = self._conn.execute("SELECT * FROM outputs ORDER BY id DESC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM outputs WHERE scope = ? ORDER BY id DESC", (scope,)
            ).fetchall()
        return [dict(row) for row in rows]

    def backfill_source_text_hashes(self) -> int:
        """Backfill empty blocks.source_text_sha256 values on migrated v2 databases."""
        rows = self._conn.execute(
            "SELECT block_id, source_text FROM blocks WHERE source_text_sha256 = '' OR source_text_sha256 IS NULL"
        ).fetchall()
        if not rows:
            return 0
        with self.transaction():
            for row in rows:
                self._conn.execute(
                    "UPDATE blocks SET source_text_sha256 = ? WHERE block_id = ?",
                    (compute_source_text_sha256(row["source_text"]), row["block_id"]),
                )
        return len(rows)

    def invalidate_for_config_change(
        self,
        new_config_hash: str,
        *,
        is_legacy_default: bool = False,
    ) -> dict[str, Any]:
        """Invalidate translated blocks whose config_hash no longer matches new_config_hash."""
        now = _utc_now_iso()
        with self.transaction():
            meta_row = self._conn.execute("SELECT config_hash FROM project_meta LIMIT 1").fetchone()
            if meta_row is None:
                raise LookupError(f"No document found in state store: {self.db_path}")

            stored_cfg = meta_row["config_hash"] or ""
            meta_changed = bool(stored_cfg and stored_cfg != new_config_hash)

            translated_rows = self._conn.execute(
                """
                SELECT block_id, chapter_id, config_hash
                FROM blocks
                WHERE translation_status = 'translated'
                ORDER BY order_index ASC, block_id ASC
                """
            ).fetchall()

            invalidated_block_ids: list[str] = []
            affected_chapters: set[str] = set()

            for row in translated_rows:
                blk_cfg = row["config_hash"] or ""
                eff_cfg = blk_cfg or stored_cfg
                if eff_cfg:
                    mismatch = eff_cfg != new_config_hash
                else:
                    # Migrated Phase 1/2 rows without config_hash remain valid under legacy defaults
                    mismatch = not is_legacy_default

                if mismatch:
                    invalidated_block_ids.append(row["block_id"])
                    affected_chapters.add(row["chapter_id"])

            if invalidated_block_ids:
                for blk_id in invalidated_block_ids:
                    self._conn.execute(
                        """
                        UPDATE blocks
                        SET translated_text = NULL,
                            translation_status = 'pending',
                            validation_status = 'unchecked',
                            invalidated_reason = 'config_changed',
                            updated_at = ?
                        WHERE block_id = ?
                        """,
                        (now, blk_id),
                    )
                self._reset_affected_chapters(affected_chapters, now)

            self._conn.execute(
                "UPDATE project_meta SET config_hash = ?, updated_at = ?",
                (new_config_hash, now),
            )

            return {
                "changed": bool(meta_changed or invalidated_block_ids),
                "invalidated_block_ids": invalidated_block_ids,
                "affected_chapters": sorted(affected_chapters),
            }

    def find_cached_translation_by_hash(
        self,
        source_text_sha256: str,
        *,
        block_type: str,
        source_text: str,
        style_sha256: str,
        glossary_sha256: str,
        config_hash: str,
        exclude_block_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Find an already-translated identical block matching all active cache hashes."""
        if not source_text_sha256 or "[[IMATH_" in (source_text or ""):
            return None
        rows = self._conn.execute(
            """
            SELECT block_id, source_text, translated_text, notes
            FROM blocks
            WHERE source_text_sha256 = ?
              AND block_type = ?
              AND translation_status = 'translated'
              AND style_sha256 = ?
              AND glossary_sha256 = ?
              AND config_hash = ?
            ORDER BY order_index ASC
            LIMIT 10
            """,
            (source_text_sha256, block_type, style_sha256, glossary_sha256, config_hash),
        ).fetchall()
        for row in rows:
            if exclude_block_id and row["block_id"] == exclude_block_id:
                continue
            tr = (row["translated_text"] or "").strip()
            if row["source_text"] == source_text and tr:
                return {
                    "source_block_id": row["block_id"],
                    "translated_text": tr,
                    "notes": row["notes"],
                }
        return None

    def upsert_translation_notes(self, notes: Sequence[Any]) -> int:
        """Insert or update structured TranslationNote rows without mutating source_text."""
        if not notes:
            return 0
        now = _utc_now_iso()
        count = 0
        with self.transaction():
            for raw in notes:
                item = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw)
                nid = str(item["note_id"])
                existing = self._conn.execute(
                    "SELECT status, confirmed FROM translation_notes WHERE note_id = ?",
                    (nid,),
                ).fetchone()
                # Preserve user review decisions if note already exists
                status = existing["status"] if existing else str(item.get("status") or "open")
                confirmed = int(existing["confirmed"]) if existing else int(bool(item.get("confirmed", False)))
                created_at = str(item.get("created_at") or now)
                self._conn.execute(
                    """
                    INSERT INTO translation_notes (
                        note_id, category, severity, needs_review, origin, confirmed, status,
                        chapter_id, block_id, source_page, source_excerpt, asset_ref,
                        literal_rendering, note_burmese, suggested_term, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(note_id) DO UPDATE SET
                        severity = excluded.severity,
                        needs_review = excluded.needs_review,
                        literal_rendering = CASE
                            WHEN excluded.literal_rendering != '' THEN excluded.literal_rendering
                            ELSE translation_notes.literal_rendering
                        END,
                        note_burmese = CASE
                            WHEN translation_notes.origin != 'user_override' THEN excluded.note_burmese
                            ELSE translation_notes.note_burmese
                        END,
                        suggested_term = COALESCE(excluded.suggested_term, translation_notes.suggested_term),
                        updated_at = excluded.updated_at
                    """,
                    (
                        nid,
                        str(item["category"]),
                        str(item.get("severity") or "warning"),
                        int(bool(item.get("needs_review", True))),
                        str(item.get("origin") or "code_extraction"),
                        confirmed,
                        status,
                        str(item.get("chapter_id") or "ch_001"),
                        str(item["block_id"]),
                        item.get("source_page"),
                        str(item.get("source_excerpt") or ""),
                        item.get("asset_ref"),
                        str(item.get("literal_rendering") or ""),
                        str(item.get("note_burmese") or ""),
                        item.get("suggested_term"),
                        created_at,
                        now,
                    ),
                )
                count += 1
        return count

    def get_translation_notes(
        self,
        *,
        chapter_id: Optional[str] = None,
        block_id: Optional[str] = None,
        include_dismissed: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve persisted Translation Notes ordered by source page and block_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if chapter_id is not None:
            clauses.append("chapter_id = ?")
            params.append(chapter_id)
        if block_id is not None:
            clauses.append("block_id = ?")
            params.append(block_id)
        if not include_dismissed:
            clauses.append("status != 'dismissed'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT * FROM translation_notes
            {where_sql}
            ORDER BY COALESCE(source_page, 999999) ASC, block_id ASC, created_at ASC
            """,
            params,
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["needs_review"] = bool(d["needs_review"])
            d["confirmed"] = bool(d["confirmed"])
            results.append(d)
        return results

    def apply_translation_note_override(
        self,
        note_id: str,
        *,
        status: Optional[str] = None,
        confirmed: Optional[bool] = None,
        note_burmese: Optional[str] = None,
    ) -> bool:
        """Apply a user review status/text override to an existing Translation Note."""
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            if status not in {"open", "accepted", "dismissed", "resolved"}:
                raise ValueError(f"Invalid note override status: {status!r}")
            updates.append("status = ?")
            params.append(status)
            if status == "dismissed":
                updates.append("needs_review = 0")
            elif status in {"accepted", "resolved"}:
                updates.append("needs_review = 0")
        if confirmed is not None:
            updates.append("confirmed = ?")
            params.append(int(bool(confirmed)))
        if note_burmese is not None and note_burmese.strip():
            updates.append("note_burmese = ?")
            params.append(note_burmese.strip())
            updates.append("origin = 'user_override'")
        if not updates:
            return False
        updates.append("updated_at = ?")
        params.append(_utc_now_iso())
        params.append(note_id)
        with self.transaction():
            cur = self._conn.execute(
                f"UPDATE translation_notes SET {', '.join(updates)} WHERE note_id = ?",
                params,
            )
            return cur.rowcount > 0

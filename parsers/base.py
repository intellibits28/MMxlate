"""Base parser abstractions, format auto-detection registry, and storage discovery."""

from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engine.ir import DocumentIR


SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".epub", ".docx")

def get_default_search_dirs() -> tuple[str, ...]:
    """Return default document discovery directories for the current platform."""
    if os.environ.get("TERMUX_VERSION") or Path("/storage/emulated/0").exists():
        return (
            "/storage/emulated/0/Download",
            "/storage/emulated/0/Documents",
            "~/storage/downloads",
            "~/storage/documents",
            "~/storage/shared/Download",
            "~/storage/shared/Documents",
            "~/Downloads",
            "~/Documents",
        )
    return (
        "~/Downloads",
        "~/Documents",
        ".",
    )


DEFAULT_SEARCH_DIRS: tuple[str, ...] = get_default_search_dirs()

_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:Figures?|Figs?\.)\s*\d+(?:\.\d+)?(?:\s*[–\-]\s*\d+(?:\.\d+)?)?", re.IGNORECASE),
    re.compile(r"\b(?:Tables?|Tabs?\.)\s*\d+(?:\.\d+)?(?:\s*[–\-]\s*\d+(?:\.\d+)?)?", re.IGNORECASE),
    re.compile(
        r"\b(?:Equations?|Eqs?\.)\s*\(?\s*\d+(?:\.\d+)?[a-z]?\s*\)?(?:\s*[–\-]\s*\(?\s*\d+(?:\.\d+)?[a-z]?\s*\)?)?",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:Algorithms?|Listings?|Theorems?|Lemmas?|Propositions?|Corollaries?|Definitions?)\s*\d+(?:\.\d+)?", re.IGNORECASE),
    re.compile(r"\b(?:Sections?|Secs?\.|Chapters?|Chs?\.)\s*\d+(?:\.\d+)*", re.IGNORECASE),
)


@dataclass
class InspectionReport:
    """Structured inspection summary produced before extraction/translation."""

    source_path: str
    source_sha256: str
    source_format: str
    file_size_bytes: int
    title: str
    page_count: int
    pdf_classification: str | None = None  # "digital" | "scanned" | "mixed" | None (for EPUB/DOCX)
    has_toc: bool = False
    toc_entries: list[dict[str, Any]] = field(default_factory=list)
    chapters: list[dict[str, Any]] = field(default_factory=list)
    total_images: int = 0
    image_count: int = 0
    equation_count: int = 0
    table_count: int = 0
    ocr_dependent_pages: list[int] = field(default_factory=list)
    page_stats: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image_count == 0 and self.total_images > 0:
            self.image_count = self.total_images
        elif self.total_images == 0 and self.image_count > 0:
            self.total_images = self.image_count

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_inspection_report(raw: InspectionReport | dict[str, Any]) -> dict[str, Any]:
    """Normalize either an InspectionReport or a plain dict into the canonical inspection dict."""
    data = raw.to_dict() if isinstance(raw, InspectionReport) else dict(raw)
    src_path = str(data.get("source_path", ""))
    file_size = data.get("file_size_bytes")
    if file_size is None and src_path and os.path.exists(src_path):
        try:
            file_size = os.path.getsize(src_path)
        except OSError:
            file_size = 0
    img_count = int(data.get("image_count", data.get("total_images", 0)) or 0)
    toc_entries = list(data.get("toc_entries") or [])
    chapters = list(data.get("chapters") or [])
    return {
        "source_path": src_path,
        "source_sha256": str(data.get("source_sha256", "")),
        "source_format": str(data.get("source_format", detect_format(src_path) if src_path else "unknown")),
        "file_size_bytes": int(file_size or 0),
        "title": str(data.get("title") or (Path(src_path).stem if src_path else "Untitled")),
        "page_count": int(data.get("page_count", len(chapters) or 1) or 0),
        "pdf_classification": data.get("pdf_classification"),
        "has_toc": bool(data.get("has_toc", bool(toc_entries))),
        "toc_entries": toc_entries,
        "chapters": chapters,
        "total_images": img_count,
        "image_count": img_count,
        "equation_count": int(data.get("equation_count", 0) or 0),
        "table_count": int(data.get("table_count", 0) or 0),
        "ocr_dependent_pages": list(data.get("ocr_dependent_pages") or []),
        "page_stats": list(data.get("page_stats") or []),
        "warnings": list(data.get("warnings") or []),
        "metadata": dict(data.get("metadata") or {}),
    }


class BaseParser(ABC):
    """Abstract base class for source document parsers (PDF, EPUB, DOCX)."""

    @abstractmethod
    def inspect(self, source_path: str | Path) -> InspectionReport | dict[str, Any]:
        """Inspect source file structure, chapter breakdown, assets, and OCR needs."""

    @abstractmethod
    def extract(
        self,
        source_path: str | Path,
        workspace_dir: str | Path,
        pages: list[int] | None = None,
        doc_id: str | None = None,
    ) -> DocumentIR:
        """Extract structured DocumentIR and visual assets without mutating source."""


def detect_format(path: str | Path) -> str:
    """Detect normalized source document format from file extension."""
    suffix = Path(path).suffix.lower()
    mapping = {
        ".pdf": "pdf",
        ".epub": "epub",
        ".docx": "docx",
    }
    if suffix not in mapping:
        raise ValueError(
            f"Unsupported document format {suffix!r} for {path}. "
            f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return mapping[suffix]


def get_parser(path_or_format: str | Path) -> BaseParser:
    """Return the appropriate parser instance for a file path or format name."""
    raw = str(path_or_format).strip().lower()
    if raw in ("pdf", "epub", "docx"):
        fmt = raw
    else:
        fmt = detect_format(path_or_format)

    if fmt == "pdf":
        from parsers.pdf import PDFParser

        return PDFParser()
    if fmt == "epub":
        from parsers.epub import EPUBParser

        return EPUBParser()
    if fmt == "docx":
        from parsers.docx import DocxParser

        return DocxParser()
    raise ValueError(f"Unsupported format: {fmt!r}")


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def make_doc_id(source_path: str | Path, source_sha256: str) -> str:
    """Generate a deterministic filesystem-safe document ID from filename + hash."""
    stem = Path(source_path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    slug = slug[:40] if slug else "document"
    return f"{slug}_{source_sha256[:8]}"


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page specification like '1-5' or '1,3,5-7'.

    Returns sorted unique 1-based page numbers within [1, total_pages].
    """
    if total_pages <= 0:
        raise ValueError(f"Document has no pages (total_pages={total_pages})")
    if not spec or not spec.strip():
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid page range segment: {part!r}")
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if start > end:
                raise ValueError(f"Page range start > end: {part!r}")
            if start < 1 or end > total_pages:
                raise ValueError(
                    f"Page range {part!r} out of bounds for document with {total_pages} pages"
                )
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number: {part!r}")
            page_num = int(part)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} out of bounds for document with {total_pages} pages"
                )
            selected.add(page_num)

    if not selected:
        raise ValueError(f"Empty page range specification: {spec!r}")
    return sorted(selected)


def extract_references(text: str) -> list[str]:
    """Extract deduplicated cross-references (Figure N, Table N, Eq. (N), etc.)."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for pattern in _REF_PATTERNS:
        for match in pattern.finditer(text):
            ref = re.sub(r"\s+", " ", match.group(0)).strip()
            key = ref.lower()
            if key not in seen:
                seen.add(key)
                found.append(ref)
    return found


def discover_documents(
    query: str | None = None,
    extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS,
    search_dirs: list[str | Path] | None = None,
    max_depth: int = 2,
) -> list[dict[str, Any]]:
    """Discover candidate documents (.pdf, .epub, .docx) across Android shared storage.

    Safely skips missing or permission-denied directories and deduplicates via realpath.
    """
    dirs_to_scan = search_dirs if search_dirs is not None else list(DEFAULT_SEARCH_DIRS)
    normalized_exts = tuple(ext.lower() for ext in extensions)
    query_lower = query.lower().strip() if query else None

    seen_realpaths: set[str] = set()
    seen_dirs: set[str] = set()
    results: list[dict[str, Any]] = []

    for raw_dir in dirs_to_scan:
        expanded = Path(os.path.expanduser(str(raw_dir)))
        try:
            if not expanded.exists() or not expanded.is_dir():
                continue
            real_root = os.path.realpath(expanded)
        except OSError:
            continue

        if real_root in seen_dirs:
            continue
        seen_dirs.add(real_root)

        root_depth = real_root.rstrip(os.sep).count(os.sep)
        try:
            for dirpath, dirnames, filenames in os.walk(real_root, followlinks=False):
                current_depth = dirpath.rstrip(os.sep).count(os.sep) - root_depth
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if not d.startswith(".") and current_depth < max_depth
                ]
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    if not fname.lower().endswith(normalized_exts):
                        continue
                    if query_lower and query_lower not in fname.lower():
                        continue
                    full_path = os.path.join(dirpath, fname)
                    try:
                        real_file = os.path.realpath(full_path)
                        if real_file in seen_realpaths:
                            continue
                        stat = os.stat(full_path)
                    except OSError:
                        continue
                    seen_realpaths.add(real_file)
                    results.append(
                        {
                            "path": full_path,
                            "name": fname,
                            "size_bytes": stat.st_size,
                            "mtime": stat.st_mtime,
                            "extension": Path(fname).suffix.lower(),
                        }
                    )
        except OSError:
            continue

    results.sort(key=lambda item: (-item["mtime"], item["name"].lower()))
    return results

"""Document parsers for Agy Document Translator (PDF, EPUB, DOCX)."""

from parsers.base import (
    DEFAULT_SEARCH_DIRS,
    SUPPORTED_EXTENSIONS,
    BaseParser,
    InspectionReport,
    detect_format,
    discover_documents,
    extract_references,
    get_parser,
    make_doc_id,
    normalize_inspection_report,
    parse_page_range,
)
from parsers.epub import EPUBParser
from parsers.pdf import PDFParser

__all__ = [
    "BaseParser",
    "DEFAULT_SEARCH_DIRS",
    "EPUBParser",
    "InspectionReport",
    "PDFParser",
    "SUPPORTED_EXTENSIONS",
    "detect_format",
    "discover_documents",
    "extract_references",
    "get_parser",
    "make_doc_id",
    "normalize_inspection_report",
    "parse_page_range",
]

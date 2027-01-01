"""Interactive Intake, 6-Slot Validation, HITL Dry-Run Gate, and Manifest Persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from engine.cache_guard import (
    SUPPORTED_CACHE_ACTIONS,
    compare_cache_fingerprints,
    compute_block_map_hash,
    compute_current_fingerprint,
    inspect_existing_db_state,
)
from engine.glossary import DEFAULT_GLOSSARY_PATH, check_glossary_domain_alignment
from engine.tone import (
    detect_document_type,
    list_tone_presets,
    resolve_tone_profile,
)
from parsers.base import (
    SUPPORTED_EXTENSIONS,
    discover_documents,
    make_doc_id,
    parse_page_range,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_SLOTS_INCOMPLETE = 2
EXIT_INCOMPLETE_TRANSLATION = 3
EXIT_AWAITING_CONFIRMATION = 4
EXIT_PLAN_HASH_MISMATCH = 5

SUPPORTED_OUTPUT_FORMATS: tuple[str, ...] = ("pdf", "epub", "typst")
SUPPORTED_PDF_MODES: tuple[str, ...] = ("text", "ocr", "auto")
SUPPORTED_COLLISION_POLICIES: tuple[str, ...] = ("resume", "skip", "overwrite")
SUPPORTED_LAYOUT_MODES: tuple[str, ...] = ("preserve-slide", "a4-reflow", "images-separate")

PDF_MODE_TO_OCR: dict[str, str] = {"text": "off", "ocr": "force", "auto": "auto"}
OCR_TO_PDF_MODE: dict[str, str] = {"off": "text", "force": "ocr", "auto": "auto"}

_EXT_TO_FORMAT: dict[str, str] = {
    ".pdf": "pdf",
    ".epub": "epub",
    ".typ": "typst",
}
_FORMAT_TO_EXT: dict[str, str] = {
    "pdf": ".pdf",
    "epub": ".epub",
    "typst": ".typ",
}

_NUMERIC_SELECTOR_RE = re.compile(
    r"^\s*(?:chapter|ch\.?|part|section|sec\.?|အခန်း)?\s*#?\s*(\d+)\s*$",
    re.IGNORECASE,
)
_NUMERIC_RANGE_RE = re.compile(
    r"^\s*(?:chapter|ch\.?|part|အခန်း)?\s*#?\s*(\d+)\s*[-–—]\s*(?:chapter|ch\.?|part|အခန်း)?\s*#?\s*(\d+)\s*$",
    re.IGNORECASE,
)


ANDROID_DEFAULT_OUTPUT_SUBDIR = "MMxlate translated documents"


def get_default_output_dir() -> Path:
    """Return the cross-platform default translated output directory.

    Priority:
    1. ``MMXLATE_OUTPUT_DIR`` environment variable (expanded).
    2. Android / Termux shared storage: ``/storage/emulated/0/Download/MMxlate translated documents``.
    3. Desktop (Linux / macOS / Windows): ``~/Documents/MMxlate``.
    """
    env_dir = os.environ.get("MMXLATE_OUTPUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    android_download = Path("/storage/emulated/0/Download")
    if os.environ.get("TERMUX_VERSION") or android_download.exists():
        return android_download / ANDROID_DEFAULT_OUTPUT_SUBDIR
    return Path.home() / "Documents" / "MMxlate"


DEFAULT_OUTPUT_DIR = get_default_output_dir()


def _default_output_path(
    source_path: Optional[str],
    *,
    mode: str,
    chapter: Optional[str] = None,
    output_format: str = "pdf",
) -> str:
    base_dir = get_default_output_dir()
    stem = Path(source_path).stem if source_path else "translated_document"
    ext = _FORMAT_TO_EXT.get((output_format or "pdf").strip().lower(), ".pdf")
    if mode == "chapter" and chapter:
        safe_ch = (
            "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in chapter.strip()).strip("_")
            or "chapter"
        )
        return str(base_dir / f"{stem}_{safe_ch}_mm{ext}")
    return str(base_dir / f"{stem}_mm{ext}")


def _normalize_text(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _chapter_field(ch: Any, name: str, default: Any = None) -> Any:
    if isinstance(ch, Mapping):
        return ch.get(name, default)
    return getattr(ch, name, default)


def _chapter_summary(ch: Any) -> dict[str, Any]:
    return {
        "chapter_id": str(_chapter_field(ch, "chapter_id", "") or ""),
        "title": str(_chapter_field(ch, "title", "") or ""),
        "translated_title": _chapter_field(ch, "translated_title"),
        "order_index": _chapter_field(ch, "order_index"),
        "start_page": _chapter_field(ch, "start_page"),
        "end_page": _chapter_field(ch, "end_page"),
    }


def _resolve_single_chapter(selector: str, chapters: Sequence[Any]) -> dict[str, Any]:
    available = [_chapter_summary(ch) for ch in chapters]
    raw = (selector or "").strip()
    if not raw:
        return {"status": "not_found", "selector": selector, "available": available}

    raw_cf = raw.casefold()

    # 1. Exact chapter_id match
    for ch in chapters:
        cid = str(_chapter_field(ch, "chapter_id", "") or "")
        if cid.casefold() == raw_cf:
            return {"status": "matched", "chapter": _chapter_summary(ch)}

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
            if title_num_re.match(str(_chapter_field(ch, "title", "") or ""))
            or (
                _chapter_field(ch, "translated_title")
                and title_num_re.match(str(_chapter_field(ch, "translated_title")))
            )
        ]
        if len(title_hits) == 1:
            return {"status": "matched", "chapter": _chapter_summary(title_hits[0])}
        if len(title_hits) > 1:
            return {
                "status": "ambiguous",
                "selector": selector,
                "candidates": [_chapter_summary(c) for c in title_hits],
                "reason": f"Numeric selector {raw!r} matched {len(title_hits)} chapters by title.",
            }

        id_candidate = f"ch_{num:03d}"
        for ch in chapters:
            if str(_chapter_field(ch, "chapter_id", "") or "").casefold() == id_candidate:
                return {"status": "matched", "chapter": _chapter_summary(ch)}

        numbered = [
            ch
            for ch in chapters
            if str(_chapter_field(ch, "chapter_id", "") or "").casefold() != "ch_000"
        ]
        if 1 <= num <= len(numbered):
            return {"status": "matched", "chapter": _chapter_summary(numbered[num - 1])}
        if num == 0:
            for ch in chapters:
                if str(_chapter_field(ch, "chapter_id", "") or "").casefold() == "ch_000":
                    return {"status": "matched", "chapter": _chapter_summary(ch)}
        return {"status": "not_found", "selector": selector, "available": available}

    # 3. Exact normalized title / translated_title match
    norm_raw = _normalize_text(raw)
    exact_hits = [
        ch
        for ch in chapters
        if _normalize_text(str(_chapter_field(ch, "title", "") or "")) == norm_raw
        or (
            _chapter_field(ch, "translated_title")
            and _normalize_text(str(_chapter_field(ch, "translated_title"))) == norm_raw
        )
    ]
    if len(exact_hits) == 1:
        return {"status": "matched", "chapter": _chapter_summary(exact_hits[0])}
    if len(exact_hits) > 1:
        return {
            "status": "ambiguous",
            "selector": selector,
            "candidates": [_chapter_summary(c) for c in exact_hits],
            "reason": f"Exact title {raw!r} matched {len(exact_hits)} chapters.",
        }

    # 4. Case-insensitive substring match
    sub_hits = [
        ch
        for ch in chapters
        if norm_raw in _normalize_text(str(_chapter_field(ch, "title", "") or ""))
        or (
            _chapter_field(ch, "translated_title")
            and norm_raw in _normalize_text(str(_chapter_field(ch, "translated_title")))
        )
    ]
    if len(sub_hits) == 1:
        return {"status": "matched", "chapter": _chapter_summary(sub_hits[0])}
    if len(sub_hits) > 1:
        return {
            "status": "ambiguous",
            "selector": selector,
            "candidates": [_chapter_summary(c) for c in sub_hits],
            "reason": (
                f"Selector {raw!r} matched {len(sub_hits)} chapters; "
                "specify an exact chapter_id, chapter number, or more specific title."
            ),
        }

    return {"status": "not_found", "selector": selector, "available": available}


def resolve_chapter_selectors(selector_spec: str, chapters: Sequence[Any]) -> dict[str, Any]:
    """Resolve a chapter selector, comma-separated list, or numeric range pre-extraction."""
    available = [_chapter_summary(ch) for ch in chapters]
    raw = (selector_spec or "").strip()
    if not raw:
        return {
            "status": "invalid",
            "selector": selector_spec,
            "available": available,
            "reason": "Chapter selector cannot be empty.",
        }

    # Check single-selector match on the full string first (in case title contains commas/hyphens).
    if "," not in raw:
        range_match = _NUMERIC_RANGE_RE.match(raw)
        if range_match is None:
            single = _resolve_single_chapter(raw, chapters)
            if single["status"] == "matched":
                ch = single["chapter"]
                return {"status": "matched", "chapter_ids": [ch["chapter_id"]], "chapters": [ch]}
            return single
    else:
        full_single = _resolve_single_chapter(raw, chapters)
        if full_single["status"] == "matched":
            ch = full_single["chapter"]
            return {"status": "matched", "chapter_ids": [ch["chapter_id"]], "chapters": [ch]}

    matched_chapters: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_part in raw.split(","):
        part = raw_part.strip()
        if not part:
            return {
                "status": "invalid",
                "selector": selector_spec,
                "available": available,
                "reason": f"Empty chapter selector segment in {selector_spec!r}.",
            }
        range_match = _NUMERIC_RANGE_RE.match(part)
        if range_match is not None:
            start_num = int(range_match.group(1))
            end_num = int(range_match.group(2))
            if start_num > end_num or start_num < 0:
                return {
                    "status": "invalid",
                    "selector": selector_spec,
                    "available": available,
                    "reason": f"Invalid chapter range {part!r}: start must be <= end.",
                }
            for num in range(start_num, end_num + 1):
                sub = _resolve_single_chapter(str(num), chapters)
                if sub["status"] != "matched":
                    sub["selector"] = part
                    return sub
                ch = sub["chapter"]
                if ch["chapter_id"] not in seen_ids:
                    seen_ids.add(ch["chapter_id"])
                    matched_chapters.append(ch)
            continue

        sub = _resolve_single_chapter(part, chapters)
        if sub["status"] != "matched":
            return sub
        ch = sub["chapter"]
        if ch["chapter_id"] not in seen_ids:
            seen_ids.add(ch["chapter_id"])
            matched_chapters.append(ch)

    if not matched_chapters:
        return {
            "status": "not_found",
            "selector": selector_spec,
            "available": available,
            "reason": f"No chapters matched {selector_spec!r}.",
        }
    return {
        "status": "matched",
        "chapter_ids": [ch["chapter_id"] for ch in matched_chapters],
        "chapters": matched_chapters,
    }


def resolve_source_slot(
    source_path: Optional[str],
    *,
    db_path: Optional[str] = None,
    ir: Any = None,
    discover_query: Optional[str] = None,
    search_dirs: Optional[list[str | Path]] = None,
) -> dict[str, Any]:
    """Validate and resolve the source document slot (`.pdf`, `.epub`, `.docx`)."""
    raw = (source_path or "").strip()
    if not raw:
        ir_src = str(getattr(ir, "source_path", "") or "").strip() if ir is not None else ""
        if ir_src and db_path:
            return {
                "status": "resolved",
                "value": ir_src,
                "source_format": str(getattr(ir, "source_format", "") or Path(ir_src).suffix.lstrip(".")).lower() or None,
                "from_db": True,
                "candidates": [],
                "error": None,
                "message": "Using source document recorded in SQLite progress DB.",
            }
        candidates = discover_documents(query=discover_query, search_dirs=search_dirs)
        return {
            "status": "missing",
            "value": None,
            "source_format": None,
            "from_db": False,
            "candidates": candidates[:20],
            "error": "missing_source_path",
            "message": (
                "No `--input` source document provided."
                + (f" Found {len(candidates)} candidate document(s) via discovery." if candidates else "")
            ),
        }

    p = Path(raw).expanduser()
    if not p.exists():
        candidates = discover_documents(query=discover_query or p.stem, search_dirs=search_dirs)
        return {
            "status": "missing",
            "value": str(p),
            "source_format": None,
            "from_db": False,
            "candidates": candidates[:20],
            "error": "source_not_found",
            "message": f"Source document not found: {p}",
        }

    if p.is_dir():
        candidates = discover_documents(query=discover_query, search_dirs=[str(p)])
        return {
            "status": "ambiguous" if candidates else "invalid",
            "value": str(p),
            "source_format": None,
            "from_db": False,
            "candidates": candidates[:20],
            "error": "source_is_directory",
            "message": f"`--input` points to a directory instead of a file: {p}",
        }

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "status": "invalid",
            "value": str(p),
            "source_format": ext.lstrip(".") or None,
            "from_db": False,
            "candidates": [],
            "error": "unsupported_source_format",
            "message": (
                f"Unsupported source extension {ext!r} for {p}. "
                f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
            ),
        }

    try:
        if not os.access(p, os.R_OK):
            raise PermissionError(f"Permission denied reading {p}")
        with open(p, "rb") as fh:
            fh.read(1)
    except OSError as exc:
        return {
            "status": "invalid",
            "value": str(p),
            "source_format": ext.lstrip("."),
            "from_db": False,
            "candidates": [],
            "error": "source_unreadable",
            "message": f"Source document is unreadable ({p}): {exc}",
        }

    resolved = str(p.resolve())
    return {
        "status": "resolved",
        "value": resolved,
        "source_format": ext.lstrip("."),
        "from_db": False,
        "candidates": [],
        "error": None,
        "message": f"Source verified: {resolved}",
    }


def resolve_output_slot(
    output_path: Optional[str],
    *,
    output_format: Optional[str] = None,
    source_path: Optional[str] = None,
    mode: str = "full-book",
    chapter: Optional[str] = None,
    adapter: Optional[str] = None,
    require_output: bool = True,
) -> dict[str, Any]:
    """Validate and resolve output path + format (`pdf`, `epub`, `typst`) without silent `.typ` PDF writes."""
    clean_fmt = (output_format or "").strip().lower() or None
    if clean_fmt is not None and clean_fmt not in SUPPORTED_OUTPUT_FORMATS:
        return {
            "status": "invalid",
            "value": output_path,
            "output_path": output_path,
            "output_format": clean_fmt,
            "error": "invalid_output_format",
            "message": (
                f"Unsupported --output-format {clean_fmt!r}. "
                f"Supported: {', '.join(SUPPORTED_OUTPUT_FORMATS)}"
            ),
        }

    if not require_output or (adapter == "batch-export" and not (output_path or "").strip()):
        eff_fmt = clean_fmt or "pdf"
        return {
            "status": "resolved",
            "value": None,
            "output_path": None,
            "output_format": eff_fmt,
            "not_required": True,
            "error": None,
            "message": "Output file not required for this operation.",
        }

    raw_out = (output_path or "").strip()
    if not raw_out:
        fmt = clean_fmt or "pdf"
        proposed = _default_output_path(
            source_path,
            mode=mode,
            chapter=chapter,
            output_format=fmt,
        )
        return {
            "status": "missing",
            "value": None,
            "output_path": None,
            "output_format": fmt,
            "proposed_default": {"output_path": proposed, "output_format": fmt},
            "error": "missing_output_path",
            "message": f"Output path is required (proposed default: `{proposed}`).",
        }

    p = Path(raw_out).expanduser()
    if p.exists() and p.is_dir():
        return {
            "status": "invalid",
            "value": str(p),
            "output_path": str(p),
            "output_format": clean_fmt,
            "error": "output_is_directory",
            "message": f"Output path points to a directory: {p}",
        }

    suffix = p.suffix.lower()
    inferred_fmt = _EXT_TO_FORMAT.get(suffix)
    if inferred_fmt is None:
        return {
            "status": "invalid",
            "value": str(p),
            "output_path": str(p),
            "output_format": clean_fmt,
            "error": "unsupported_output_extension",
            "message": (
                f"Unsupported output extension {suffix!r} for {p}. "
                "Use `.pdf`, `.epub`, or `.typ`."
            ),
        }

    if clean_fmt is not None and clean_fmt != inferred_fmt:
        return {
            "status": "invalid",
            "value": str(p),
            "output_path": str(p),
            "output_format": clean_fmt,
            "inferred_format": inferred_fmt,
            "error": "output_format_mismatch",
            "message": (
                f"Output extension {suffix!r} implies `{inferred_fmt}`, which conflicts with "
                f"`--output-format {clean_fmt}` (refusing silent binary write to `{p.name}`)."
            ),
        }

    if source_path:
        try:
            src_real = os.path.realpath(str(Path(source_path).expanduser()))
            dst_real = os.path.realpath(str(p))
        except OSError:
            src_real = ""
            dst_real = ""
        if src_real and src_real == dst_real:
            return {
                "status": "invalid",
                "value": str(p),
                "output_path": str(p),
                "output_format": clean_fmt or inferred_fmt,
                "error": "output_matches_source",
                "message": f"Refusing to overwrite source document: output `{p}` matches source `{source_path}`.",
            }

    eff_fmt = clean_fmt or inferred_fmt
    resolved_out = str(p.resolve())
    return {
        "status": "resolved",
        "value": resolved_out,
        "output_path": resolved_out,
        "output_format": eff_fmt,
        "inferred_format": inferred_fmt,
        "not_required": False,
        "error": None,
        "message": f"Output target: {resolved_out} ({eff_fmt})",
    }


def resolve_pdf_mode_slot(
    pdf_mode: Optional[str] = None,
    *,
    ocr_flag: Optional[str] = None,
    source_format: Optional[str] = None,
    inspection_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Validate and resolve `pdf_mode` (`text`, `ocr`, `auto`) -> parser `off`/`force`/`auto`."""
    clean_pdf_mode = (pdf_mode or "").strip().lower() or None
    clean_ocr_flag = (ocr_flag or "").strip().lower() or None

    if clean_pdf_mode is not None and clean_pdf_mode not in SUPPORTED_PDF_MODES:
        return {
            "status": "invalid",
            "value": clean_pdf_mode,
            "parser_ocr_mode": None,
            "ocr_dependent_pages": [],
            "error": "invalid_pdf_mode",
            "warnings": [],
            "message": f"Unsupported --pdf-mode {clean_pdf_mode!r}. Supported: {', '.join(SUPPORTED_PDF_MODES)}",
        }
    if clean_ocr_flag is not None and clean_ocr_flag not in ("off", "force", "auto"):
        return {
            "status": "invalid",
            "value": None,
            "parser_ocr_mode": clean_ocr_flag,
            "ocr_dependent_pages": [],
            "error": "invalid_ocr_mode",
            "warnings": [],
            "message": f"Unsupported --ocr {clean_ocr_flag!r}. Supported: auto, force, off",
        }

    if source_format and source_format.lower() != "pdf":
        return {
            "status": "not_applicable",
            "value": "not_applicable",
            "parser_ocr_mode": "off",
            "ocr_dependent_pages": [],
            "recommended_pdf_mode": "not_applicable",
            "error": None,
            "warnings": [],
            "message": f"PDF OCR mode not applicable for {source_format.upper()} source.",
        }

    if clean_pdf_mode is not None and clean_ocr_flag is not None:
        mapped_ocr = PDF_MODE_TO_OCR[clean_pdf_mode]
        if mapped_ocr != clean_ocr_flag:
            return {
                "status": "invalid",
                "value": clean_pdf_mode,
                "parser_ocr_mode": clean_ocr_flag,
                "ocr_dependent_pages": [],
                "error": "pdf_mode_ocr_conflict",
                "warnings": [],
                "message": (
                    f"Conflicting flags: --pdf-mode {clean_pdf_mode} maps to --ocr {mapped_ocr}, "
                    f"but --ocr {clean_ocr_flag} was also passed."
                ),
            }

    if clean_pdf_mode is not None:
        eff_pdf_mode = clean_pdf_mode
    elif clean_ocr_flag is not None:
        eff_pdf_mode = OCR_TO_PDF_MODE[clean_ocr_flag]
    else:
        eff_pdf_mode = "auto"

    parser_ocr_mode = PDF_MODE_TO_OCR[eff_pdf_mode]
    report = dict(inspection_report or {})
    ocr_pages = list(report.get("ocr_dependent_pages") or [])
    page_count = int(report.get("page_count") or 0)

    recommended = "auto"
    if report and str(report.get("source_format") or "pdf").lower() == "pdf":
        if not ocr_pages:
            recommended = "text"
        elif page_count > 0 and len(ocr_pages) >= page_count:
            recommended = "ocr"
        else:
            recommended = "auto"

    warnings: list[str] = []
    if eff_pdf_mode == "text" and ocr_pages:
        warnings.append(
            f"--pdf-mode text (--ocr off) selected, but {len(ocr_pages)} OCR-dependent page(s) "
            f"were detected ({ocr_pages[:10]}); those pages will not be OCR'd."
        )
    elif eff_pdf_mode == "ocr" and report and str(report.get("source_format") or "pdf").lower() == "pdf" and not ocr_pages and page_count > 0:
        warnings.append(
            "--pdf-mode ocr (--ocr force) selected, but all inspected PDF pages are digitally extractable; "
            "consider --pdf-mode text or auto."
        )

    return {
        "status": "resolved",
        "value": eff_pdf_mode,
        "parser_ocr_mode": parser_ocr_mode,
        "ocr_dependent_pages": ocr_pages,
        "recommended_pdf_mode": recommended,
        "error": None,
        "warnings": warnings,
        "message": f"PDF mode: {eff_pdf_mode} (parser --ocr {parser_ocr_mode})",
    }


def resolve_scope_slot(
    *,
    mode: Optional[str] = None,
    chapter: Optional[str] = None,
    scope: Optional[str] = None,
    pages: Optional[str] = None,
    chapters: Sequence[Any] = (),
    page_count: int = 0,
    chapter_resolution: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Validate and resolve scope (`all`, chapter selector/list/range, or page slice) pre-extraction."""
    clean_mode = (mode or "").strip().lower() or None
    clean_chapter = (chapter or "").strip() or None
    clean_scope = (scope or "").strip() or None
    clean_pages = (pages or "").strip() or None

    scope_is_all = clean_scope is not None and clean_scope.lower() == "all"
    scope_chapter_spec = clean_scope if (clean_scope and not scope_is_all) else None

    if clean_pages and (clean_chapter or scope_chapter_spec or clean_mode == "chapter"):
        return {
            "status": "invalid",
            "value": None,
            "effective_mode": clean_mode or "chapter",
            "chapter_ids": [],
            "pages": clean_pages,
            "error": "pages_chapter_conflict",
            "message": "Conflicting scope flags: `--pages` cannot be combined with `--chapter` / chapter `--scope`.",
        }

    if clean_mode == "full-book" and (clean_chapter or scope_chapter_spec):
        return {
            "status": "invalid",
            "value": None,
            "effective_mode": "full-book",
            "chapter_ids": [],
            "pages": clean_pages,
            "error": "mode_scope_conflict",
            "message": "Conflicting flags: `--mode full-book` cannot be combined with a chapter selector.",
        }

    if clean_chapter and scope_chapter_spec and clean_chapter.casefold() != scope_chapter_spec.casefold():
        return {
            "status": "invalid",
            "value": None,
            "effective_mode": "chapter",
            "chapter_ids": [],
            "pages": None,
            "error": "scope_chapter_conflict",
            "message": f"Conflicting selectors: --chapter {clean_chapter!r} != --scope {scope_chapter_spec!r}.",
        }

    effective_selector = clean_chapter or scope_chapter_spec
    if clean_mode == "chapter" and not effective_selector:
        return {
            "status": "missing",
            "value": None,
            "effective_mode": "chapter",
            "chapter_ids": [],
            "pages": None,
            "error": "missing_chapter_selector",
            "message": "`--mode chapter` requires `--chapter <selector>` or `--scope <chapters>`.",
        }

    if clean_pages:
        selected_pages: list[int] = []
        if page_count > 0:
            try:
                selected_pages = parse_page_range(clean_pages, page_count)
            except ValueError as exc:
                return {
                    "status": "invalid",
                    "value": f"pages:{clean_pages}",
                    "effective_mode": "full-book",
                    "chapter_ids": [],
                    "pages": clean_pages,
                    "error": "invalid_page_range",
                    "message": str(exc),
                }
        return {
            "status": "resolved",
            "value": f"pages:{clean_pages}",
            "effective_mode": "full-book",
            "chapter_ids": [],
            "pages": clean_pages,
            "selected_pages": selected_pages,
            "error": None,
            "message": f"Page slice scope: {clean_pages}",
        }

    if effective_selector:
        if chapter_resolution is not None:
            res_status = str(chapter_resolution.get("status") or "invalid")
            if res_status == "matched":
                ch_obj = chapter_resolution["chapter"]
                ch_sum = _chapter_summary(ch_obj)
                return {
                    "status": "resolved",
                    "value": ch_sum["chapter_id"],
                    "effective_mode": "chapter",
                    "chapter_ids": [ch_sum["chapter_id"]],
                    "chapters": [ch_sum],
                    "selector": effective_selector,
                    "pages": None,
                    "error": None,
                    "message": f"Chapter scope: {ch_sum['chapter_id']} ({ch_sum['title']})",
                }
            return {
                "status": res_status,
                "value": effective_selector,
                "effective_mode": "chapter",
                "chapter_ids": [],
                "selector": effective_selector,
                "candidates": chapter_resolution.get("candidates") or chapter_resolution.get("available") or [],
                "error": f"chapter_{res_status}",
                "message": chapter_resolution.get("reason")
                or f"Chapter selector `{effective_selector}` did not uniquely match ({res_status}).",
            }

        if chapters:
            res = resolve_chapter_selectors(effective_selector, chapters)
            if res["status"] != "matched":
                return {
                    "status": res["status"],
                    "value": effective_selector,
                    "effective_mode": "chapter",
                    "chapter_ids": [],
                    "selector": effective_selector,
                    "candidates": res.get("candidates") or res.get("available") or [],
                    "error": f"chapter_{res['status']}",
                    "message": res.get("reason")
                    or f"Chapter selector `{effective_selector}` could not be resolved ({res['status']}).",
                }
            cids = list(res["chapter_ids"])
            eff_mode = "chapter" if len(cids) == 1 else "chapters"
            return {
                "status": "resolved",
                "value": cids[0] if len(cids) == 1 else ",".join(cids),
                "effective_mode": eff_mode,
                "chapter_ids": cids,
                "chapters": res["chapters"],
                "selector": effective_selector,
                "pages": None,
                "error": None,
                "message": f"Chapter scope resolved: {', '.join(cids)}",
            }

        return {
            "status": "resolved",
            "value": effective_selector,
            "effective_mode": "chapter",
            "chapter_ids": [],
            "selector": effective_selector,
            "deferred": True,
            "pages": None,
            "error": None,
            "message": f"Chapter selector `{effective_selector}` queued for resolution.",
        }

    # Neither selector nor --pages provided
    if clean_mode == "full-book" or scope_is_all:
        return {
            "status": "resolved",
            "value": "all",
            "effective_mode": "full-book",
            "chapter_ids": [],
            "pages": None,
            "error": None,
            "message": "Scope: all chapters (full-book).",
        }

    if len(chapters) > 1:
        return {
            "status": "ambiguous",
            "value": None,
            "effective_mode": None,
            "chapter_ids": [],
            "chapters": [_chapter_summary(ch) for ch in chapters[:15]],
            "pages": None,
            "error": "multi_chapter_scope_unspecified",
            "message": (
                f"Document has {len(chapters)} chapters and no scope was specified. "
                "Specify `--mode full-book` / `--scope all` or `--chapter <selector>` (no silent full-book fallback)."
            ),
        }

    return {
        "status": "resolved",
        "value": "all",
        "effective_mode": "full-book",
        "chapter_ids": [],
        "pages": None,
        "error": None,
        "message": "Scope: all (single-chapter or default document).",
    }


def resolve_collision_slot(
    collision: Optional[str] = None,
    *,
    output_path: Optional[str] = None,
    db_path: Optional[str] = None,
    workspace_dir: Optional[str | Path] = None,
    doc_id: Optional[str] = None,
    source_path: Optional[str] = None,
    source_sha256: Optional[str] = None,
    cache_action: Optional[str] = None,
    cache_comparison: Optional[Mapping[str, Any]] = None,
    archive_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Validate collision policy (`resume`, `skip`, `overwrite`) and cache-action gate."""
    clean_collision = (collision or "").strip().lower() or None
    clean_cache_action = (cache_action or "").strip().lower() or None

    candidate_db: Optional[Path] = None
    if db_path:
        candidate_db = Path(db_path).expanduser().resolve()
    elif workspace_dir and (doc_id or (source_path and source_sha256)):
        eff_doc_id = doc_id or make_doc_id(source_path, source_sha256)
        candidate_db = Path(workspace_dir).expanduser().resolve() / "progress" / f"{eff_doc_id}.db"

    eff_archive_dir = (
        str(Path(archive_dir).expanduser().resolve())
        if archive_dir
        else None
    )
    output_exists = bool(output_path and Path(output_path).expanduser().exists())
    db_exists = bool(candidate_db and candidate_db.exists())
    collision_targets: list[str] = []
    if output_exists:
        collision_targets.append("output")
    if db_exists:
        collision_targets.append("progress_db")
    has_collision = bool(collision_targets)

    cmp_data = dict(cache_comparison) if isinstance(cache_comparison, Mapping) else {}
    has_fp_state = bool(db_exists and cmp_data.get("has_existing_state"))
    exact_match = bool(cmp_data.get("exact_match")) if has_fp_state else True
    mismatched_fields = list(cmp_data.get("mismatched_fields") or [])
    post_export_or_qa = bool(cmp_data.get("post_export_or_qa", False))

    if clean_cache_action is not None and clean_cache_action not in SUPPORTED_CACHE_ACTIONS:
        return {
            "status": "invalid",
            "value": clean_collision,
            "cache_action": clean_cache_action,
            "has_collision": has_collision,
            "collision_targets": collision_targets,
            "output_exists": output_exists,
            "db_exists": db_exists,
            "db_path": str(candidate_db) if candidate_db else None,
            "archive_dir": eff_archive_dir,
            "post_export_or_qa": post_export_or_qa,
            "cache_fingerprint": cmp_data or None,
            "choices": list(SUPPORTED_CACHE_ACTIONS),
            "error": "invalid_cache_action",
            "message": (
                f"Unsupported --cache-action {clean_cache_action!r}. "
                f"Supported: {', '.join(SUPPORTED_CACHE_ACTIONS)}"
            ),
        }

    if clean_collision is not None and clean_collision not in SUPPORTED_COLLISION_POLICIES:
        return {
            "status": "invalid",
            "value": clean_collision,
            "cache_action": clean_cache_action,
            "has_collision": False,
            "collision_targets": [],
            "output_exists": False,
            "db_exists": False,
            "db_path": db_path,
            "archive_dir": eff_archive_dir,
            "post_export_or_qa": False,
            "cache_fingerprint": None,
            "error": "invalid_collision_policy",
            "message": (
                f"Unsupported --collision {clean_collision!r}. "
                f"Supported: {', '.join(SUPPORTED_COLLISION_POLICIES)}"
            ),
        }

    if clean_collision is not None:
        # Fingerprint guard for `--collision resume` when an existing SQLite/sidecar DB exists
        if clean_collision == "resume" and has_fp_state:
            if not exact_match:
                mismatch_str = ", ".join(mismatched_fields) if mismatched_fields else "unknown"
                if clean_cache_action == "continue":
                    return {
                        "status": "invalid",
                        "value": clean_collision,
                        "cache_action": clean_cache_action,
                        "has_collision": has_collision,
                        "collision_targets": collision_targets,
                        "output_exists": output_exists,
                        "db_exists": db_exists,
                        "db_path": str(candidate_db) if candidate_db else None,
                        "archive_dir": eff_archive_dir,
                        "post_export_or_qa": post_export_or_qa,
                        "cache_fingerprint": cmp_data,
                        "choices": ["archive-and-fresh", "reset"],
                        "error": "cache_continue_requires_exact_fingerprint_match",
                        "message": (
                            f"`--cache-action continue` requires an exact 5-part fingerprint match, "
                            f"but existing DB mismatches on [{mismatch_str}]. "
                            "Choose `--cache-action archive-and-fresh` (archives old DB to `.mmxlate/archive/`) "
                            "or `--cache-action reset`."
                        ),
                    }
                if clean_cache_action is None:
                    return {
                        "status": "ambiguous",
                        "value": clean_collision,
                        "cache_action": None,
                        "has_collision": has_collision,
                        "collision_targets": collision_targets,
                        "output_exists": output_exists,
                        "db_exists": db_exists,
                        "db_path": str(candidate_db) if candidate_db else None,
                        "archive_dir": eff_archive_dir,
                        "post_export_or_qa": post_export_or_qa,
                        "cache_fingerprint": cmp_data,
                        "choices": ["archive-and-fresh", "reset"],
                        "error": "cache_fingerprint_mismatch",
                        "message": (
                            f"Silent `--collision resume` blocked: existing progress DB fingerprint mismatches "
                            f"on [{mismatch_str}]"
                            + (" (post-export/QA DB detected)" if post_export_or_qa else "")
                            + ". Choose `--cache-action archive-and-fresh` or `--cache-action reset`."
                        ),
                    }
                # Explicit `archive-and-fresh` or `reset` resolves the mismatch gate cleanly
                return {
                    "status": "resolved",
                    "value": clean_collision,
                    "cache_action": clean_cache_action,
                    "has_collision": has_collision,
                    "collision_targets": collision_targets,
                    "output_exists": output_exists,
                    "db_exists": db_exists,
                    "db_path": str(candidate_db) if candidate_db else None,
                    "archive_dir": eff_archive_dir,
                    "post_export_or_qa": post_export_or_qa,
                    "cache_fingerprint": cmp_data,
                    "error": None,
                    "message": (
                        f"Collision policy: resume with `--cache-action {clean_cache_action}` "
                        f"(resolves fingerprint mismatch on [{mismatch_str}])."
                    ),
                }

            # Exact fingerprint match with existing DB state
            eff_action = clean_cache_action or "continue"
            ask_back_rec = bool(post_export_or_qa and clean_cache_action is None)
            return {
                "status": "resolved",
                "value": clean_collision,
                "cache_action": eff_action,
                "has_collision": has_collision,
                "collision_targets": collision_targets,
                "output_exists": output_exists,
                "db_exists": db_exists,
                "db_path": str(candidate_db) if candidate_db else None,
                "archive_dir": eff_archive_dir,
                "post_export_or_qa": post_export_or_qa,
                "ask_back_recommended": ask_back_rec,
                "cache_fingerprint": cmp_data,
                "error": None,
                "message": (
                    f"Collision policy: {clean_collision} "
                    f"(fingerprint exact match; cache_action={eff_action}"
                    + ("; post-export/QA DB — confirm reuse vs archive-and-fresh" if ask_back_rec else "")
                    + ")"
                ),
            }

        eff_other_action = clean_cache_action or (
            "reset" if (clean_collision == "overwrite" and db_exists) else None
        )
        return {
            "status": "resolved",
            "value": clean_collision,
            "cache_action": eff_other_action,
            "has_collision": has_collision,
            "collision_targets": collision_targets,
            "output_exists": output_exists,
            "db_exists": db_exists,
            "db_path": str(candidate_db) if candidate_db else None,
            "archive_dir": eff_archive_dir,
            "post_export_or_qa": post_export_or_qa,
            "cache_fingerprint": cmp_data or None,
            "error": None,
            "message": f"Collision policy: {clean_collision}"
            + (f" (cache_action={eff_other_action})" if eff_other_action else ""),
        }

    if has_collision:
        return {
            "status": "ambiguous",
            "value": None,
            "cache_action": clean_cache_action,
            "has_collision": True,
            "collision_targets": collision_targets,
            "output_exists": output_exists,
            "db_exists": db_exists,
            "db_path": str(candidate_db) if candidate_db else None,
            "archive_dir": eff_archive_dir,
            "post_export_or_qa": post_export_or_qa,
            "cache_fingerprint": cmp_data or None,
            "choices": list(SUPPORTED_COLLISION_POLICIES),
            "error": "collision_policy_required",
            "message": (
                f"Existing artifact(s) found ({', '.join(collision_targets)}). "
                "Specify `--collision resume|skip|overwrite`"
                + (
                    f" (progress DB fingerprint mismatches on [{', '.join(mismatched_fields)}]; "
                    "pass `--cache-action archive-and-fresh|reset` if resuming)."
                    if has_fp_state and not exact_match
                    else "."
                )
            ),
        }

    return {
        "status": "resolved",
        "value": "resume",
        "cache_action": clean_cache_action,
        "has_collision": False,
        "collision_targets": [],
        "output_exists": False,
        "db_exists": False,
        "db_path": str(candidate_db) if candidate_db else None,
        "archive_dir": eff_archive_dir,
        "post_export_or_qa": False,
        "cache_fingerprint": None,
        "error": None,
        "message": "No existing output or progress DB collision (default: resume).",
    }


def resolve_glossary_slot(
    glossary_path: Optional[str | Path] = None,
    *,
    override_glossary_path: Optional[str | Path] = None,
    detected_doc_type: Optional[str] = None,
    explicit_doc_type: Optional[str] = None,
) -> dict[str, Any]:
    """Validate glossary file existence and surface domain-alignment warnings."""
    base_p = (
        Path(glossary_path).expanduser().resolve()
        if glossary_path
        else DEFAULT_GLOSSARY_PATH.resolve()
    )
    if not base_p.exists() or not base_p.is_file():
        return {
            "status": "missing",
            "value": str(base_p),
            "override_glossary_path": str(override_glossary_path) if override_glossary_path else None,
            "warning": None,
            "error": "glossary_not_found",
            "message": f"Glossary file not found: {base_p}",
        }

    ov_resolved: Optional[str] = None
    if override_glossary_path:
        ov_p = Path(override_glossary_path).expanduser().resolve()
        if not ov_p.exists() or not ov_p.is_file():
            return {
                "status": "missing",
                "value": str(base_p),
                "override_glossary_path": str(ov_p),
                "warning": None,
                "error": "override_glossary_not_found",
                "message": f"Override glossary file not found: {ov_p}",
            }
        ov_resolved = str(ov_p)

    effective_doc_type = explicit_doc_type or detected_doc_type
    warn = check_glossary_domain_alignment(base_p, effective_doc_type)
    return {
        "status": "resolved",
        "value": str(base_p),
        "override_glossary_path": ov_resolved,
        "warning": warn,
        "error": None,
        "message": f"Glossary verified: {base_p}",
    }


def resolve_tone_slot(tone_profile: Any, detected: Any) -> dict[str, Any]:
    """Treat auto-detected/default tone as a suggestion only; require confirmation or override."""
    source = getattr(tone_profile, "source", "default")
    preset_id = getattr(tone_profile, "preset_id", "default")
    register = getattr(tone_profile, "register", "")
    doc_type = getattr(tone_profile, "doc_type", "default")
    mixed_register = bool(getattr(tone_profile, "mixed_register", False))
    det_type = getattr(detected, "doc_type", doc_type)
    det_conf = round(float(getattr(detected, "confidence", 0.0)), 3)

    if source in {"explicit_preset", "explicit_custom", "explicit_register", "explicit_doc_type"}:
        return {
            "status": "resolved",
            "value": preset_id,
            "register": register,
            "source": source,
            "doc_type": doc_type,
            "mixed_register": mixed_register,
            "suggested_only": False,
            "locked": False,
            "error": None,
            "message": f"Tone confirmed ({source}): {preset_id} ({register})",
        }

    return {
        "status": "ambiguous",
        "value": None,
        "suggested_tone": preset_id,
        "suggested_register": register,
        "source": source,
        "doc_type": det_type,
        "doc_type_confidence": det_conf,
        "mixed_register": mixed_register,
        "suggested_only": True,
        "locked": False,
        "custom_tone_supported": True,
        "choices": list_tone_presets(),
        "error": "tone_confirmation_required",
        "message": (
            f"Detected document type `{det_type}` -> suggested tone `{preset_id}` "
            "(suggestion only, never locked). Confirm with `--tone <preset>` or override with any custom "
            "`--tone \"<style>\"` (e.g., light self-study style for an academic paper)."
        ),
    }


def resolve_layout_mode_slot(
    layout_mode: Optional[str] = None,
    *,
    inspection_report: Optional[Mapping[str, Any]] = None,
    ir: Any = None,
) -> dict[str, Any]:
    """Detect landscape slide decks and gate `--layout-mode` before translation."""
    clean_mode = (layout_mode or "").strip().lower() or None

    report_meta = (inspection_report or {}).get("metadata") or {}
    ir_meta = (getattr(ir, "metadata", None) or {}) if ir is not None else {}
    slide_detection = dict(
        report_meta.get("slide_detection")
        or ir_meta.get("slide_detection")
        or {}
    )
    if not slide_detection:
        stats = list((inspection_report or {}).get("page_stats") or [])
        if stats:
            ls_cnt = sum(
                1
                for s in stats
                if bool(s.get("is_landscape"))
                or str(s.get("orientation") or "").lower() == "landscape"
            )
            ratio = ls_cnt / max(1, len(stats))
            slide_detection = {
                "is_slide_deck": ratio >= 0.70,
                "landscape_pages": ls_cnt,
                "portrait_pages": max(0, len(stats) - ls_cnt),
                "landscape_ratio": round(ratio, 4),
            }

    is_slide_deck = bool(slide_detection.get("is_slide_deck", False))

    if clean_mode is not None and clean_mode not in SUPPORTED_LAYOUT_MODES:
        return {
            "status": "invalid",
            "value": clean_mode,
            "is_slide_deck": is_slide_deck,
            "suggested_default": "preserve-slide" if is_slide_deck else "a4-reflow",
            "suggested_only": False,
            "locked": False,
            "choices": list(SUPPORTED_LAYOUT_MODES),
            "slide_detection": slide_detection,
            "error": "invalid_layout_mode",
            "message": (
                f"Unsupported --layout-mode {clean_mode!r}. "
                f"Supported: {', '.join(SUPPORTED_LAYOUT_MODES)}"
            ),
        }

    if is_slide_deck:
        if clean_mode is None:
            ls_pages = int(slide_detection.get("landscape_pages") or 0)
            dom_ratio = str(slide_detection.get("dominant_aspect_ratio") or "landscape")
            vis_inv = slide_detection.get("visual_inventory") or {}
            rasters = int(vis_inv.get("substantive_rasters") or 0)
            icons = int(vis_inv.get("small_icons") or 0)
            vec_pages = list(vis_inv.get("vector_diagram_candidate_pages") or [])
            return {
                "status": "ambiguous",
                "value": None,
                "is_slide_deck": True,
                "suggested_default": "preserve-slide",
                "suggested_only": True,
                "locked": False,
                "choices": list(SUPPORTED_LAYOUT_MODES),
                "slide_detection": slide_detection,
                "error": "layout_mode_confirmation_required",
                "message": (
                    f"Detected landscape slide deck ({ls_pages} landscape slide(s), {dom_ratio}; "
                    f"visuals: {rasters} raster(s), {icons} icon(s), vector diagrams on pages {vec_pages or 'none'}). "
                    "Suggested layout: `preserve-slide` (suggestion only, never locked). "
                    "Choose `--layout-mode preserve-slide | a4-reflow | images-separate`."
                ),
            }
        return {
            "status": "resolved",
            "value": clean_mode,
            "is_slide_deck": True,
            "suggested_default": "preserve-slide",
            "suggested_only": False,
            "locked": False,
            "choices": list(SUPPORTED_LAYOUT_MODES),
            "slide_detection": slide_detection,
            "error": None,
            "message": f"Slide layout mode confirmed: {clean_mode}",
        }

    if clean_mode is not None:
        return {
            "status": "resolved",
            "value": clean_mode,
            "is_slide_deck": False,
            "suggested_default": "a4-reflow",
            "suggested_only": False,
            "locked": False,
            "choices": list(SUPPORTED_LAYOUT_MODES),
            "slide_detection": slide_detection,
            "error": None,
            "message": f"Layout mode: {clean_mode}",
        }

    return {
        "status": "not_applicable",
        "value": "a4-reflow",
        "is_slide_deck": False,
        "suggested_default": "a4-reflow",
        "suggested_only": False,
        "locked": False,
        "choices": list(SUPPORTED_LAYOUT_MODES),
        "slide_detection": slide_detection,
        "error": None,
        "message": "Non-slide document: layout mode defaults to a4-reflow (no prompt needed).",
    }


def compute_plan_hash(plan_payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical resolved intake slots & tone config."""
    slots = plan_payload.get("slots") or {}
    canonical_obj = {
        "doc_id": plan_payload.get("doc_id"),
        "db_path": plan_payload.get("db_path"),
        "notes_mode": plan_payload.get("notes_mode", "appendix"),
        "resolved_tone": {
            "preset_id": (plan_payload.get("resolved_tone") or {}).get("preset_id"),
            "register": (plan_payload.get("resolved_tone") or {}).get("register"),
            "doc_type": (plan_payload.get("resolved_tone") or {}).get("doc_type"),
            "mixed_register": (plan_payload.get("resolved_tone") or {}).get("mixed_register"),
        },
        "slots": {
            "source_path": (slots.get("source_path") or {}).get("value"),
            "output_path": (slots.get("output_path") or {}).get("value"),
            "output_format": (slots.get("output_path") or {}).get("output_format"),
            "pdf_mode": (slots.get("pdf_mode") or {}).get("value"),
            "parser_ocr_mode": (slots.get("pdf_mode") or {}).get("parser_ocr_mode"),
            "scope": (slots.get("scope") or {}).get("value"),
            "scope_mode": (slots.get("scope") or {}).get("effective_mode"),
            "chapter_ids": (slots.get("scope") or {}).get("chapter_ids") or [],
            "pages": (slots.get("scope") or {}).get("pages"),
            "collision": (slots.get("collision") or {}).get("value"),
            "cache_action": (slots.get("collision") or {}).get("cache_action"),
            "layout_mode": (slots.get("layout_mode") or {}).get("value"),
            "glossary_path": (slots.get("glossary_path") or {}).get("value"),
            "override_glossary_path": (slots.get("glossary_path") or {}).get("override_glossary_path"),
        },
    }
    raw = json.dumps(canonical_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_intake_plan(
    *,
    source_path: Optional[str] = None,
    inspection_report: Optional[Mapping[str, Any]] = None,
    ir: Any = None,
    output_path: Optional[str] = None,
    output_format: Optional[str] = None,
    mode: Optional[str] = None,
    chapter: Optional[str] = None,
    chapter_resolution: Optional[Mapping[str, Any]] = None,
    explicit_tone: Optional[str] = None,
    explicit_register: Optional[str] = None,
    explicit_doc_type: Optional[str] = None,
    mixed_register: Optional[bool] = None,
    notes_mode: str = "appendix",
    pdf_mode: Optional[str] = None,
    ocr_mode: Optional[str] = None,
    scope: Optional[str] = None,
    pages: Optional[str] = None,
    collision: Optional[str] = None,
    cache_action: Optional[str] = None,
    layout_mode: Optional[str] = None,
    glossary_path: Optional[str | Path] = None,
    override_glossary_path: Optional[str | Path] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    doc_id: Optional[str] = None,
    adapter: Optional[str] = None,
    discover_query: Optional[str] = None,
    search_dirs: Optional[list[str | Path]] = None,
    require_output: bool = True,
    manifest_path: Optional[str | Path] = None,
    block_map_hash: Optional[str] = None,
    extractor_version: Optional[str] = None,
) -> dict[str, Any]:
    """Validate all 6 slots & tone settings and return a structured HITL intake plan."""
    report = dict(inspection_report or {})
    src_hint = source_path or str(report.get("source_path") or (getattr(ir, "source_path", "") if ir else "") or "")
    chapters = list(report.get("chapters") or (getattr(ir, "chapters", []) if ir else []) or [])
    chapter_count = len(chapters)
    page_count = int(report.get("page_count") or (getattr(ir, "page_count", 0) if ir else 0) or 0)
    source_sha256 = str(report.get("source_sha256") or (getattr(ir, "source_sha256", "") if ir else "") or "")
    effective_doc_id = (
        doc_id
        or (getattr(ir, "doc_id", None) if ir is not None else None)
        or (make_doc_id(src_hint, source_sha256) if src_hint and source_sha256 else None)
    )

    source_slot = resolve_source_slot(
        src_hint or None,
        db_path=str(db_path) if db_path else None,
        ir=ir,
        discover_query=discover_query,
        search_dirs=search_dirs,
    )
    resolved_src = source_slot.get("value") or src_hint
    source_format = (
        report.get("source_format")
        or (getattr(ir, "source_format", None) if ir else None)
        or source_slot.get("source_format")
    )

    detected = detect_document_type(ir if ir is not None else report)
    tone_profile = resolve_tone_profile(
        explicit_tone=explicit_tone,
        explicit_register=explicit_register,
        explicit_doc_type=explicit_doc_type,
        detected=detected,
        mixed_register=mixed_register,
    )

    scope_slot = resolve_scope_slot(
        mode=mode,
        chapter=chapter,
        scope=scope,
        pages=pages,
        chapters=chapters,
        page_count=page_count,
        chapter_resolution=chapter_resolution,
    )

    eff_mode = scope_slot.get("effective_mode") or (mode or ("chapter" if chapter else "full-book"))
    output_slot = resolve_output_slot(
        output_path,
        output_format=output_format,
        source_path=resolved_src or None,
        mode=("chapter" if eff_mode == "chapter" else "full-book"),
        chapter=chapter or (scope_slot.get("chapter_ids")[0] if scope_slot.get("chapter_ids") else None),
        adapter=adapter,
        require_output=require_output,
    )

    pdf_mode_slot = resolve_pdf_mode_slot(
        pdf_mode,
        ocr_flag=ocr_mode,
        source_format=source_format,
        inspection_report=report,
    )

    glossary_slot = resolve_glossary_slot(
        glossary_path,
        override_glossary_path=override_glossary_path,
        detected_doc_type=detected.doc_type,
        explicit_doc_type=explicit_doc_type,
    )

    tone_slot = resolve_tone_slot(tone_profile, detected)

    layout_mode_slot = resolve_layout_mode_slot(
        layout_mode,
        inspection_report=report,
        ir=ir,
    )

    eff_manifest_path: Optional[Path] = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path
        else (resolve_manifest_path(workspace=workspace_dir) if workspace_dir else None)
    )
    existing_manifest_data: Optional[dict[str, Any]] = None
    if eff_manifest_path is not None and eff_manifest_path.exists():
        try:
            existing_manifest_data = load_manifest(eff_manifest_path)
        except Exception:
            existing_manifest_data = None

    archive_dir_path: Optional[Path] = (
        eff_manifest_path.parent / "archive"
        if eff_manifest_path is not None
        else (
            resolve_manifest_path(workspace=workspace_dir).parent / "archive"
            if workspace_dir
            else None
        )
    )
    candidate_db_for_fp: Optional[Path] = None
    if db_path:
        candidate_db_for_fp = Path(db_path).expanduser().resolve()
    elif workspace_dir and (effective_doc_id or (resolved_src and source_sha256)):
        fp_doc_id = effective_doc_id or make_doc_id(resolved_src, source_sha256)
        candidate_db_for_fp = (
            Path(workspace_dir).expanduser().resolve() / "progress" / f"{fp_doc_id}.db"
        )

    ir_blocks = getattr(ir, "blocks", None) if ir is not None else None
    current_fingerprint = compute_current_fingerprint(
        source_sha256=source_sha256 or None,
        source_format=source_format,
        glossary_path=glossary_slot.get("value") or glossary_path,
        override_glossary_path=(
            glossary_slot.get("override_glossary_path") or override_glossary_path
        ),
        tone_profile=tone_profile,
        blocks=ir_blocks if block_map_hash is None else None,
        block_map_hash=block_map_hash,
        extractor_version=extractor_version,
        layout_mode=layout_mode_slot.get("value"),
    )
    cache_comparison: Optional[dict[str, Any]] = None
    if candidate_db_for_fp is not None and candidate_db_for_fp.exists():
        existing_db_state = inspect_existing_db_state(
            candidate_db_for_fp,
            manifest_data=existing_manifest_data,
            doc_id=effective_doc_id,
        )
        cache_comparison = compare_cache_fingerprints(
            current_fingerprint, existing_db_state
        )

    collision_slot = resolve_collision_slot(
        collision,
        output_path=output_slot.get("output_path"),
        db_path=str(db_path) if db_path else None,
        workspace_dir=workspace_dir,
        doc_id=effective_doc_id,
        source_path=resolved_src or None,
        source_sha256=source_sha256 or None,
        cache_action=cache_action,
        cache_comparison=cache_comparison,
        archive_dir=archive_dir_path,
    )

    slots: dict[str, dict[str, Any]] = {
        "source_path": source_slot,
        "output_path": output_slot,
        "pdf_mode": pdf_mode_slot,
        "scope": scope_slot,
        "collision": collision_slot,
        "glossary_path": glossary_slot,
        "tone": tone_slot,
        "layout_mode": layout_mode_slot,
    }

    slot_errors: list[dict[str, Any]] = []
    for slot_name, slot_data in slots.items():
        if slot_data.get("status") not in {"resolved", "not_applicable"}:
            slot_errors.append(
                {
                    "slot": slot_name,
                    "status": slot_data.get("status"),
                    "error": slot_data.get("error"),
                    "message": slot_data.get("message"),
                }
            )

    warnings: list[str] = list(pdf_mode_slot.get("warnings") or [])
    if isinstance(glossary_slot.get("warning"), dict):
        warnings.append(str(glossary_slot["warning"].get("message") or ""))
    if collision_slot.get("ask_back_recommended"):
        warnings.append(
            "Existing progress DB reflects a completed export/QA run. "
            "Ask user to confirm `--cache-action continue` (exact fingerprint match only), "
            "`archive-and-fresh` (.mmxlate/archive/), or `reset`."
        )

    clarifications: list[dict[str, Any]] = []

    if source_slot.get("status") != "resolved":
        clarifications.append(
            {
                "id": "source_path",
                "reason": source_slot.get("error") or "invalid_source",
                "question": source_slot.get("message"),
                "candidates": source_slot.get("candidates") or [],
            }
        )

    clean_fmt = output_slot.get("output_format") or (output_format or "pdf")
    proposed_output = output_slot.get("output_path") or (
        (output_slot.get("proposed_default") or {}).get("output_path")
        or _default_output_path(
            resolved_src,
            mode=("chapter" if eff_mode == "chapter" else "full-book"),
            chapter=chapter,
            output_format=clean_fmt,
        )
    )
    if output_slot.get("status") != "resolved":
        clarifications.append(
            {
                "id": "output_target",
                "reason": output_slot.get("error") or "missing_output_path_or_format",
                "question": output_slot.get("message")
                or (
                    f"Where should the translated Burmese output be saved (format `{clean_fmt.upper()}`)? "
                    f"Proposed default: `{proposed_output}`."
                ),
                "proposed_default": {
                    "output_format": clean_fmt,
                    "output_path": proposed_output,
                },
            }
        )
    elif not output_format and not output_slot.get("not_required"):
        # Preserves backwards-compatible prompt when output_format was inferred rather than explicit.
        pass

    if pdf_mode_slot.get("status") not in {"resolved", "not_applicable"}:
        clarifications.append(
            {
                "id": "pdf_mode",
                "reason": pdf_mode_slot.get("error") or "invalid_pdf_mode",
                "question": pdf_mode_slot.get("message"),
                "choices": list(SUPPORTED_PDF_MODES),
            }
        )

    if tone_slot.get("status") != "resolved":
        clarifications.append(
            {
                "id": "tone_confirmation",
                "reason": tone_slot.get("error") or "tone_confirmation_required",
                "question": (
                    f"Auto-detected document type: `{detected.doc_type}` "
                    f"(confidence={detected.confidence:.2f}; signals={list(detected.signals) or ['none']}). "
                    f"Suggested tone (not locked): `{tone_profile.preset_id}` ({tone_profile.display_name}, "
                    f"mixed_register={tone_profile.mixed_register}). "
                    "Would you like to keep this suggestion, pick another preset, or pass a custom `--tone` "
                    "(e.g., light self-study Burmese)?"
                ),
                "proposed_default": {
                    "doc_type": detected.doc_type,
                    "tone": tone_profile.preset_id,
                    "register": tone_profile.register,
                    "mixed_register": tone_profile.mixed_register,
                    "suggested_only": True,
                },
                "choices": list_tone_presets(),
            }
        )

    if scope_slot.get("status") != "resolved":
        err_code = scope_slot.get("error") or "invalid_scope"
        if err_code == "multi_chapter_scope_unspecified":
            clarifications.append(
                {
                    "id": "chapter_scope",
                    "reason": err_code,
                    "question": (
                        f"This document has {chapter_count} chapters. Do you want to translate the Full Book (`--mode full-book`) "
                        "or a specific Chapter (`--mode chapter --chapter <selector>`)?"
                    ),
                    "proposed_default": {"mode": "full-book", "chapters_total": chapter_count},
                    "chapters": scope_slot.get("chapters") or [],
                }
            )
        elif err_code.startswith("chapter_"):
            clarifications.append(
                {
                    "id": "chapter_selector",
                    "reason": err_code,
                    "question": scope_slot.get("message")
                    or f"Chapter selector `{chapter}` did not uniquely match a chapter. Please pick a specific chapter:",
                    "candidates": scope_slot.get("candidates") or [],
                }
            )
        else:
            clarifications.append(
                {
                    "id": "scope_conflict",
                    "reason": err_code,
                    "question": scope_slot.get("message"),
                }
            )

    if collision_slot.get("status") != "resolved":
        col_err = collision_slot.get("error") or "collision_policy_required"
        if col_err in {
            "cache_fingerprint_mismatch",
            "cache_continue_requires_exact_fingerprint_match",
            "invalid_cache_action",
        }:
            fp_info = collision_slot.get("cache_fingerprint") or {}
            clarifications.append(
                {
                    "id": "cache_action",
                    "reason": col_err,
                    "question": collision_slot.get("message"),
                    "mismatched_fields": list(fp_info.get("mismatched_fields") or []),
                    "diffs": dict(fp_info.get("diffs") or {}),
                    "post_export_or_qa": bool(collision_slot.get("post_export_or_qa", False)),
                    "choices": list(collision_slot.get("choices") or ["archive-and-fresh", "reset"]),
                }
            )
        else:
            clarifications.append(
                {
                    "id": "collision_policy",
                    "reason": col_err,
                    "question": collision_slot.get("message"),
                    "targets": collision_slot.get("collision_targets") or [],
                    "choices": list(SUPPORTED_COLLISION_POLICIES),
                }
            )

    if glossary_slot.get("status") != "resolved":
        clarifications.append(
            {
                "id": "glossary_path",
                "reason": glossary_slot.get("error") or "glossary_not_found",
                "question": glossary_slot.get("message"),
            }
        )

    if layout_mode_slot.get("status") not in {"resolved", "not_applicable"}:
        clarifications.append(
            {
                "id": "layout_mode_confirmation",
                "reason": layout_mode_slot.get("error") or "layout_mode_confirmation_required",
                "question": layout_mode_slot.get("message"),
                "proposed_default": {
                    "layout_mode": layout_mode_slot.get("suggested_default", "preserve-slide"),
                    "suggested_only": True,
                },
                "choices": list(SUPPORTED_LAYOUT_MODES),
                "slide_detection": layout_mode_slot.get("slide_detection") or {},
            }
        )

    slots_ready = len(slot_errors) == 0
    resolved_db_path = collision_slot.get("db_path")
    plan: dict[str, Any] = {
        "ready": len(clarifications) == 0 and slots_ready,
        "slots_ready": slots_ready,
        "gate_status": "awaiting_confirmation" if slots_ready else "slots_incomplete",
        "exit_code": EXIT_AWAITING_CONFIRMATION if slots_ready else EXIT_SLOTS_INCOMPLETE,
        "doc_id": effective_doc_id,
        "db_path": resolved_db_path,
        "source_path": resolved_src,
        "source_format": source_format,
        "title": report.get("title") or (getattr(ir, "title", None) if ir else None),
        "chapters_total": chapter_count,
        "notes_mode": notes_mode,
        "detected_document_type": detected.to_dict(),
        "resolved_tone": tone_profile.to_dict(),
        "slide_detection": layout_mode_slot.get("slide_detection") or {},
        "cache_fingerprint": cache_comparison or {
            "has_existing_state": False,
            "exact_match": False,
            "mismatched_fields": [],
            "diffs": {},
            "current": current_fingerprint,
            "stored": {},
            "post_export_or_qa": False,
            "lifecycle_state": "none",
        },
        "slots": slots,
        "slot_errors": slot_errors,
        "warnings": warnings,
        "proposed_defaults": {
            "mode": "chapter" if eff_mode == "chapter" else "full-book",
            "chapter": chapter,
            "scope": scope_slot.get("value"),
            "output_format": clean_fmt,
            "output_path": proposed_output,
            "pdf_mode": pdf_mode_slot.get("value"),
            "collision": collision_slot.get("value"),
            "cache_action": collision_slot.get("cache_action"),
            "layout_mode": layout_mode_slot.get("value"),
            "glossary_path": glossary_slot.get("value"),
            "tone": tone_profile.preset_id,
            "notes_mode": notes_mode,
        },
        "clarifications": clarifications,
    }
    plan_hash_full = compute_plan_hash(plan)
    plan["plan_hash_full"] = plan_hash_full
    plan["plan_hash"] = plan_hash_full[:16]
    return plan


def resolve_manifest_path(
    *,
    workspace: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
    repo_root: Optional[str | Path] = None,
) -> Path:
    """Resolve `.mmxlate/manifest.json` path consistently across CLIs."""
    if manifest_path:
        return Path(manifest_path).expanduser().resolve()
    if workspace:
        ws = Path(workspace).expanduser().resolve()
        base = ws.parent if ws.name == "workspace" else ws
        return base / ".mmxlate" / "manifest.json"
    root = Path(repo_root).expanduser().resolve() if repo_root else Path.cwd().resolve()
    return root / ".mmxlate" / "manifest.json"


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load `.mmxlate/manifest.json`, returning an empty skeleton if missing."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.exists():
        return {"schema_version": "1.0", "latest_run_id": None, "runs": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"schema_version": "1.0", "latest_run_id": None, "runs": {}}
    data.setdefault("schema_version", "1.0")
    data.setdefault("runs", {})
    return data


def save_manifest_run(
    manifest_path: str | Path,
    *,
    plan: Mapping[str, Any],
    status: str,
    run_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
    doc_id: Optional[str] = None,
    confirmed: bool = False,
    confirmed_by: Optional[str] = None,
    output_sha256: Optional[str] = None,
    fingerprint: Optional[Mapping[str, Any]] = None,
    lifecycle_state: Optional[str] = None,
    archive_record: Optional[Mapping[str, Any]] = None,
) -> tuple[Path, str]:
    """Atomically persist a run record (slots, plan_hash, fingerprint, archive log) to `.mmxlate/manifest.json`."""
    target = Path(manifest_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(target)
    runs = manifest.setdefault("runs", {})

    effective_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    existing = dict(runs.get(effective_run_id) or {})

    eff_doc_id = doc_id or plan.get("doc_id") or existing.get("doc_id")
    eff_db_path = str(db_path) if db_path else (plan.get("db_path") or existing.get("db_path"))
    col_slot = (plan.get("slots") or {}).get("collision") or {}
    layout_slot = (plan.get("slots") or {}).get("layout_mode") or {}
    plan_fp_cur = (plan.get("cache_fingerprint") or {}).get("current")
    eff_run_fp = dict(fingerprint) if fingerprint is not None else (
        dict(plan_fp_cur) if isinstance(plan_fp_cur, Mapping) else existing.get("fingerprint")
    )

    record = {
        "run_id": effective_run_id,
        "created_at": existing.get("created_at") or now,
        "updated_at": now,
        "status": status,
        "confirmed": bool(confirmed or existing.get("confirmed", False)),
        "confirmed_by": confirmed_by or existing.get("confirmed_by"),
        "plan_hash": plan.get("plan_hash"),
        "plan_hash_full": plan.get("plan_hash_full"),
        "doc_id": eff_doc_id,
        "db_path": eff_db_path,
        "source_path": plan.get("source_path"),
        "default_output_dir": str(get_default_output_dir()),
        "proposed_defaults": plan.get("proposed_defaults"),
        "slots": plan.get("slots"),
        "slots_ready": bool(plan.get("slots_ready")),
        "slot_errors": list(plan.get("slot_errors") or []),
        "warnings": list(plan.get("warnings") or []),
        "resolved_tone": plan.get("resolved_tone"),
        "layout_mode": layout_slot.get("value") or existing.get("layout_mode"),
        "cache_action": col_slot.get("cache_action") or existing.get("cache_action"),
        "fingerprint": eff_run_fp,
        "output_sha256": output_sha256 or existing.get("output_sha256"),
        "archived_db": (
            str(archive_record.get("archived_db_path"))
            if isinstance(archive_record, Mapping) and archive_record.get("archived_db_path")
            else existing.get("archived_db")
        ),
    }
    runs[effective_run_id] = record

    if fingerprint is not None and eff_doc_id:
        db_fps = manifest.setdefault("db_fingerprints", {})
        prev_fp = dict(db_fps.get(eff_doc_id) or {})
        eff_out_sha = output_sha256 or prev_fp.get("output_sha256")
        db_fps[eff_doc_id] = {
            "doc_id": eff_doc_id,
            "db_path": eff_db_path or prev_fp.get("db_path"),
            "source_sha256": fingerprint.get("source_sha256"),
            "extractor_version": fingerprint.get("extractor_version"),
            "glossary_hash": fingerprint.get("glossary_hash"),
            "tone_profile": fingerprint.get("tone_profile") or {},
            "block_map_hash": fingerprint.get("block_map_hash"),
            "layout_mode": fingerprint.get("layout_mode"),
            "lifecycle_state": lifecycle_state or status,
            "output_sha256": eff_out_sha,
            "validation_status": (
                status
                if status in {"passed", "warning", "failed", "typst_exported"}
                else prev_fp.get("validation_status")
            ),
            "updated_at": now,
        }

    if isinstance(archive_record, Mapping) and archive_record.get("archived_db_path"):
        archives = manifest.setdefault("archives", [])
        archives.append(dict(archive_record))

    manifest["latest_run_id"] = effective_run_id
    manifest["updated_at"] = now

    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target, effective_run_id


def verify_plan_confirmation(
    plan: Mapping[str, Any],
    *,
    confirm_plan: Optional[str] = None,
    auto_confirm: bool = False,
) -> dict[str, Any]:
    """Verify HITL confirmation (`--confirm-plan <hash>` or `--yes`) before side-effects."""
    if not plan.get("slots_ready"):
        return {
            "authorized": False,
            "exit_code": EXIT_SLOTS_INCOMPLETE,
            "reason": "slots_incomplete",
            "confirmed_by": None,
        }

    expected_full = str(plan.get("plan_hash_full") or "").lower()
    expected_short = str(plan.get("plan_hash") or expected_full[:16]).lower()
    if confirm_plan:
        candidate = confirm_plan.strip().lower()
        if (
            len(candidate) >= 12
            and re.fullmatch(r"[0-9a-f]+", candidate) is not None
            and expected_full.startswith(candidate)
        ):
            return {
                "authorized": True,
                "exit_code": EXIT_OK,
                "reason": "confirm_plan_matched",
                "confirmed_by": f"confirm_plan:{candidate}",
            }
        return {
            "authorized": False,
            "exit_code": EXIT_PLAN_HASH_MISMATCH,
            "reason": "plan_hash_mismatch",
            "expected_plan_hash": expected_short,
            "received_plan_hash": confirm_plan,
            "confirmed_by": None,
        }

    if auto_confirm:
        return {
            "authorized": True,
            "exit_code": EXIT_OK,
            "reason": "auto_confirm_yes",
            "confirmed_by": "flag:--yes",
        }

    return {
        "authorized": False,
        "exit_code": EXIT_AWAITING_CONFIRMATION,
        "reason": "awaiting_hitl_confirmation",
        "expected_plan_hash": expected_short,
        "confirmed_by": None,
    }


def format_intake_prompt(plan: Mapping[str, Any]) -> str:
    """Format a concise, grouped clarification & 6-slot dry-run summary."""
    lines = [
        "=" * 68,
        f"Pre-Flight Intake Plan: {plan.get('title') or plan.get('source_path') or 'Document'}",
        "=" * 68,
        f"Gate status:           {plan.get('gate_status', 'slots_incomplete')} (plan_hash={plan.get('plan_hash')})",
        f"Slots ready:           {'Yes' if plan.get('slots_ready') else 'No'}",
        f"Ready without prompts: {'Yes' if plan.get('ready') else 'No'}",
    ]
    if plan.get("db_path"):
        lines.append(f"Progress DB:           {plan.get('db_path')}")
    fp_info = plan.get("cache_fingerprint") or {}
    if fp_info.get("has_existing_state"):
        fp_status = "exact match" if fp_info.get("exact_match") else f"MISMATCH ({', '.join(fp_info.get('mismatched_fields') or [])})"
        lines.append(
            f"Cache fingerprint:     {fp_status} "
            f"[lifecycle={fp_info.get('lifecycle_state', 'unknown')}, post_export_or_qa={fp_info.get('post_export_or_qa', False)}]"
        )

    det = plan.get("detected_document_type") or {}
    tone = plan.get("resolved_tone") or {}
    defaults = plan.get("proposed_defaults") or {}
    lines.append(f"Detected doc type:     {det.get('doc_type', 'default')} (conf={det.get('confidence', 0.0):.2f})")
    lines.append(
        f"Selected tone:         {tone.get('preset_id', 'default')} "
        f"[source={tone.get('source', 'default')}, mixed_register={tone.get('mixed_register')}]"
    )
    if defaults.get("output_path"):
        lines.append(
            f'Default output:        "{defaults.get("output_path")}" '
            f"({defaults.get('output_format', 'pdf')}, notes={defaults.get('notes_mode', 'appendix')})"
        )

    slots = plan.get("slots") or {}
    if slots:
        lines.append("\nPre-Flight Slot Validation:")
        for key in ("source_path", "output_path", "pdf_mode", "scope", "collision", "layout_mode", "glossary_path", "tone"):
            slot = slots.get(key) or {}
            lines.append(f"  - {key:<14}: [{slot.get('status', 'unknown')}] {slot.get('message') or slot.get('value')}")

    warnings = list(plan.get("warnings") or [])
    if warnings:
        lines.append("\nWarnings:")
        for w in warnings:
            lines.append(f"  ! {w}")

    clarifications = list(plan.get("clarifications") or [])
    if clarifications:
        lines.append("\nGrouped Questions Before Starting:")
        for idx, q in enumerate(clarifications, start=1):
            lines.append(f"  {idx}. {q.get('question')}")
    elif plan.get("slots_ready") and plan.get("plan_hash"):
        lines.append(f"\nConfirm & execute with: --confirm-plan {plan.get('plan_hash')}")

    return "\n".join(lines)

"""CLI/intake-level cache fingerprint guard and archive-first progress DB lifecycle.

Inspects existing SQLite progress DBs strictly read-only (never modifying
`StateStore` schemas, triggers, or DB files during intake) and compares a 5-part
canonical fingerprint against `.mmxlate/manifest.json` sidecar metadata and
live DB contents:
  1. `source_sha256`
  2. `extractor_version`
  3. `glossary_hash`
  4. `tone_profile`
  5. `block_map_hash`

Provides archive-first lifecycle helpers (`archive_progress_db`,
`reset_progress_db`) storing timestamped, hash-suffixed DB snapshots and
sidecar JSON metadata inside `.mmxlate/archive/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from engine.glossary import GlossaryManager
from engine.ir import compute_sha256, compute_source_text_sha256

SUPPORTED_CACHE_ACTIONS: tuple[str, ...] = ("continue", "archive-and-fresh", "reset")

FINGERPRINT_FIELDS: tuple[str, ...] = (
    "source_sha256",
    "extractor_version",
    "glossary_hash",
    "tone_profile",
    "block_map_hash",
    "layout_mode",
)

_EPUB_PARSER_VERSION = "1.0.0"
_DOCX_PARSER_VERSION = "1.0.0"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _norm_path_key(path_value: str | Path | None) -> str:
    if not path_value:
        return ""
    try:
        resolved = str(Path(path_value).expanduser().resolve())
    except OSError:
        resolved = str(path_value)
    return os.path.normcase(resolved.replace("\\", "/"))


def get_current_extractor_version(source_format: Optional[str] = None) -> str:
    """Return canonical '<format>:<version>' string for the active parser."""
    fmt = (source_format or "unknown").strip().lower()
    if fmt == "pdf":
        from parsers.pdf import PDF_PARSER_VERSION

        return f"pdf:{PDF_PARSER_VERSION}"
    if fmt == "epub":
        return f"epub:{_EPUB_PARSER_VERSION}"
    if fmt == "docx":
        return f"docx:{_DOCX_PARSER_VERSION}"
    return f"{fmt or 'unknown'}:1.0.0"


def normalize_extractor_version(
    raw_version: Optional[str],
    source_format: Optional[str] = None,
) -> Optional[str]:
    """Normalize raw parser_version strings (e.g. '1.3.0' -> 'pdf:1.3.0')."""
    if raw_version is None:
        return None
    text = str(raw_version).strip()
    if not text:
        return None
    if ":" in text:
        return text
    fmt = (source_format or "unknown").strip().lower() or "unknown"
    return f"{fmt}:{text}"


def normalize_tone_fingerprint(tone_profile: Any) -> dict[str, Any]:
    """Normalize ToneProfile or dict into canonical fingerprint keys."""
    if tone_profile is None:
        return {}
    if isinstance(tone_profile, str):
        stripped = tone_profile.strip()
        if not stripped:
            return {}
        try:
            tone_profile = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
    if hasattr(tone_profile, "to_dict") and callable(tone_profile.to_dict):
        data = tone_profile.to_dict()
    elif isinstance(tone_profile, Mapping):
        data = dict(tone_profile)
    else:
        return {}
    if not data:
        return {}
    preset_id = str(data.get("preset_id") or "").strip()
    register = str(data.get("register") or "").strip()
    if not (preset_id or register):
        return {}
    return {
        "preset_id": preset_id,
        "register": register,
        "mixed_register": bool(data.get("mixed_register", False)),
    }


def compute_glossary_fingerprint(
    glossary_path: Optional[str | Path],
    override_glossary_path: Optional[str | Path] = None,
) -> Optional[str]:
    """Compute canonical merged glossary SHA-256 without raising on missing paths."""
    if not glossary_path:
        return None
    base_p = Path(glossary_path).expanduser()
    if not base_p.exists() or not base_p.is_file():
        return None
    ov_p: Optional[Path] = None
    if override_glossary_path:
        candidate = Path(override_glossary_path).expanduser()
        if not candidate.exists() or not candidate.is_file():
            return None
        ov_p = candidate
    try:
        mgr = GlossaryManager.load(base_path=base_p, override_path=ov_p)
        return str(mgr.glossary_sha256 or "") or None
    except Exception:
        return None


def compute_block_map_hash(blocks: Sequence[Any]) -> str:
    """Compute deterministic SHA-256 over block ordering, chapter layout, and text digests."""
    if not blocks:
        return ""
    canonical_rows: list[list[Any]] = []
    for blk in blocks:
        if isinstance(blk, Mapping):
            order_idx = int(blk.get("order_index", 0) or 0)
            block_id = str(blk.get("block_id") or "")
            chapter_id = str(blk.get("chapter_id") or "")
            block_type = str(blk.get("block_type") or "")
            source_page = blk.get("source_page")
            text_hash = str(blk.get("source_text_sha256") or "")
            if not text_hash:
                text_hash = compute_source_text_sha256(str(blk.get("source_text") or ""))
        else:
            order_idx = int(getattr(blk, "order_index", 0) or 0)
            block_id = str(getattr(blk, "block_id", "") or "")
            chapter_id = str(getattr(blk, "chapter_id", "") or "")
            block_type = str(getattr(blk, "block_type", "") or "")
            source_page = getattr(blk, "source_page", None)
            text_hash = str(getattr(blk, "source_text_sha256", "") or "")
            if not text_hash:
                text_hash = compute_source_text_sha256(str(getattr(blk, "source_text", "") or ""))
        canonical_rows.append(
            [
                order_idx,
                block_id,
                chapter_id,
                block_type,
                int(source_page) if source_page is not None else None,
                text_hash,
            ]
        )
    canonical_rows.sort(key=lambda item: (item[0], item[1]))
    payload = json.dumps(canonical_rows, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_current_fingerprint(
    *,
    source_sha256: Optional[str] = None,
    source_format: Optional[str] = None,
    glossary_path: Optional[str | Path] = None,
    override_glossary_path: Optional[str | Path] = None,
    glossary_hash: Optional[str] = None,
    tone_profile: Any = None,
    blocks: Optional[Sequence[Any]] = None,
    block_map_hash: Optional[str] = None,
    extractor_version: Optional[str] = None,
    layout_mode: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble the canonical fingerprint dictionary for a planned/active run."""
    eff_extractor = (
        normalize_extractor_version(extractor_version, source_format)
        if extractor_version
        else (get_current_extractor_version(source_format) if source_format else None)
    )
    eff_glossary = glossary_hash or compute_glossary_fingerprint(
        glossary_path, override_glossary_path
    )
    eff_block_map = (
        compute_block_map_hash(blocks)
        if blocks is not None
        else (str(block_map_hash or "") or None)
    )
    clean_layout = str(layout_mode).strip().lower() if layout_mode else None
    return {
        "source_sha256": str(source_sha256 or "") or None,
        "extractor_version": eff_extractor,
        "glossary_hash": eff_glossary,
        "tone_profile": normalize_tone_fingerprint(tone_profile),
        "block_map_hash": eff_block_map,
        "layout_mode": clean_layout or None,
    }


def _find_manifest_sidecar(
    manifest_data: Optional[Mapping[str, Any]],
    *,
    doc_id: Optional[str],
    db_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract matching sidecar `db_fingerprints` entry and latest run metadata from manifest."""
    if not isinstance(manifest_data, Mapping):
        return {}, {}

    norm_target_db = _norm_path_key(db_path)
    sidecar_fp: dict[str, Any] = {}
    db_fps = manifest_data.get("db_fingerprints")
    if isinstance(db_fps, Mapping):
        if doc_id and isinstance(db_fps.get(doc_id), Mapping):
            sidecar_fp = dict(db_fps[doc_id])
        else:
            for rec in db_fps.values():
                if isinstance(rec, Mapping) and _norm_path_key(rec.get("db_path")) == norm_target_db:
                    sidecar_fp = dict(rec)
                    break

    latest_run: dict[str, Any] = {}
    runs = manifest_data.get("runs")
    if isinstance(runs, Mapping):
        for rec in runs.values():
            if not isinstance(rec, Mapping):
                continue
            same_doc = bool(doc_id and rec.get("doc_id") == doc_id)
            same_db = _norm_path_key(rec.get("db_path")) == norm_target_db
            if same_doc or same_db:
                status = str(rec.get("status") or "")
                # Prefer runs that progressed beyond pre-flight dry-run
                is_exec_run = bool(
                    rec.get("confirmed")
                    or rec.get("output_sha256")
                    or isinstance(rec.get("fingerprint"), Mapping)
                    or status in {"typst_exported", "passed", "warning", "failed", "batch_exported"}
                )
                if not latest_run or is_exec_run or (
                    str(rec.get("updated_at") or "") >= str(latest_run.get("updated_at") or "")
                ):
                    latest_run = dict(rec)

    return sidecar_fp, latest_run


def inspect_existing_db_state(
    db_path: str | Path,
    *,
    manifest_data: Optional[Mapping[str, Any]] = None,
    doc_id: Optional[str] = None,
) -> dict[str, Any]:
    """Read-only inspection of an existing SQLite progress DB and sidecar manifest."""
    resolved = Path(db_path).expanduser().resolve()
    result: dict[str, Any] = {
        "db_path": str(resolved),
        "db_exists": resolved.exists() and resolved.is_file(),
        "is_valid_sqlite": False,
        "has_existing_state": False,
        "doc_id": doc_id,
        "stored_fingerprint": {
            "source_sha256": None,
            "extractor_version": None,
            "glossary_hash": None,
            "tone_profile": {},
            "block_map_hash": None,
            "layout_mode": None,
        },
        "db_block_map_hash": None,
        "sidecar_block_map_hash": None,
        "total_blocks": 0,
        "translated_blocks": 0,
        "outputs_count": 0,
        "verified_chapters": 0,
        "latest_qa_status": None,
        "lifecycle_state": "none",
        "post_export_or_qa": False,
    }
    if not result["db_exists"]:
        return result

    db_meta_fp: dict[str, Any] = {}
    detected_doc_id = doc_id

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "project_meta" in tables:
            meta_row = conn.execute("SELECT * FROM project_meta LIMIT 1").fetchone()
            if meta_row is not None:
                result["is_valid_sqlite"] = True
                meta_cols = set(meta_row.keys())
                detected_doc_id = str(meta_row["doc_id"] or detected_doc_id or "") or None
                result["doc_id"] = detected_doc_id
                src_fmt = str(meta_row["source_format"] or "").strip().lower() or None
                meta_json_raw = meta_row["metadata_json"] if "metadata_json" in meta_cols else "{}"
                try:
                    meta_json = json.loads(meta_json_raw or "{}")
                except json.JSONDecodeError:
                    meta_json = {}
                parser_ver = meta_json.get("parser_version")
                tone_raw = meta_row["tone_profile_json"] if "tone_profile_json" in meta_cols else "{}"
                db_meta_fp = {
                    "source_sha256": str(meta_row["source_sha256"] or "") or None,
                    "extractor_version": normalize_extractor_version(parser_ver, src_fmt),
                    "glossary_hash": str(
                        (meta_row["glossary_sha256"] if "glossary_sha256" in meta_cols else "") or ""
                    )
                    or None,
                    "tone_profile": normalize_tone_fingerprint(tone_raw),
                }

        if "blocks" in tables:
            blk_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(blocks)").fetchall()
            }
            hash_expr = (
                "source_text_sha256"
                if "source_text_sha256" in blk_cols
                else "'' AS source_text_sha256"
            )
            rows = conn.execute(
                f"SELECT order_index, block_id, chapter_id, block_type, source_page, source_text, "
                f"{hash_expr}, translation_status FROM blocks ORDER BY order_index, block_id"
            ).fetchall()
            result["total_blocks"] = len(rows)
            result["translated_blocks"] = sum(
                1 for r in rows if str(r["translation_status"] or "") == "translated"
            )
            if rows:
                blk_dicts = [dict(r) for r in rows]
                result["db_block_map_hash"] = compute_block_map_hash(blk_dicts)

        if "outputs" in tables:
            out_row = conn.execute("SELECT COUNT(*) AS cnt FROM outputs").fetchone()
            result["outputs_count"] = int(out_row["cnt"] or 0) if out_row is not None else 0

        if "chapters" in tables:
            ch_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(chapters)").fetchall()
            }
            if "validation_status" in ch_cols:
                ver_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM chapters WHERE validation_status = 'passed'"
                ).fetchone()
                result["verified_chapters"] = int(ver_row["cnt"] or 0) if ver_row is not None else 0

        if "qa_reports" in tables:
            qa_row = conn.execute(
                "SELECT status FROM qa_reports ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if qa_row is not None:
                result["latest_qa_status"] = str(qa_row["status"] or "") or None
    except sqlite3.Error:
        result["is_valid_sqlite"] = False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    sidecar_fp, latest_run = _find_manifest_sidecar(
        manifest_data, doc_id=detected_doc_id, db_path=resolved
    )
    run_fp = dict(latest_run.get("fingerprint") or {}) if isinstance(latest_run.get("fingerprint"), Mapping) else {}
    effective_sidecar = {**run_fp, **sidecar_fp}

    sidecar_src_fmt = None
    if effective_sidecar.get("extractor_version") and ":" in str(effective_sidecar["extractor_version"]):
        sidecar_src_fmt = str(effective_sidecar["extractor_version"]).split(":", 1)[0]

    sidecar_bmap = str(effective_sidecar.get("block_map_hash") or "") or None
    result["sidecar_block_map_hash"] = sidecar_bmap

    merged_tone = db_meta_fp.get("tone_profile") or normalize_tone_fingerprint(
        effective_sidecar.get("tone_profile") or latest_run.get("resolved_tone")
    )
    run_layout = (
        effective_sidecar.get("layout_mode")
        or latest_run.get("layout_mode")
        or ((latest_run.get("slots") or {}).get("layout_mode") or {}).get("value")
    )
    merged_fp = {
        "source_sha256": db_meta_fp.get("source_sha256")
        or (str(effective_sidecar.get("source_sha256") or "") or None),
        "extractor_version": db_meta_fp.get("extractor_version")
        or normalize_extractor_version(effective_sidecar.get("extractor_version"), sidecar_src_fmt),
        "glossary_hash": db_meta_fp.get("glossary_hash")
        or (str(effective_sidecar.get("glossary_hash") or "") or None),
        "tone_profile": merged_tone,
        "block_map_hash": result["db_block_map_hash"] or sidecar_bmap,
        "layout_mode": str(run_layout).strip().lower() if run_layout else None,
    }
    result["stored_fingerprint"] = merged_fp

    sidecar_lifecycle = str(
        effective_sidecar.get("lifecycle_state") or latest_run.get("status") or ""
    ).strip().lower()
    has_sidecar_output = bool(
        effective_sidecar.get("output_sha256")
        or latest_run.get("output_sha256")
        or sidecar_lifecycle in {"exported", "typst_exported", "passed", "qa_passed", "warning"}
    )
    post_export_or_qa = bool(
        result["outputs_count"] > 0
        or result["verified_chapters"] > 0
        or (result["latest_qa_status"] in {"passed", "warning"})
        or has_sidecar_output
    )
    result["post_export_or_qa"] = post_export_or_qa
    if result["latest_qa_status"] in {"passed", "warning"} or sidecar_lifecycle in {"passed", "qa_passed"}:
        result["lifecycle_state"] = "qa_passed"
    elif result["outputs_count"] > 0 or sidecar_lifecycle in {"exported", "typst_exported"}:
        result["lifecycle_state"] = "exported"
    elif result["translated_blocks"] > 0:
        result["lifecycle_state"] = "in_progress"
    elif result["is_valid_sqlite"]:
        result["lifecycle_state"] = "extracted"

    result["has_existing_state"] = bool(
        result["is_valid_sqlite"] or bool(sidecar_fp) or bool(run_fp)
    )
    return result


def compare_cache_fingerprints(
    current: Mapping[str, Any],
    existing_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare current 5-part fingerprint against existing DB + sidecar state."""
    has_state = bool(existing_state.get("has_existing_state"))
    stored = dict(existing_state.get("stored_fingerprint") or {})
    mismatched_fields: list[str] = []
    diffs: dict[str, dict[str, Any]] = {}

    if has_state:
        # 1. source_sha256
        cur_src = str(current.get("source_sha256") or "") or None
        sto_src = str(stored.get("source_sha256") or "") or None
        if cur_src and sto_src and cur_src != sto_src:
            mismatched_fields.append("source_sha256")
            diffs["source_sha256"] = {"expected": cur_src, "stored": sto_src}

        # 2. extractor_version
        cur_ext = str(current.get("extractor_version") or "") or None
        sto_ext = str(stored.get("extractor_version") or "") or None
        if cur_ext and sto_ext and cur_ext != sto_ext:
            mismatched_fields.append("extractor_version")
            diffs["extractor_version"] = {"expected": cur_ext, "stored": sto_ext}

        # 3. glossary_hash
        cur_glo = str(current.get("glossary_hash") or "") or None
        sto_glo = str(stored.get("glossary_hash") or "") or None
        if cur_glo and sto_glo and cur_glo != sto_glo:
            mismatched_fields.append("glossary_hash")
            diffs["glossary_hash"] = {"expected": cur_glo, "stored": sto_glo}

        # 4. tone_profile
        cur_tone = normalize_tone_fingerprint(current.get("tone_profile"))
        sto_tone = normalize_tone_fingerprint(stored.get("tone_profile"))
        if cur_tone and sto_tone and cur_tone != sto_tone:
            mismatched_fields.append("tone_profile")
            diffs["tone_profile"] = {"expected": cur_tone, "stored": sto_tone}

        # 5. block_map_hash (live current vs DB/stored AND sidecar vs DB drift check)
        cur_bmap = str(current.get("block_map_hash") or "") or None
        sto_bmap = str(stored.get("block_map_hash") or "") or None
        db_bmap = str(existing_state.get("db_block_map_hash") or "") or None
        sidecar_bmap = str(existing_state.get("sidecar_block_map_hash") or "") or None
        if cur_bmap and sto_bmap and cur_bmap != sto_bmap:
            mismatched_fields.append("block_map_hash")
            diffs["block_map_hash"] = {"expected": cur_bmap, "stored": sto_bmap}
        elif db_bmap and sidecar_bmap and db_bmap != sidecar_bmap:
            mismatched_fields.append("block_map_hash")
            diffs["block_map_hash"] = {
                "expected": db_bmap,
                "stored": sidecar_bmap,
                "reason": "sidecar_db_block_map_drift",
            }

        # 6. layout_mode (when stored in sidecar manifest and current explicit/resolved layout_mode differs)
        cur_layout = str(current.get("layout_mode") or "").strip().lower() or None
        sto_layout = str(stored.get("layout_mode") or "").strip().lower() or None
        if cur_layout and sto_layout and cur_layout != sto_layout:
            mismatched_fields.append("layout_mode")
            diffs["layout_mode"] = {"expected": cur_layout, "stored": sto_layout}

    return {
        "has_existing_state": has_state,
        "exact_match": bool(has_state and len(mismatched_fields) == 0),
        "mismatched_fields": mismatched_fields,
        "diffs": diffs,
        "current": dict(current),
        "stored": stored,
        "post_export_or_qa": bool(existing_state.get("post_export_or_qa", False)),
        "lifecycle_state": str(existing_state.get("lifecycle_state") or "none"),
        "translated_blocks": int(existing_state.get("translated_blocks") or 0),
        "total_blocks": int(existing_state.get("total_blocks") or 0),
    }


def _cleanup_db_sidecars(db_path: Path) -> list[str]:
    removed: list[str] = []
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()
            removed.append(str(candidate))
    return removed


def archive_progress_db(
    db_path: str | Path,
    *,
    archive_dir: str | Path,
    doc_id: Optional[str] = None,
    fingerprint: Optional[Mapping[str, Any]] = None,
    reason: str = "archive-and-fresh",
) -> dict[str, Any]:
    """Snapshot an existing progress DB into `.mmxlate/archive/` and remove the active copy."""
    src_db = Path(db_path).expanduser().resolve()
    if not src_db.exists() or not src_db.is_file():
        raise FileNotFoundError(f"Cannot archive missing progress DB: {src_db}")

    dest_dir = Path(archive_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    db_sha256 = compute_sha256(src_db)
    short_hash = db_sha256[:12]
    raw_doc_id = (doc_id or src_db.stem or "doc").strip()
    safe_doc_id = _SAFE_NAME_RE.sub("_", raw_doc_id).strip("._") or "doc"

    archive_name = f"{safe_doc_id}_{timestamp}_{short_hash}.db"
    archived_db = dest_dir / archive_name
    counter = 1
    while archived_db.exists():
        archived_db = dest_dir / f"{safe_doc_id}_{timestamp}_{short_hash}_{counter}.db"
        counter += 1

    src_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    copied_via_sqlite = False
    try:
        src_conn = sqlite3.connect(str(src_db), timeout=10.0)
        # Verify valid SQLite header before backup so stub/non-SQLite files fall back cleanly
        src_conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        dst_conn = sqlite3.connect(str(archived_db), timeout=10.0)
        src_conn.backup(dst_conn)
        dst_conn.commit()
        copied_via_sqlite = True
    except sqlite3.Error:
        copied_via_sqlite = False
    finally:
        if dst_conn is not None:
            try:
                dst_conn.close()
            except Exception:
                pass
        if src_conn is not None:
            try:
                src_conn.close()
            except Exception:
                pass

    if not copied_via_sqlite:
        shutil.copy2(src_db, archived_db)

    archived_sha256 = compute_sha256(archived_db)
    removed_paths = _cleanup_db_sidecars(src_db)

    meta_path = archived_db.with_suffix(".json")
    archive_record = {
        "doc_id": raw_doc_id,
        "original_db_path": str(src_db),
        "archived_db_path": str(archived_db),
        "metadata_path": str(meta_path),
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "source_db_sha256": db_sha256,
        "archived_db_sha256": archived_sha256,
        "reason": reason,
        "fingerprint": dict(fingerprint or {}),
        "removed_paths": removed_paths,
    }
    meta_path.write_text(
        json.dumps(archive_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return archive_record


def reset_progress_db(db_path: str | Path) -> dict[str, Any]:
    """Remove an existing progress DB (and WAL/SHM sidecars) without archiving."""
    src_db = Path(db_path).expanduser().resolve()
    removed = _cleanup_db_sidecars(src_db) if src_db.parent.exists() else []
    return {"db_path": str(src_db), "removed_paths": removed}

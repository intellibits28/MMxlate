"""Resumable, context-aware document translation orchestrator (Phase 2).

Coordinates:
- STYLE.md mandatory loading & SHA-256 verification (`ContextManager`)
- Project glossary loading, canonical `glossary_sha256`, chunk matching &
  unresolved term tracking (`GlossaryManager`, `UnresolvedTermsTracker`)
- Pre-translation style & selective glossary diff invalidation via `StateStore`
- Chapter selector resolution (ID, number, or title) with structured ambiguity errors
- Sequential chapter-by-chapter execution with verified chapter cache reuse
  (0 model calls on verified, un-invalidated chapters)
- Atomic per-chunk SQLite commits via `store.transaction()` recording per-block
  `(style_sha256, glossary_sha256, config_hash)`
- Failure tracking via `store.record_block_failure()` (`retry_count`, `last_error`)
  and safe `--retry-failed` / `--max-chunks` resumability
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from engine.context_manager import (
    DEFAULT_STYLE_PATH,
    ContextManager,
    ProtectedBlock,
    detect_garbled_myanmar,
    detect_untranslated_english_segment,
    detect_zawgyi,
    restore_spans,
)
from engine.glossary import GlossaryManager, UnresolvedTermsTracker
from engine.ir import StateStore, compute_source_text_sha256
from exporters.pdf_exporter import normalize_citation_punctuation, sanitize_prose_backticks
from qa.completeness import normalize_myanmar_unicode_canonical
from engine.model_adapter import (
    AgyCliAdapter,
    BatchHandoffAdapter,
    ClaudeCliAdapter,
    CodexCliAdapter,
    GeminiCliAdapter,
    GenericCliAdapter,
    ModelAdapter,
    ModelAdapterError,
    OpenAICompatibleAdapter,
    validate_chunk_response,
)
from engine.notes import (
    load_note_overrides,
    save_translation_notes_report,
    validate_and_normalize_model_notes,
)
from engine.tone import (
    compute_tone_config_hash,
    detect_document_type,
    resolve_tone_profile,
)
from processors.chunking import (
    TranslationChunk,
    build_chunks,
    classify_block,
    refresh_chunk_context,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

_MM_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_SIG_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{2,})(?![A-Za-z0-9_])")
_TOKEN_STRIP_RE = re.compile(r"\[\[(?:I?MATH|CODE)_\d{3,}\]\]|https?://\S+")


def _detect_dropped_significant_numbers(source_text: str, translated_text: str) -> Optional[str]:
    """Conservative numeric-parity retry check: flag only when >=2 multi-digit/decimal numbers vanish."""
    if not source_text or not translated_text:
        return None
    src_clean = _TOKEN_STRIP_RE.sub(" ", source_text)
    tr_clean = _TOKEN_STRIP_RE.sub(" ", translated_text).translate(_MM_DIGIT_TRANS)
    src_nums = [m.group(1).replace(",", "") for m in _SIG_NUM_RE.finditer(src_clean)]
    if len(src_nums) < 2:
        return None
    tr_set = {m.group(1).replace(",", "") for m in _SIG_NUM_RE.finditer(tr_clean)}
    missing = [n for n in src_nums if n not in tr_set]
    if len(missing) >= 2:
        return f"Dropped {len(missing)} significant numbers from source: {missing[:5]}"
    return None


class ChapterSelectionError(ValueError):
    """Raised when a chapter selector is ambiguous or does not match any chapter."""

    def __init__(self, resolution: dict[str, Any]) -> None:
        self.resolution = dict(resolution)
        status = self.resolution.get("status", "invalid")
        selector = self.resolution.get("selector", "")
        reason = self.resolution.get("reason")
        if status == "ambiguous":
            candidates = self.resolution.get("candidates", [])
            cand_desc = ", ".join(
                f"{c.get('chapter_id')} ({c.get('title')})" for c in candidates
            )
            msg = reason or f"Ambiguous chapter selector {selector!r}; candidates: {cand_desc}"
        elif status == "not_found":
            avail = self.resolution.get("available", [])
            avail_desc = ", ".join(
                f"{c.get('chapter_id')} ({c.get('title')})" for c in avail
            )
            msg = f"Chapter selector {selector!r} not found. Available chapters: {avail_desc}"
        else:
            msg = reason or f"Invalid chapter selector: {selector!r}"
        super().__init__(msg)


def compute_config_hash(
    register: str,
    model: Optional[str] = None,
    tone_profile: Any = None,
) -> str:
    """Compute a deterministic hash for translation-affecting config settings."""
    cfg_hash, _ = compute_tone_config_hash(register, model, tone_profile)
    return cfg_hash


@dataclass
class TranslationConfig:
    """Configuration for a document translation run."""

    db_path: Path
    style_path: Path = DEFAULT_STYLE_PATH
    glossary_path: Path = field(default_factory=lambda: REPO_ROOT / "config" / "glossary.json")
    override_glossary_path: Optional[Path] = None
    schema_path: Path = field(
        default_factory=lambda: REPO_ROOT / "schemas" / "translation_chunk_response.json"
    )
    reports_dir: Path = field(default_factory=lambda: REPO_ROOT / "workspace" / "reports")
    mode: str = "full-book"  # chapter | full-book
    adapter_name: str = "agy"  # agy | claude | codex | gemini | cli | openai | batch-export | batch-import
    cli_cmd: Optional[str] = None
    model: Optional[str] = None
    effort: Optional[str] = None
    chapter_id: Optional[str] = None  # Accepts chapter_id, number, or chapter title selector
    force: bool = False
    retry_failed: bool = False
    max_chunks: Optional[int] = None
    max_chars_per_chunk: int = 3500
    max_blocks_per_chunk: int = 12
    context_window: int = 2
    max_chunk_attempts: int = 2
    register: str = "Clear, informative, natural Burmese"
    tone: Optional[str] = None
    doc_type: Optional[str] = None
    mixed_register: Optional[bool] = None
    compact_prompt: bool = False
    notes_overrides_path: Optional[Path] = None
    deduplicate_blocks: bool = True
    batch_file: Optional[Path] = None
    timeout_seconds: int = 180
    config_hash: Optional[str] = None


@dataclass
class TranslationSummary:
    """Structured result summary for a translation run."""

    doc_id: str
    mode: str
    adapter: str
    style_sha256: str
    glossary_sha256: str
    glossary_version: str
    config_hash: str = ""
    tone_profile: dict[str, Any] = field(default_factory=dict)
    chapters_requested: list[str] = field(default_factory=list)
    chapters_reused: list[str] = field(default_factory=list)
    chapter_reuse_reasons: dict[str, str] = field(default_factory=dict)
    total_blocks_in_scope: int = 0
    cache_hit_blocks: int = 0
    deduped_blocks: int = 0
    already_translated: int = 0
    style_invalidated: int = 0
    glossary_invalidated: int = 0
    config_invalidated: int = 0
    invalidated_blocks: int = 0
    changed_terms: list[str] = field(default_factory=list)
    affected_chapters: list[str] = field(default_factory=list)
    newly_translated: int = 0
    ocr_blocks_translated: int = 0
    manual_review_blocks: int = 0
    skipped_blocks: int = 0
    failed_blocks: int = 0
    needs_review_blocks: int = 0
    model_calls: int = 0
    retries_performed: int = 0
    interrupted: bool = False
    chunks_planned: int = 0
    chunks_processed: int = 0
    chunks_failed: int = 0
    unresolved_terms_count: int = 0
    unresolved_terms_path: Optional[str] = None
    translation_notes_count: int = 0
    translation_notes_path: Optional[str] = None
    batch_export_path: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    chapter_statuses: dict[str, str] = field(default_factory=dict)
    per_chapter_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "mode": self.mode,
            "adapter": self.adapter,
            "style_sha256": self.style_sha256,
            "glossary_sha256": self.glossary_sha256,
            "glossary_version": self.glossary_version,
            "config_hash": self.config_hash,
            "tone_profile": self.tone_profile,
            "chapters_requested": self.chapters_requested,
            "chapters_reused": self.chapters_reused,
            "chapter_reuse_reasons": self.chapter_reuse_reasons,
            "total_blocks_in_scope": self.total_blocks_in_scope,
            "cache_hit_blocks": self.cache_hit_blocks,
            "deduped_blocks": self.deduped_blocks,
            "already_translated": self.already_translated,
            "style_invalidated": self.style_invalidated,
            "glossary_invalidated": self.glossary_invalidated,
            "config_invalidated": self.config_invalidated,
            "invalidated_blocks": self.invalidated_blocks,
            "changed_terms": self.changed_terms,
            "affected_chapters": self.affected_chapters,
            "newly_translated": self.newly_translated,
            "ocr_blocks_translated": self.ocr_blocks_translated,
            "manual_review_blocks": self.manual_review_blocks,
            "skipped_blocks": self.skipped_blocks,
            "failed_blocks": self.failed_blocks,
            "needs_review_blocks": self.needs_review_blocks,
            "model_calls": self.model_calls,
            "retries_performed": self.retries_performed,
            "interrupted": self.interrupted,
            "chunks_planned": self.chunks_planned,
            "chunks_processed": self.chunks_processed,
            "chunks_failed": self.chunks_failed,
            "unresolved_terms_count": self.unresolved_terms_count,
            "unresolved_terms_path": self.unresolved_terms_path,
            "translation_notes_count": self.translation_notes_count,
            "translation_notes_path": self.translation_notes_path,
            "batch_export_path": self.batch_export_path,
            "warnings": self.warnings,
            "chapter_statuses": self.chapter_statuses,
            "per_chapter_metrics": self.per_chapter_metrics,
        }


class DocumentTranslator:
    """Orchestrates resumable, sequential chapter-by-chapter translation backed by SQLite."""

    def __init__(
        self,
        config: TranslationConfig,
        *,
        adapter: Optional[ModelAdapter] = None,
    ) -> None:
        self.config = config
        self._injected_adapter = adapter

    def _build_adapter(self) -> tuple[Optional[ModelAdapter], Optional[Any]]:
        if self._injected_adapter is not None:
            return self._injected_adapter, None

        name = self.config.adapter_name.strip().lower()
        if name == "agy":
            import os
            import tempfile

            isolated_tmp = tempfile.TemporaryDirectory(prefix="xlate_agy_")
            try:
                os.chmod(isolated_tmp.name, 0o700)
            except OSError:
                pass
            return (
                AgyCliAdapter(
                    model=self.config.model,
                    effort=self.config.effort,
                    timeout_seconds=self.config.timeout_seconds,
                    cwd=Path(isolated_tmp.name),
                ),
                isolated_tmp,
            )
        if name == "claude":
            return (
                ClaudeCliAdapter(
                    model=self.config.model,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                None,
            )
        if name == "codex":
            return (
                CodexCliAdapter(
                    model=self.config.model,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                None,
            )
        if name == "gemini":
            return (
                GeminiCliAdapter(
                    model=self.config.model,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                None,
            )
        if name == "cli":
            return (
                GenericCliAdapter(
                    command=self.config.cli_cmd,
                    model=self.config.model,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                None,
            )
        if name == "openai":
            return (
                OpenAICompatibleAdapter(
                    model=self.config.model,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                None,
            )
        if name == "batch-import":
            if not self.config.batch_file:
                raise ValueError("--batch-file is required when --adapter batch-import is used")
            return BatchHandoffAdapter(responses_path=self.config.batch_file), None
        if name == "batch-export":
            return None, None
        raise ValueError(f"Unsupported adapter: {self.config.adapter_name}")

    def _select_chapter_blocks(
        self,
        ch_blocks: Sequence[Any],
        store: StateStore,
        summary: TranslationSummary,
        ch_metric: dict[str, Any],
        *,
        style_sha256: str = "",
        glossary_sha256: str = "",
        config_hash: str = "",
        translated_lookup: Optional[dict[str, str]] = None,
    ) -> tuple[list[Any], set[str]]:
        """Mark non-translatable blocks skipped atomically, dedupe repeated hashes, and select blocks to translate.

        Returns `(blocks_to_translate, retrying_block_ids)`.
        """
        to_translate: list[Any] = []
        retrying_ids: set[str] = set()
        skips_to_write: list[tuple[Any, str, str]] = []
        dedupes_to_write: list[tuple[Any, str, Optional[str], str]] = []
        can_dedupe = bool(
            self.config.deduplicate_blocks
            and not self.config.force
            and style_sha256
            and glossary_sha256
            and config_hash
        )

        for blk in ch_blocks:
            classification = classify_block(blk)
            status = (blk.translation_status or "pending").strip().lower()

            if not classification.is_translatable:
                if status != "skipped" or self.config.force:
                    existing_notes = (blk.notes or "").strip()
                    reason = classification.skip_reason or "Excluded non-translatable block"
                    combined_notes = (
                        existing_notes
                        if existing_notes and reason in existing_notes
                        else (f"{existing_notes}; {reason}" if existing_notes else reason)
                    )
                    skips_to_write.append((blk, classification.preserved_text, combined_notes))
                summary.skipped_blocks += 1
                ch_metric["skipped_blocks"] += 1
                continue

            # Translatable block
            if status == "translated" and not self.config.force:
                summary.cache_hit_blocks += 1
                summary.already_translated += 1
                ch_metric["cache_hit_blocks"] += 1
                continue

            if status in {"failed", "needs_review"}:
                if self.config.retry_failed or self.config.force:
                    to_translate.append(blk)
                    if status == "failed":
                        retrying_ids.add(blk.block_id)
                else:
                    if status == "failed":
                        summary.failed_blocks += 1
                        ch_metric["failed_blocks"] += 1
                    else:
                        summary.needs_review_blocks += 1
                        ch_metric["needs_review_blocks"] += 1
                continue

            # Pending or in_progress block: check SQLite hash-based deduplication
            if can_dedupe and (blk.source_text or "").strip():
                src_hash = getattr(blk, "source_text_sha256", None) or compute_source_text_sha256(
                    blk.source_text
                )
                cached = store.find_cached_translation_by_hash(
                    src_hash,
                    block_type=blk.block_type,
                    source_text=blk.source_text,
                    style_sha256=style_sha256,
                    glossary_sha256=glossary_sha256,
                    config_hash=config_hash,
                    exclude_block_id=blk.block_id,
                )
                if cached:
                    dedupe_note = f"Deduped exact translation from {cached['source_block_id']}"
                    merged_note = self._merge_notes(blk.notes, cached.get("notes"), dedupe_note)
                    dedupes_to_write.append(
                        (blk, cached["translated_text"], merged_note, src_hash)
                    )
                    continue

            to_translate.append(blk)

        if skips_to_write or dedupes_to_write:
            with store.transaction():
                for blk, preserved_text, combined_notes in skips_to_write:
                    store.update_block_translation(
                        blk.block_id,
                        preserved_text,
                        "skipped",
                        notes=combined_notes,
                    )
                    blk.translated_text = preserved_text
                    blk.translation_status = "skipped"
                    blk.notes = combined_notes
                for blk, cached_text, merged_note, _src_hash in dedupes_to_write:
                    store.update_block_translation(
                        blk.block_id,
                        cached_text,
                        "translated",
                        notes=merged_note,
                        style_sha256=style_sha256,
                        glossary_sha256=glossary_sha256,
                        config_hash=config_hash,
                        reset_error=True,
                    )
                    blk.translated_text = cached_text
                    blk.translation_status = "translated"
                    blk.notes = merged_note
                    blk.style_sha256 = style_sha256
                    blk.glossary_sha256 = glossary_sha256
                    blk.config_hash = config_hash
                    if translated_lookup is not None:
                        translated_lookup[blk.block_id] = cached_text
                    summary.deduped_blocks += 1
                    summary.cache_hit_blocks += 1
                    ch_metric["cache_hit_blocks"] += 1
                    ch_metric["deduped_blocks"] = ch_metric.get("deduped_blocks", 0) + 1

        return to_translate, retrying_ids

    def _validate_and_restore_chunk(
        self,
        payload: dict[str, Any],
        protected_blocks: Sequence[ProtectedBlock],
    ) -> tuple[dict[str, tuple[str, Optional[str], list[str]]], list[str]]:
        """Validate model output, restore protected spans, and check Zawgyi contamination."""
        expected_ids = [pb.block_id for pb in protected_blocks]
        ok, schema_errors = validate_chunk_response(payload, expected_block_ids=expected_ids)
        if not ok:
            return {}, schema_errors

        pb_by_id = {pb.block_id: pb for pb in protected_blocks}
        per_block: dict[str, tuple[str, Optional[str], list[str]]] = {}
        chunk_errors: list[str] = []

        for item in payload["translations"]:
            bid = str(item["block_id"])
            raw_translated = str(item["translated_text"]).strip()
            model_notes = item.get("notes")
            if model_notes is not None:
                model_notes = str(model_notes).strip() or None

            pb = pb_by_id[bid]
            restored, span_errors = restore_spans(raw_translated, pb.spans)
            restored = normalize_myanmar_unicode_canonical(
                restored,
                block_type=pb.block_type,
            )
            if (pb.block_type or "").lower() not in {"code", "equation"}:
                restored = sanitize_prose_backticks(normalize_citation_punctuation(restored))
            block_errors = list(span_errors)

            zawgyi_issue = detect_zawgyi(restored)
            if zawgyi_issue:
                block_errors.append(zawgyi_issue)

            garbled_mm = detect_garbled_myanmar(restored)
            if garbled_mm:
                block_errors.append(garbled_mm)

            untranslated_en = detect_untranslated_english_segment(
                restored,
                block_type=pb.block_type,
            )
            if untranslated_en:
                block_errors.append(untranslated_en)

            dropped_num = _detect_dropped_significant_numbers(pb.original_text, restored)
            if dropped_num:
                block_errors.append(dropped_num)

            per_block[bid] = (restored, model_notes, block_errors)
            for err in block_errors:
                chunk_errors.append(f"[{bid}] {err}")

        return per_block, chunk_errors

    @staticmethod
    def _merge_notes(existing_notes: Optional[str], *new_parts: Optional[str]) -> Optional[str]:
        """Append translator/validation notes without overwriting existing OCR/manual-review notes."""
        parts: list[str] = []
        for raw in (existing_notes, *new_parts):
            cleaned = (raw or "").strip()
            if cleaned and cleaned not in parts:
                parts.append(cleaned)
        return " ; ".join(parts) if parts else None

    def _persist_chunk_results(
        self,
        store: StateStore,
        chunk: TranslationChunk,
        per_block: dict[str, tuple[str, Optional[str], list[str]]],
        translated_lookup: dict[str, str],
        summary: TranslationSummary,
        ch_metric: dict[str, Any],
        *,
        style_sha256: str,
        glossary_sha256: str,
        config_hash: str,
        only_block_ids: Optional[set[str]] = None,
    ) -> None:
        """Atomically persist completed blocks of a chunk inside store.transaction()."""
        prepared: list[tuple[Any, str, str, Optional[str]]] = []
        for blk in chunk.blocks:
            if only_block_ids is not None and blk.block_id not in only_block_ids:
                continue
            if blk.block_id not in per_block:
                continue
            restored, model_notes, block_errors = per_block[blk.block_id]
            if block_errors:
                status = "needs_review"
                final_notes = self._merge_notes(blk.notes, model_notes, " | ".join(block_errors))
            else:
                status = "translated"
                final_notes = self._merge_notes(blk.notes, model_notes)
            prepared.append((blk, restored, status, final_notes))

        with store.transaction():
            for blk, restored, status, final_notes in prepared:
                store.update_block_translation(
                    blk.block_id,
                    restored,
                    status,
                    notes=final_notes,
                    style_sha256=style_sha256,
                    glossary_sha256=glossary_sha256,
                    config_hash=config_hash,
                    reset_error=True,
                )

        # Update in-memory state only after SQLite transaction committed cleanly
        for blk, restored, status, final_notes in prepared:
            if status == "needs_review":
                summary.needs_review_blocks += 1
                ch_metric["needs_review_blocks"] += 1
            else:
                summary.newly_translated += 1
                ch_metric["newly_translated"] += 1
                if (blk.formatting or {}).get("is_ocr"):
                    summary.ocr_blocks_translated += 1

            blk.translated_text = restored
            blk.translation_status = status
            blk.notes = final_notes
            blk.style_sha256 = style_sha256
            blk.glossary_sha256 = glossary_sha256
            blk.config_hash = config_hash
            blk.last_error = None
            blk.invalidated_reason = None
            translated_lookup[blk.block_id] = restored

    def _update_single_chapter_status(
        self,
        store: StateStore,
        ch: Any,
        summary: TranslationSummary,
        ch_metric: dict[str, Any],
    ) -> None:
        """Recompute and persist chapter.status from latest SQLite block states.

        NEVER sets chapter validation_status='passed' (that belongs exclusively to QA).
        Sets chapter.status='translated' ONLY when 0 pending, 0 in_progress, 0 failed,
        and 0 needs_review blocks remain in the chapter.
        """
        ch_blocks = store.get_blocks(chapter_id=ch.chapter_id)
        if not ch_blocks:
            summary.chapter_statuses[ch.chapter_id] = ch.status
            ch_metric["status"] = ch.status
            return

        statuses = [(b.translation_status or "pending").lower() for b in ch_blocks]
        if all(s in {"translated", "skipped"} for s in statuses):
            ch_status = "translated"
        elif any(s == "failed" for s in statuses):
            ch_status = "failed"
        elif any(s == "needs_review" for s in statuses):
            ch_status = "needs_review"
        elif any(s in {"translated", "in_progress"} for s in statuses):
            ch_status = "in_progress"
        else:
            ch_status = "pending"

        # Derive translated_title from the first translated heading in the chapter
        translated_title = getattr(ch, "translated_title", None)
        first_heading_translated: Optional[str] = None
        for blk in sorted(ch_blocks, key=lambda b: b.order_index):
            if (blk.block_type or "").lower() == "heading" and (blk.translated_text or "").strip():
                first_heading_translated = blk.translated_text.strip()
                break
        if first_heading_translated:
            translated_title = first_heading_translated

        store.update_chapter_status(
            ch.chapter_id,
            ch_status,
            translated_title=translated_title,
        )
        summary.chapter_statuses[ch.chapter_id] = ch_status
        ch_metric["status"] = ch_status
        refreshed_ch = store.get_chapter(ch.chapter_id)
        if refreshed_ch is not None:
            ch_metric["validation_status"] = refreshed_ch.validation_status

    def run(self) -> TranslationSummary:
        """Execute the configured translation run and return a structured summary."""
        db_path = Path(self.config.db_path)
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite progress database not found: {db_path}")

        with StateStore(db_path) as store:
            return self._run_with_store(store)

    def _run_with_store(self, store: StateStore) -> TranslationSummary:
        # 1. Mandatory STYLE.md read & SHA-256 computation + glossary SHA-256 + tone resolution
        doc = store.load_document()
        detected_doc = detect_document_type(doc)
        explicit_reg = (
            self.config.register
            if self.config.register and self.config.register != TranslationConfig.register
            else None
        )
        tone_profile = resolve_tone_profile(
            explicit_tone=self.config.tone,
            explicit_register=explicit_reg,
            explicit_doc_type=self.config.doc_type,
            detected=detected_doc,
            mixed_register=self.config.mixed_register,
        )

        context_mgr = ContextManager(
            self.config.style_path,
            document_title=doc.title or doc.doc_id,
            register=tone_profile.register,
            tone_profile=tone_profile,
            compact_prompt=self.config.compact_prompt,
            emit_translation_notes=True,
            document_metadata=doc.metadata or {},
        )
        glossary = GlossaryManager.load(
            base_path=self.config.glossary_path,
            override_path=self.config.override_glossary_path,
            doc_type=(
                detected_doc.doc_type
                if detected_doc.doc_type == "fiction_narrative"
                else tone_profile.doc_type
            ),
        )
        glossary_entries = glossary.get_entries_as_dicts()
        computed_cfg_hash, is_legacy_compat = compute_tone_config_hash(
            tone_profile.register,
            self.config.model,
            tone_profile,
        )
        config_hash = self.config.config_hash or computed_cfg_hash

        # 2. Resolve chapter selector / mode
        requested_mode = (self.config.mode or "full-book").strip().lower()
        if self.config.chapter_id:
            effective_mode = "chapter"
            resolution = store.resolve_chapter_selector(self.config.chapter_id)
            if resolution.get("status") != "matched":
                raise ChapterSelectionError(resolution)
            target_chapters = [resolution["chapter"]]
        else:
            if requested_mode == "chapter":
                raise ValueError("--chapter <selector> is required when --mode chapter is used")
            effective_mode = "full-book"
            target_chapters = store.get_chapters()

        # 3. Pre-translation backfill & cache invalidation checks (style + selective glossary diff + config/tone)
        store.backfill_source_text_hashes()
        style_inv = store.invalidate_for_style_change(context_mgr.style_sha256)
        gloss_inv = store.invalidate_for_glossary_change(
            glossary.version,
            glossary.glossary_sha256,
            glossary_entries,
        )
        cfg_inv = store.invalidate_for_config_change(
            config_hash,
            is_legacy_default=is_legacy_compat,
        )
        store.update_project_meta(
            style_sha256=context_mgr.style_sha256,
            glossary_version=glossary.version,
            glossary_sha256=glossary.glossary_sha256,
            config_hash=config_hash,
            tone_profile=tone_profile.to_dict(),
        )

        style_inv_count = len(style_inv.get("invalidated_block_ids", []))
        gloss_inv_count = len(gloss_inv.get("invalidated_block_ids", []))
        cfg_inv_count = len(cfg_inv.get("invalidated_block_ids", []))
        affected_chapters = sorted(
            set(style_inv.get("affected_chapters", []))
            | set(gloss_inv.get("affected_chapters", []))
            | set(cfg_inv.get("affected_chapters", []))
        )

        unresolved_path = self.config.reports_dir / f"{doc.doc_id}_unresolved_terms.json"
        unresolved_tracker = UnresolvedTermsTracker(unresolved_path, doc_id=doc.doc_id)
        notes_report_path = self.config.reports_dir / f"{doc.doc_id}_translation_notes.json"

        summary = TranslationSummary(
            doc_id=doc.doc_id,
            mode=effective_mode,
            adapter=self.config.adapter_name,
            style_sha256=context_mgr.style_sha256,
            glossary_sha256=glossary.glossary_sha256,
            glossary_version=glossary.version,
            config_hash=config_hash,
            tone_profile=tone_profile.to_dict(),
            chapters_requested=[ch.chapter_id for ch in target_chapters],
            style_invalidated=style_inv_count,
            glossary_invalidated=gloss_inv_count,
            config_invalidated=cfg_inv_count,
            invalidated_blocks=style_inv_count + gloss_inv_count + cfg_inv_count,
            changed_terms=list(gloss_inv.get("changed_terms", [])),
            affected_chapters=affected_chapters,
            unresolved_terms_path=str(unresolved_path),
            translation_notes_path=str(notes_report_path),
            warnings=[w["message"] for w in glossary.warnings],
        )

        # Reload fresh blocks & chapters after invalidations
        all_blocks = sorted(store.get_blocks(chapter_id=None), key=lambda b: b.order_index)
        refreshed_chapters_by_id = {ch.chapter_id: ch for ch in store.get_chapters()}
        target_chapters = [
            refreshed_chapters_by_id.get(ch.chapter_id, ch) for ch in target_chapters
        ]
        chapter_titles = {ch.chapter_id: ch.title for ch in refreshed_chapters_by_id.values()}
        translated_lookup: dict[str, str] = {
            b.block_id: b.translated_text
            for b in all_blocks
            if b.translated_text and (b.translation_status or "").lower() == "translated"
        }

        is_batch_export = self.config.adapter_name.strip().lower() == "batch-export"
        adapter: Optional[ModelAdapter] = None
        adapter_tmpdir: Optional[Any] = None
        if not is_batch_export:
            adapter, adapter_tmpdir = self._build_adapter()
        is_batch_import = isinstance(adapter, BatchHandoffAdapter)

        eff_context_window = (
            min(self.config.context_window, 1)
            if self.config.compact_prompt
            else self.config.context_window
        )
        eff_snippet_chars = 250 if self.config.compact_prompt else 380

        remaining_chunk_budget: Optional[int] = (
            int(self.config.max_chunks) if self.config.max_chunks is not None else None
        )
        export_items: list[dict[str, Any]] = []

        # 4. Sequential chapter-by-chapter execution (NEVER parallel model calls on Android)
        try:
            for ch in target_chapters:
                ch_blocks = sorted(
                    store.get_blocks(chapter_id=ch.chapter_id),
                    key=lambda b: b.order_index,
                )
                summary.total_blocks_in_scope += len(ch_blocks)

                ch_metric: dict[str, Any] = {
                    "chapter_id": ch.chapter_id,
                    "title": ch.title,
                    "reused": False,
                    "reuse_reason": "",
                    "cache_hit_blocks": 0,
                    "newly_translated": 0,
                    "skipped_blocks": 0,
                    "failed_blocks": 0,
                    "needs_review_blocks": 0,
                    "model_calls": 0,
                    "status": ch.status,
                    "validation_status": ch.validation_status,
                }
                summary.per_chapter_metrics[ch.chapter_id] = ch_metric

                # 4a. Verified chapter cache reuse check (0 model calls!)
                if not self.config.force:
                    reusable, reason = store.is_chapter_reusable(
                        ch.chapter_id,
                        source_sha256=doc.source_sha256,
                        style_sha256=context_mgr.style_sha256,
                        glossary_sha256=glossary.glossary_sha256,
                        config_hash=config_hash,
                    )
                    summary.chapter_reuse_reasons[ch.chapter_id] = reason
                    ch_metric["reuse_reason"] = reason
                    if reusable:
                        tr_count = sum(
                            1
                            for b in ch_blocks
                            if (b.translation_status or "").lower() == "translated"
                        )
                        sk_count = sum(
                            1
                            for b in ch_blocks
                            if (b.translation_status or "").lower() == "skipped"
                        )
                        summary.chapters_reused.append(ch.chapter_id)
                        summary.cache_hit_blocks += tr_count
                        summary.already_translated += tr_count
                        summary.skipped_blocks += sk_count
                        summary.chapter_statuses[ch.chapter_id] = ch.status
                        ch_metric["reused"] = True
                        ch_metric["cache_hit_blocks"] = tr_count
                        ch_metric["skipped_blocks"] = sk_count
                        logger.info(
                            "Reusing verified chapter %s (%d cached blocks, 0 model calls)",
                            ch.chapter_id,
                            tr_count,
                        )
                        continue
                else:
                    summary.chapter_reuse_reasons[ch.chapter_id] = "forced"
                    ch_metric["reuse_reason"] = "forced"

                # 4b. Classify non-translatable blocks, dedupe repeated hashes, & select blocks to translate
                to_translate, retrying_ids = self._select_chapter_blocks(
                    ch_blocks,
                    store,
                    summary,
                    ch_metric,
                    style_sha256=context_mgr.style_sha256,
                    glossary_sha256=glossary.glossary_sha256,
                    config_hash=config_hash,
                    translated_lookup=translated_lookup,
                )

                # Keep all_blocks synchronized for context lookup
                ch_by_id = {b.block_id: b for b in ch_blocks}
                all_blocks = [ch_by_id.get(b.block_id, b) for b in all_blocks]

                ch_chunks = build_chunks(
                    to_translate,
                    all_blocks=all_blocks,
                    max_chars=self.config.max_chars_per_chunk,
                    max_blocks=self.config.max_blocks_per_chunk,
                    context_window=eff_context_window,
                    translated_lookup=translated_lookup,
                    max_snippet_chars=eff_snippet_chars,
                )
                summary.chunks_planned += len(ch_chunks)

                if not ch_chunks:
                    if not is_batch_export:
                        self._update_single_chapter_status(store, ch, summary, ch_metric)
                    continue

                # Apply --max-chunks budget cleanly
                if remaining_chunk_budget is not None:
                    if remaining_chunk_budget <= 0:
                        summary.interrupted = True
                        if not is_batch_export:
                            self._update_single_chapter_status(store, ch, summary, ch_metric)
                        continue
                    if len(ch_chunks) > remaining_chunk_budget:
                        ch_chunks = ch_chunks[:remaining_chunk_budget]
                        summary.interrupted = True
                    remaining_chunk_budget -= len(ch_chunks)

                # 4c. Batch export path
                if is_batch_export:
                    for chunk in ch_chunks:
                        refresh_chunk_context(
                            chunk,
                            all_blocks_sorted=all_blocks,
                            translated_lookup=translated_lookup,
                            context_window=eff_context_window,
                            max_snippet_chars=eff_snippet_chars,
                        )
                        protected_blocks = context_mgr.protect_chunk(chunk)
                        matched_glossary = glossary.match_blocks(chunk.blocks)
                        prompt = context_mgr.build_chunk_prompt(
                            chunk,
                            protected_blocks,
                            matched_glossary,
                            chapter_title=chapter_titles.get(chunk.chapter_id or ""),
                        )
                        export_items.append(
                            {
                                "chunk_id": chunk.chunk_id,
                                "chapter_id": chunk.chapter_id,
                                "section_id": chunk.section_id,
                                "page_range": list(chunk.page_range),
                                "block_ids": chunk.block_ids,
                                "protected_spans": {
                                    pb.block_id: [s.to_dict() for s in pb.spans]
                                    for pb in protected_blocks
                                    if pb.spans
                                },
                                "prompt": prompt,
                            }
                        )
                    continue

                # 4d. Live or batch-import chunk translation loop
                assert adapter is not None
                for chunk in ch_chunks:
                    refresh_chunk_context(
                        chunk,
                        all_blocks_sorted=all_blocks,
                        translated_lookup=translated_lookup,
                        context_window=eff_context_window,
                        max_snippet_chars=eff_snippet_chars,
                    )
                    protected_blocks = context_mgr.protect_chunk(chunk)
                    matched_glossary = glossary.match_blocks(chunk.blocks)

                    if is_batch_import and not adapter.has_chunk(chunk.chunk_id, chunk.block_ids):
                        msg = (
                            f"Batch import file has no response for chunk {chunk.chunk_id}; skipping"
                        )
                        logger.warning(msg)
                        summary.warnings.append(msg)
                        continue

                    if any(b.block_id in retrying_ids for b in chunk.blocks):
                        summary.retries_performed += 1

                    # Mark blocks in_progress atomically before model call
                    if not is_batch_import:
                        with store.transaction():
                            for blk in chunk.blocks:
                                store.update_block_translation(
                                    blk.block_id,
                                    blk.translated_text or "",
                                    "in_progress",
                                    notes=blk.notes,
                                    reset_error=False,
                                )

                    attempts_allowed = (
                        1 if is_batch_import else max(1, self.config.max_chunk_attempts)
                    )
                    extra_feedback: Optional[str] = None
                    best_per_block: dict[str, tuple[str, Optional[str], list[str]]] = {}
                    collected_raw_notes: list[dict[str, Any]] = []
                    collected_unresolved: list[Any] = []
                    collected_warnings: list[str] = []
                    last_errors: list[str] = []

                    active_chunk = chunk
                    active_protected = protected_blocks
                    active_glossary = matched_glossary

                    for attempt in range(1, attempts_allowed + 1):
                        if attempt > 1:
                            summary.retries_performed += 1
                        prompt = context_mgr.build_chunk_prompt(
                            active_chunk,
                            active_protected,
                            active_glossary,
                            chapter_title=chapter_titles.get(active_chunk.chapter_id or ""),
                            extra_feedback=extra_feedback,
                        )
                        try:
                            if is_batch_import:
                                payload = adapter.get_chunk_response(
                                    active_chunk.chunk_id, active_chunk.block_ids
                                )
                            else:
                                summary.model_calls += 1
                                ch_metric["model_calls"] += 1
                                payload = adapter.translate_chunk(
                                    prompt,
                                    self.config.schema_path,
                                    chunk_id=active_chunk.chunk_id,
                                )
                        except ModelAdapterError as exc:
                            last_errors = [str(exc)]
                            logger.error(
                                "Adapter failed on chunk %s (attempt %d/%d): %s",
                                active_chunk.chunk_id,
                                attempt,
                                attempts_allowed,
                                exc,
                            )
                            extra_feedback = f"Previous call failed: {exc}"
                            continue

                        if isinstance(payload.get("translation_notes"), list):
                            collected_raw_notes.extend(
                                n for n in payload["translation_notes"] if isinstance(n, dict)
                            )
                        if isinstance(payload.get("unresolved_terms"), list):
                            collected_unresolved.extend(payload["unresolved_terms"])
                        for w in payload.get("warnings") or []:
                            w_str = str(w).strip()
                            if w_str and w_str not in collected_warnings:
                                collected_warnings.append(w_str)

                        per_block, validation_errors = self._validate_and_restore_chunk(
                            payload,
                            active_protected,
                        )
                        for bid, entry in per_block.items():
                            prev = best_per_block.get(bid)
                            if prev is None or not entry[2] or bool(prev[2]):
                                best_per_block[bid] = entry

                        all_chunk_clean = len(best_per_block) == len(chunk.blocks) and all(
                            not best_per_block[b.block_id][2] for b in chunk.blocks
                        )
                        if all_chunk_clean or not validation_errors:
                            break

                        last_errors = validation_errors
                        logger.warning(
                            "Validation errors on chunk %s (attempt %d/%d): %s",
                            active_chunk.chunk_id,
                            attempt,
                            attempts_allowed,
                            "; ".join(validation_errors),
                        )

                        # Targeted retry: narrow next attempt strictly to blocks that still fail
                        if not is_batch_import and attempt < attempts_allowed:
                            failing_blocks = [
                                b
                                for b in active_chunk.blocks
                                if b.block_id not in best_per_block
                                or bool(best_per_block[b.block_id][2])
                            ]
                            if failing_blocks and len(failing_blocks) < len(active_chunk.blocks):
                                failing_ids = {b.block_id for b in failing_blocks}
                                pages = [b.source_page for b in failing_blocks if b.source_page is not None]
                                active_chunk = TranslationChunk(
                                    chunk_id=f"{chunk.chunk_id}__retry{attempt}",
                                    chapter_id=chunk.chapter_id,
                                    section_id=chunk.section_id,
                                    section_heading=chunk.section_heading,
                                    blocks=failing_blocks,
                                    preceding_context=chunk.preceding_context,
                                    page_range=(
                                        (min(pages), max(pages)) if pages else chunk.page_range
                                    ),
                                )
                                active_protected = context_mgr.protect_chunk(active_chunk)
                                active_glossary = glossary.match_blocks(failing_blocks)
                                filtered_errs = [
                                    err
                                    for err in validation_errors
                                    if any(f"[{fid}]" in err for fid in failing_ids)
                                ]
                                extra_feedback = "\n".join(
                                    f"- {err}" for err in (filtered_errs or validation_errors)
                                )
                                continue

                        extra_feedback = "\n".join(f"- {err}" for err in validation_errors)

                    present_ids = {
                        b.block_id for b in chunk.blocks if b.block_id in best_per_block
                    }
                    missing_blocks = [
                        b for b in chunk.blocks if b.block_id not in best_per_block
                    ]

                    if present_ids:
                        self._persist_chunk_results(
                            store,
                            chunk,
                            best_per_block,
                            translated_lookup,
                            summary,
                            ch_metric,
                            style_sha256=context_mgr.style_sha256,
                            glossary_sha256=glossary.glossary_sha256,
                            config_hash=config_hash,
                            only_block_ids=present_ids,
                        )
                        if not missing_blocks:
                            summary.chunks_processed += 1

                        if collected_raw_notes:
                            normalized_notes = validate_and_normalize_model_notes(
                                collected_raw_notes,
                                blocks_by_id={b.block_id: b for b in chunk.blocks},
                                translated_by_id={
                                    bid: best_per_block[bid][0] for bid in present_ids
                                },
                            )
                            if normalized_notes:
                                store.upsert_translation_notes(normalized_notes)

                        if collected_unresolved:
                            unresolved_tracker.record(
                                collected_unresolved,
                                chunk_id=chunk.chunk_id,
                                chapter_id=chunk.chapter_id,
                                block_ids=chunk.block_ids,
                            )
                        for w_str in collected_warnings:
                            summary.warnings.append(f"[{chunk.chunk_id}] {w_str}")

                    if missing_blocks:
                        fail_reason = "; ".join(last_errors) or "Chunk translation failed"
                        with store.transaction():
                            for blk in missing_blocks:
                                store.record_block_failure(blk.block_id, fail_reason)
                                blk.translation_status = "failed"
                                blk.last_error = fail_reason
                                blk.retry_count = int(getattr(blk, "retry_count", 0) or 0) + 1
                                summary.failed_blocks += 1
                                ch_metric["failed_blocks"] += 1
                        summary.chunks_failed += 1
                        summary.warnings.append(f"[{chunk.chunk_id}] FAILED: {fail_reason}")

                # Update chapter status immediately after chapter finishes (never marking incomplete chapters complete)
                self._update_single_chapter_status(store, ch, summary, ch_metric)

        except KeyboardInterrupt:
            summary.interrupted = True
            summary.warnings.append("Translation interrupted by user signal; completed chunks preserved in SQLite.")
            for ch in target_chapters:
                if ch.chapter_id in summary.per_chapter_metrics:
                    self._update_single_chapter_status(
                        store,
                        ch,
                        summary,
                        summary.per_chapter_metrics[ch.chapter_id],
                    )
        finally:
            if adapter_tmpdir is not None:
                try:
                    adapter_tmpdir.cleanup()
                except Exception:
                    pass

        # Finalize batch-export manifest if applicable
        if is_batch_export:
            export_path = self.config.batch_file or (
                self.config.reports_dir / f"{doc.doc_id}_batch_prompts.json"
            )
            written = BatchHandoffAdapter.export_manifest(
                export_path,
                doc_id=doc.doc_id,
                style_sha256=context_mgr.style_sha256,
                glossary_version=glossary.version,
                schema_path=self.config.schema_path,
                chunk_items=export_items,
            )
            summary.chunks_processed = len(export_items)
            summary.batch_export_path = str(written)

        # Apply user note overrides and emit machine-readable translation_notes report
        if self.config.notes_overrides_path:
            for ov in load_note_overrides(self.config.notes_overrides_path):
                store.apply_translation_note_override(
                    ov["note_id"],
                    status=ov.get("status"),
                    confirmed=ov.get("confirmed"),
                    note_burmese=ov.get("note_burmese"),
                )
        all_notes = store.get_translation_notes(include_dismissed=True)
        save_translation_notes_report(notes_report_path, doc.doc_id, all_notes)
        summary.translation_notes_count = sum(
            1 for n in all_notes if (n.get("status") or "open") != "dismissed"
        )
        summary.translation_notes_path = str(notes_report_path)

        # Count manual-review blocks in requested scope (OCR low-confidence, scanned equation crops, [unreadable: ...])
        requested_ch_set = set(summary.chapters_requested)
        manual_review_count = 0
        for blk in store.get_blocks(chapter_id=None):
            if requested_ch_set and blk.chapter_id not in requested_ch_set:
                continue
            fmt = blk.formatting or {}
            tr_txt = blk.translated_text or ""
            if fmt.get("manual_review_required") or "[unreadable:" in tr_txt.lower():
                manual_review_count += 1
        summary.manual_review_blocks = manual_review_count

        summary.unresolved_terms_count = unresolved_tracker.count
        return summary

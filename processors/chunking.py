"""Semantic chunking and block translatability classification.

Groups translatable IR ContentBlocks into context-aware semantic chunks that
respect chapter and section boundaries while staying within configurable
character and block budgets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

_PURE_URL_OR_EMAIL_RE = re.compile(
    r"^\s*(?:https?://\S+|www\.\S+|mailto:\S+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\s*$",
    re.IGNORECASE,
)
_IMATH_OR_PROTECTED_RE = re.compile(r"\[\[(?:I?MATH|CODE)_\d{3,}\]\]")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")

TRANSLATABLE_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "heading",
        "paragraph",
        "list",
        "caption",
        "table",
        "footnote",
        "citation",
    }
)

NON_TRANSLATABLE_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "image",
        "figure",
        "code",
        "equation",
        "header",
        "footer",
    }
)


@dataclass(frozen=True)
class BlockClassification:
    """Result of deciding whether a ContentBlock should be translated or preserved."""

    is_translatable: bool
    preserved_text: str = ""
    skip_reason: Optional[str] = None


@dataclass
class ContextSnippet:
    """Preceding block context passed alongside a chunk (reference only)."""

    block_id: str
    block_type: str
    source_text: str
    translated_text: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "block_type": self.block_type,
            "source_text": self.source_text,
            "translated_text": self.translated_text,
        }


@dataclass
class TranslationChunk:
    """A semantic group of translatable blocks sharing chapter/section context."""

    chunk_id: str
    chapter_id: Optional[str]
    section_id: Optional[str]
    section_heading: Optional[str]
    blocks: list[Any] = field(default_factory=list)
    preceding_context: list[ContextSnippet] = field(default_factory=list)
    char_count: int = 0
    page_range: tuple[int, int] = (0, 0)

    @property
    def block_ids(self) -> list[str]:
        return [b.block_id for b in self.blocks]


def classify_block(block: Any) -> BlockClassification:
    """Classify a ContentBlock as translatable or skipped with explicit reason.

    Per STYLE.md:
    - Code blocks are preserved verbatim.
    - Pure image/figure assets are preserved unchanged.
    - Display/image_fallback equation blocks are preserved verbatim or as image crops.
    - Running page headers and footers are excluded from body translation.
    - Empty/whitespace-only blocks are explicitly skipped.
    """
    block_type = (getattr(block, "block_type", "") or "").strip().lower()
    source_text = getattr(block, "source_text", "") or ""
    formatting = getattr(block, "formatting", None) or {}
    asset_path = getattr(block, "asset_path", None)
    stripped = source_text.strip()

    if block_type == "image":
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason="Pure image asset preserved unchanged per STYLE.md",
        )

    if block_type == "figure":
        if asset_path or not stripped:
            return BlockClassification(
                is_translatable=False,
                preserved_text=source_text,
                skip_reason="Figure asset preserved unchanged per STYLE.md",
            )
        # Rare case: a figure block with no asset_path and actual text
        return BlockClassification(is_translatable=True)

    if block_type == "code":
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason="Code block preserved verbatim per STYLE.md",
        )

    if block_type == "equation":
        math_mode = str(formatting.get("math_mode", "")).strip().lower()
        if math_mode == "image_fallback":
            return BlockClassification(
                is_translatable=False,
                preserved_text=source_text,
                skip_reason="Preserved as source equation image for integrity",
            )
        if math_mode == "typst":
            return BlockClassification(
                is_translatable=False,
                preserved_text=source_text,
                skip_reason="Structured math equation (typst) preserved verbatim per STYLE.md",
            )
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason="Mathematical equation preserved verbatim per STYLE.md",
        )

    if block_type in {"header", "footer"}:
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason=f"Running page {block_type} excluded from body translation",
        )

    if not stripped:
        return BlockClassification(
            is_translatable=False,
            preserved_text="",
            skip_reason="Empty or whitespace-only source block",
        )

    if block_type not in TRANSLATABLE_BLOCK_TYPES:
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason=f"Unsupported or non-translatable block type: {block_type}",
        )

    if _PURE_URL_OR_EMAIL_RE.match(stripped):
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason="Pure URL/email block preserved verbatim",
        )

    has_tokens = bool(_IMATH_OR_PROTECTED_RE.search(stripped))
    without_tokens = _IMATH_OR_PROTECTED_RE.sub(" ", stripped)
    if not _ALPHA_WORD_RE.search(without_tokens):
        return BlockClassification(
            is_translatable=False,
            preserved_text=source_text,
            skip_reason=(
                "Placeholder-only block preserved verbatim"
                if has_tokens
                else "Numeric/symbol-only block preserved verbatim"
            ),
        )

    return BlockClassification(is_translatable=True)


def _format_heading_context(block: Any, translated_lookup: Optional[Mapping[str, str]] = None) -> str:
    """Format a heading block for section context display."""
    src = (getattr(block, "source_text", "") or "").strip()
    translated = None
    if translated_lookup is not None:
        translated = translated_lookup.get(block.block_id)
    if not translated:
        translated = getattr(block, "translated_text", None)
    if translated and translated.strip() and translated.strip() != src:
        return f"{src}  [Burmese: {translated.strip()}]"
    return src


def _collect_preceding_context(
    first_order_index: int,
    chapter_id: Optional[str],
    all_blocks_sorted: Sequence[Any],
    translated_lookup: Optional[Mapping[str, str]] = None,
    window: int = 2,
    max_snippet_chars: int = 600,
) -> list[ContextSnippet]:
    """Gather up to `window` preceding translatable blocks in the same chapter."""
    if window <= 0:
        return []

    candidates: list[Any] = []
    for blk in all_blocks_sorted:
        if blk.order_index >= first_order_index:
            break
        if chapter_id is not None and blk.chapter_id != chapter_id:
            continue
        if not classify_block(blk).is_translatable:
            continue
        candidates.append(blk)

    recent = candidates[-window:]
    snippets: list[ContextSnippet] = []
    for blk in recent:
        src = (blk.source_text or "").strip()
        if len(src) > max_snippet_chars:
            src = src[:max_snippet_chars].rstrip() + "..."
        tr = None
        if translated_lookup is not None:
            tr = translated_lookup.get(blk.block_id)
        if not tr:
            tr = getattr(blk, "translated_text", None)
        if tr:
            tr = tr.strip()
            if len(tr) > max_snippet_chars:
                tr = tr[:max_snippet_chars].rstrip() + "..."
        snippets.append(
            ContextSnippet(
                block_id=blk.block_id,
                block_type=blk.block_type,
                source_text=src,
                translated_text=tr,
            )
        )
    return snippets


def _find_section_heading(
    first_order_index: int,
    chapter_id: Optional[str],
    all_blocks_sorted: Sequence[Any],
    translated_lookup: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Find the most recent heading at or before `first_order_index` in the same chapter."""
    latest_heading = None
    for blk in all_blocks_sorted:
        if blk.order_index > first_order_index:
            break
        if chapter_id is not None and blk.chapter_id != chapter_id:
            continue
        if (blk.block_type or "").lower() == "heading" and (blk.source_text or "").strip():
            latest_heading = blk
    if latest_heading is None:
        return None
    return _format_heading_context(latest_heading, translated_lookup=translated_lookup)


def refresh_chunk_context(
    chunk: TranslationChunk,
    all_blocks_sorted: Sequence[Any],
    translated_lookup: Optional[Mapping[str, str]] = None,
    context_window: int = 2,
    max_snippet_chars: int = 600,
) -> TranslationChunk:
    """Refresh preceding context and section heading with freshly translated text."""
    if not chunk.blocks:
        return chunk
    first_blk = chunk.blocks[0]
    chunk.preceding_context = _collect_preceding_context(
        first_order_index=first_blk.order_index,
        chapter_id=chunk.chapter_id,
        all_blocks_sorted=all_blocks_sorted,
        translated_lookup=translated_lookup,
        window=context_window,
        max_snippet_chars=max_snippet_chars,
    )
    chunk.section_heading = _find_section_heading(
        first_order_index=first_blk.order_index,
        chapter_id=chunk.chapter_id,
        all_blocks_sorted=all_blocks_sorted,
        translated_lookup=translated_lookup,
    )
    return chunk


def build_chunks(
    target_blocks: Sequence[Any],
    all_blocks: Optional[Sequence[Any]] = None,
    *,
    max_chars: int = 3500,
    max_blocks: int = 12,
    context_window: int = 2,
    max_snippet_chars: int = 600,
    imath_weight: int = 80,
    translated_lookup: Optional[Mapping[str, str]] = None,
) -> list[TranslationChunk]:
    """Group translatable `target_blocks` into semantic `TranslationChunk`s.

    Parameters
    ----------
    target_blocks:
        The blocks scheduled for translation (already filtered by status/chapter).
        Any non-translatable blocks passed in are automatically ignored here.
    all_blocks:
        Full ordered list of document blocks used to derive accurate preceding
        context and current section headings even when resuming mid-document.
        Defaults to `target_blocks` if omitted.
    max_chars:
        Soft character/weighted-cost budget per chunk (default 3500). A single oversized
        block is placed alone in its own chunk rather than split or dropped.
    max_blocks:
        Maximum number of blocks per chunk (default 12).
    context_window:
        Number of preceding translatable blocks to attach as context (default 2).
    max_snippet_chars:
        Maximum characters per preceding context snippet (default 600).
    imath_weight:
        Extra budget cost added per protected `[[IMATH_NNN]]` / `[[MATH_NNN]]` / `[[CODE_NNN]]`
        token so math-dense blocks stay in smaller, safer chunks (default 80).
    translated_lookup:
        Optional mapping of `block_id -> translated_text` for latest translations.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if max_blocks <= 0:
        raise ValueError("max_blocks must be positive")

    all_sorted = sorted(all_blocks if all_blocks is not None else target_blocks, key=lambda b: b.order_index)
    translatable_sorted = [
        b for b in sorted(target_blocks, key=lambda b: b.order_index) if classify_block(b).is_translatable
    ]

    if not translatable_sorted:
        return []

    chunks: list[TranslationChunk] = []
    current_blocks: list[Any] = []
    current_chars = 0
    current_chapter: Optional[str] = None
    current_section: Optional[str] = None

    def flush_current() -> None:
        nonlocal current_blocks, current_chars, current_chapter, current_section
        if not current_blocks:
            return
        chunk_idx = len(chunks) + 1
        chapter_slug = (current_chapter or "doc").replace(" ", "_")
        chunk_id = f"{chapter_slug}_chunk_{chunk_idx:04d}"
        pages = [int(getattr(b, "source_page", 0) or 0) for b in current_blocks]
        first_blk = current_blocks[0]

        chunk = TranslationChunk(
            chunk_id=chunk_id,
            chapter_id=current_chapter,
            section_id=current_section,
            section_heading=_find_section_heading(
                first_order_index=first_blk.order_index,
                chapter_id=current_chapter,
                all_blocks_sorted=all_sorted,
                translated_lookup=translated_lookup,
            ),
            blocks=list(current_blocks),
            preceding_context=_collect_preceding_context(
                first_order_index=first_blk.order_index,
                chapter_id=current_chapter,
                all_blocks_sorted=all_sorted,
                translated_lookup=translated_lookup,
                window=context_window,
                max_snippet_chars=max_snippet_chars,
            ),
            char_count=current_chars,
            page_range=(min(pages), max(pages)),
        )
        chunks.append(chunk)
        current_blocks = []
        current_chars = 0

    for blk in translatable_sorted:
        raw_src = blk.source_text or ""
        token_cnt = len(_IMATH_OR_PROTECTED_RE.findall(raw_src))
        blk_chars = len(raw_src) + max(0, int(imath_weight)) * token_cnt
        blk_chapter = getattr(blk, "chapter_id", None)
        blk_section = getattr(blk, "section_id", None)
        blk_type = (getattr(blk, "block_type", "") or "").lower()

        if current_blocks:
            chapter_changed = blk_chapter != current_chapter
            section_changed = blk_section != current_section
            has_non_heading = any((b.block_type or "").lower() != "heading" for b in current_blocks)
            starts_new_heading_group = blk_type == "heading" and has_non_heading
            large_table_boundary = blk_type == "table" and blk_chars > (max_chars // 2)
            exceeds_budget = (
                len(current_blocks) >= max_blocks
                or (current_chars + blk_chars > max_chars)
            )

            if (
                chapter_changed
                or section_changed
                or starts_new_heading_group
                or large_table_boundary
                or exceeds_budget
            ):
                flush_current()

        if not current_blocks:
            current_chapter = blk_chapter
            current_section = blk_section

        current_blocks.append(blk)
        current_chars += blk_chars

        # Flush immediately after an oversized single block or large table
        if blk_chars >= max_chars or (blk_type == "table" and blk_chars > (max_chars // 2)):
            flush_current()

    flush_current()
    return chunks

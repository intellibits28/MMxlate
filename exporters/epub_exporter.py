"""EPUB 3 Myanmar Unicode exporter with pure-stdlib ZIP/OPF/NCX/XHTML5 generation."""

from __future__ import annotations

import hashlib
import html
import logging
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from engine.notes import CATEGORY_LABELS_MY, MODEL_SUSPECTED_DISCLAIMER_MY
from exporters.pdf_exporter import (
    IncompleteTranslationError,
    _filter_active_notes,
    _parse_list_block_runs,
    _parse_markdown_table,
)
from qa.completeness import normalize_myanmar_unicode_canonical

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}

_IMATH_TOKEN_RE = re.compile(r"(\[\[IMATH_\d{3,}\]\])")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+|mailto:[^)\s]+)\)")
_MD_TABLE_SEP_RE = re.compile(r"^[\s\|\-\:\+]+$")

_GENERIC_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\s*[-–—].*|powerpoint\s+presentation|"
    r"slide\s+\d+|page\s+\d+|\d{4}\.\d{4,5}(?:v\d+)?|[\w\-]+\.(?:pdf|epub))$",
    re.IGNORECASE,
)


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def deliver_epub_atomically(
    temp_epub: str | Path,
    dest_path: str | Path,
    source_path: str | Path | None = None,
    *,
    collision: str = "overwrite",
) -> tuple[Path, str]:
    """FUSE-safe atomic EPUB delivery that NEVER overwrites the source document."""
    src_temp = Path(temp_epub).expanduser().resolve()
    dst = Path(dest_path).expanduser().resolve()

    if source_path is not None:
        orig_real = os.path.realpath(str(Path(source_path).expanduser()))
        dst_real = os.path.realpath(str(dst))
        if orig_real == dst_real:
            raise ValueError(
                f"Refusing to overwrite source document: {dst} matches source {source_path}"
            )

    policy = (collision or "overwrite").strip().lower()
    if policy not in {"resume", "skip", "overwrite"}:
        raise ValueError(
            f"Unsupported collision policy {collision!r}; expected one of: resume, skip, overwrite"
        )

    if not src_temp.exists() or not src_temp.is_file():
        raise FileNotFoundError(f"Packaged temp EPUB does not exist: {src_temp}")
    expected_size = src_temp.stat().st_size
    if expected_size <= 0:
        raise ValueError(f"Packaged temp EPUB is empty: {src_temp}")

    if policy == "skip" and dst.exists():
        logger.info("Collision policy 'skip': keeping existing EPUB at %s", dst)
        return dst, _compute_sha256(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_sibling = dst.parent / f".{dst.name}.tmp"
    expected_sha = _compute_sha256(src_temp)

    try:
        with open(src_temp, "rb") as rf, open(tmp_sibling, "wb") as wf:
            while True:
                buf = rf.read(1024 * 1024)
                if not buf:
                    break
                wf.write(buf)
            wf.flush()
            os.fsync(wf.fileno())

        actual_size = tmp_sibling.stat().st_size
        if actual_size != expected_size:
            raise IOError(
                f"Atomic delivery size mismatch: expected {expected_size} bytes, got {actual_size}"
            )
        actual_sha = _compute_sha256(tmp_sibling)
        if actual_sha != expected_sha:
            raise IOError(
                f"Atomic delivery SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

        if policy == "skip" and dst.exists():
            tmp_sibling.unlink(missing_ok=True)
            return dst, _compute_sha256(dst)

        os.replace(tmp_sibling, dst)
        return dst, expected_sha
    except Exception:
        try:
            if tmp_sibling.exists():
                tmp_sibling.unlink()
        except OSError:
            pass
        raise


@dataclass
class EPUBExportResult:
    """Metadata returned by EPUBExporter.export_epub."""

    output_path: Path
    output_pdf_path: Path  # Compatibility alias for unified CLI handlers
    temp_epub_path: Path
    sha256: str
    blocks_rendered: int
    images_embedded: int
    chapters_written: int
    untranslated_warnings: int
    mode: str = "full-book"
    translation_notes_rendered: int = 0
    chapter_epubs: list[dict[str, Any]] = field(default_factory=list)
    delivery_action: str = "written"


_BOOK_CSS = """\
@charset "utf-8";

body {
  font-family: "Noto Serif Myanmar", "Pyidaungsu", "Myanmar3", Georgia, serif;
  font-size: 1.04em;
  line-height: 1.85;
  color: #1c1f24;
  margin: 1.4em 1.2em;
  word-wrap: break-word;
}

h1, h2, h3, h4 {
  font-family: "Noto Sans Myanmar", "Pyidaungsu", sans-serif;
  color: #111827;
  line-height: 1.45;
  text-indent: 0;
  margin-top: 1.3em;
  margin-bottom: 0.65em;
  page-break-after: avoid;
}

h1 { font-size: 1.45em; border-bottom: 1px solid #d1d5db; padding-bottom: 0.35em; }
h2 { font-size: 1.22em; }
h3 { font-size: 1.08em; }
h4 { font-size: 1.0em; }

p {
  margin-top: 0;
  margin-bottom: 0.72em;
  text-indent: 1.5em;
  text-align: left;
}

p.no-indent,
section.cover-page p,
blockquote p,
li p,
figcaption p,
div.note-box p,
td p,
th p {
  text-indent: 0;
}

section.cover-page {
  text-align: center;
  margin: 0.5em auto;
}

figure {
  margin: 1.2em 0;
  text-align: center;
  text-indent: 0;
  page-break-inside: avoid;
}

img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}

figcaption {
  font-size: 0.88em;
  color: #4b5563;
  margin-top: 0.45em;
  text-indent: 0;
}

blockquote {
  margin: 1em 0.6em;
  padding: 0.5em 0.9em;
  border-left: 3px solid #9ca3af;
  background-color: #f9fafb;
  color: #374151;
  text-indent: 0;
}

ul, ol {
  margin: 0.7em 0 0.9em 1.5em;
  padding-left: 0.6em;
  text-indent: 0;
}

li {
  margin-bottom: 0.45em;
  line-height: 1.8;
}

pre {
  background-color: #f3f4f6;
  border: 1px solid #e5e7eb;
  border-radius: 4px;
  padding: 0.75em 0.9em;
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 0.88em;
  line-height: 1.45;
  overflow-x: auto;
  white-space: pre-wrap;
  text-indent: 0;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 1em 0;
  font-size: 0.94em;
  text-indent: 0;
}

th, td {
  border: 1px solid #d1d5db;
  padding: 0.45em 0.6em;
  vertical-align: top;
  text-align: left;
}

th {
  background-color: #f3f4f6;
  font-weight: bold;
}

div.note-box {
  margin: 0.8em 0;
  padding: 0.65em 0.85em;
  border-left: 3px solid #4a6fa5;
  background-color: #f8f9fa;
  border-radius: 3px;
  text-indent: 0;
}

div.note-box .note-title {
  font-weight: bold;
  margin-bottom: 0.25em;
}

nav#toc ol {
  list-style-type: none;
  padding-left: 1em;
}

nav#toc > ol {
  padding-left: 0;
}

a {
  color: #1d4ed8;
  text-decoration: underline;
}
"""


def _xml_escape(text: str) -> str:
    return html.escape(text or "", quote=True)


def _render_inline_xhtml(
    text: str,
    inline_math: list[dict[str, Any]] | None = None,
) -> str:
    """Render plain/Markdown-link text with any inline-math text fallback safely as XHTML."""
    if not text:
        return ""
    imath_map: dict[str, dict[str, Any]] = {}
    for entry in inline_math or []:
        if isinstance(entry, dict) and entry.get("token"):
            imath_map[str(entry["token"])] = entry

    def _escape_links(segment: str) -> str:
        if not segment:
            return ""
        out: list[str] = []
        last = 0
        for m in _MD_LINK_RE.finditer(segment):
            before = segment[last : m.start()]
            if before:
                out.append(_xml_escape(before))
            label = _xml_escape(m.group(1).strip())
            url = _xml_escape(m.group(2).strip())
            out.append(f'<a href="{url}">{label}</a>')
            last = m.end()
        tail = segment[last:]
        if tail:
            out.append(_xml_escape(tail))
        return "".join(out)

    parts = _IMATH_TOKEN_RE.split(text)
    rendered: list[str] = []
    for part in parts:
        if not part:
            continue
        if _IMATH_TOKEN_RE.fullmatch(part):
            entry = imath_map.get(part)
            if entry:
                fb = str(entry.get("text") or entry.get("typst") or "").strip()
                rendered.append(f"<code>{_xml_escape(fb)}</code>" if fb else "")
        else:
            rendered.append(_escape_links(part))
    return "".join(rendered)


class EPUBExporter:
    """Packages translated DocumentIR + staged images into a valid EPUB 3 archive."""

    def _effective_text(self, block: ContentBlock) -> tuple[str, bool]:
        if block.translated_text and block.translated_text.strip():
            txt = normalize_myanmar_unicode_canonical(
                block.translated_text.strip(),
                block_type=block.block_type,
            )
            return txt, False
        if block.translation_status == "skipped":
            return (block.source_text or "").strip(), False
        raw = (block.source_text or "").strip()
        return normalize_myanmar_unicode_canonical(raw, block_type=block.block_type), bool(raw)

    def _check_completeness(
        self,
        ir: DocumentIR,
        chapter_id: str | None = None,
    ) -> dict[str, Any]:
        blocks = [b for b in ir.blocks if chapter_id is None or b.chapter_id == chapter_id]
        incomplete_statuses = {"pending", "in_progress", "failed"}
        by_chapter: dict[str, dict[str, int]] = {}
        total_incomplete = 0
        for b in blocks:
            if b.translation_status in incomplete_statuses:
                total_incomplete += 1
                entry = by_chapter.setdefault(
                    b.chapter_id, {"pending": 0, "in_progress": 0, "failed": 0}
                )
                entry[b.translation_status] = entry.get(b.translation_status, 0) + 1
        return {
            "is_complete": total_incomplete == 0,
            "incomplete_blocks": total_incomplete,
            "incomplete_chapters": by_chapter,
            "scope": chapter_id or "full_book",
        }

    def _stage_image(
        self,
        asset_path: str,
        images_dir: Path,
        workspace: Path,
        staged_names: dict[Path, str],
    ) -> tuple[str, str] | None:
        """Stage an image into OEBPS/images/ safely and return (rel_filename, media_type)."""
        if not asset_path:
            return None
        src = Path(asset_path)
        if src.suffix.lower() not in _ALLOWED_IMAGE_SUFFIXES:
            logger.warning("Rejected non-image asset path %r", asset_path)
            return None
        try:
            src_resolved = src.resolve(strict=True)
        except OSError:
            return None
        if not src_resolved.is_file():
            return None

        allowed_roots = (
            workspace.resolve(),
            (_REPO_ROOT / "workspace").resolve(),
            Path(tempfile.gettempdir()).resolve(),
        )
        if not any(src_resolved.is_relative_to(root) for root in allowed_roots):
            logger.warning("Rejected image asset outside allowed roots: %s", src_resolved)
            return None

        if src_resolved in staged_names:
            fname = staged_names[src_resolved]
        else:
            images_dir.mkdir(parents=True, exist_ok=True)
            base_name = re.sub(r"[^A-Za-z0-9._\-]", "_", src_resolved.name)
            fname = base_name
            idx = 1
            while (images_dir / fname).exists():
                fname = f"{src_resolved.stem}_{idx}{src_resolved.suffix}"
                idx += 1
            shutil.copy2(src_resolved, images_dir / fname)
            staged_names[src_resolved] = fname

        mtype, _ = mimetypes.guess_type(fname)
        if not mtype:
            mtype = "image/jpeg" if fname.lower().endswith((".jpg", ".jpeg")) else "image/png"
        return fname, mtype

    def _derive_book_title(self, ir: DocumentIR, blocks: list[ContentBlock]) -> str:
        if ir.translated_title and ir.translated_title.strip():
            return re.sub(r"\s+", " ", ir.translated_title).strip()
        for blk in blocks[:12]:
            fmt = blk.formatting or {}
            if fmt.get("is_document_title") and blk.translated_text and blk.translated_text.strip():
                return re.sub(r"\s+", " ", blk.translated_text).strip()
        raw_title = (ir.title or "").strip()
        norm_raw = re.sub(r"[\s_\-]+", " ", raw_title).strip().lower()
        if raw_title:
            for blk in blocks[:25]:
                if blk.block_type in ("heading", "paragraph") and blk.translated_text and blk.translated_text.strip():
                    src_clean = re.sub(r"[\s_\-—]+", " ", blk.source_text or "").strip().lower()
                    if src_clean and (src_clean == norm_raw or norm_raw in src_clean):
                        return re.sub(r"\s+", " ", blk.translated_text).strip()
            if not _GENERIC_TITLE_RE.match(raw_title):
                return raw_title
        stem = Path(ir.source_path).stem if ir.source_path else ir.doc_id
        return stem or ir.doc_id

    def _chapter_display_title(
        self,
        chapter: ChapterInfo,
        chapter_blocks: list[ContentBlock],
    ) -> str:
        if chapter.translated_title and chapter.translated_title.strip():
            return re.sub(r"\s+", " ", chapter.translated_title).strip()
        norm_ch = re.sub(r"\s+", " ", chapter.title or "").strip().lower()
        if norm_ch:
            for blk in chapter_blocks:
                if blk.block_type != "heading":
                    continue
                src_norm = re.sub(r"\s+", " ", blk.source_text or "").strip().lower()
                if src_norm and (src_norm == norm_ch or norm_ch in src_norm or src_norm in norm_ch):
                    txt = (blk.translated_text or blk.source_text or "").strip()
                    if txt:
                        return re.sub(r"\s+", " ", txt).strip()
        for blk in chapter_blocks:
            if blk.block_type == "heading":
                txt = (blk.translated_text or blk.source_text or "").strip()
                if txt:
                    return re.sub(r"\s+", " ", txt).strip()
        return (chapter.title or chapter.chapter_id).strip()

    def _render_notes_xhtml_section(
        self,
        notes: list[dict[str, Any]],
        heading: str,
        inline_math_by_block: dict[str, list[dict[str, Any]]],
    ) -> tuple[str, int]:
        active = _filter_active_notes(notes)
        if not active:
            return "", 0
        parts = [f"<h1>{_xml_escape(heading)}</h1>"]
        for note in active:
            cat = str(note.get("category") or "translation_note")
            cat_label = CATEGORY_LABELS_MY.get(cat, cat)
            origin = str(note.get("origin") or "")
            confirmed = bool(note.get("confirmed", False))
            pg = note.get("source_page")
            pg_label = f"စာမျက်နှာ {pg}" if pg is not None else "စာမျက်နှာ N/A"
            blk_id = str(note.get("block_id") or "")
            blk_im = inline_math_by_block.get(blk_id) or []

            hdr = cat_label
            if (
                origin == "model_suspected"
                and not confirmed
                and MODEL_SUSPECTED_DISCLAIMER_MY.strip("[]") not in cat_label
            ):
                hdr = f"{hdr} {MODEL_SUSPECTED_DISCLAIMER_MY}"
            hdr = f"{hdr} ({pg_label}, Block: {blk_id})"

            inner: list[str] = [f'<p class="note-title">{_xml_escape(hdr)}</p>']
            src_ex = str(note.get("source_excerpt") or "").strip()
            if src_ex:
                inner.append(f"<p>မူရင်းကိုးကား: {_render_inline_xhtml(src_ex, blk_im)}</p>")
            lit = normalize_myanmar_unicode_canonical(str(note.get("literal_rendering") or "").strip())
            if lit:
                inner.append(f"<p>မူရင်းအတိုင်း ဘာသာပြန်ချက်: {_render_inline_xhtml(lit, blk_im)}</p>")
            n_mm = normalize_myanmar_unicode_canonical(str(note.get("note_burmese") or "").strip())
            if n_mm:
                inner.append(f"<p>မှတ်ချက်: {_render_inline_xhtml(n_mm, blk_im)}</p>")
            sug = normalize_myanmar_unicode_canonical(str(note.get("suggested_term") or "").strip())
            if sug:
                inner.append(f"<p>အကြံပြုဝေါဟာရ: {_render_inline_xhtml(sug, blk_im)}</p>")
            parts.append('<div class="note-box">\n' + "\n".join(inner) + "\n</div>")
        return "\n".join(parts), len(active)

    def _render_chapter_body(
        self,
        blocks: list[ContentBlock],
        images_dir: Path,
        workspace: Path,
        staged_names: dict[Path, str],
        manifest_images: dict[str, tuple[str, str]],
        cover_image_ref: list[str | None],
        stats: dict[str, int],
        *,
        is_cover_chapter: bool = False,
    ) -> str:
        out: list[str] = []
        i = 0
        while i < len(blocks):
            blk = blocks[i]
            btype = blk.block_type
            fmt = blk.formatting or {}
            blk_im = fmt.get("inline_math") if isinstance(fmt.get("inline_math"), list) else None

            if btype in ("header", "footer"):
                i += 1
                continue

            if btype == "heading":
                txt, fb = self._effective_text(blk)
                if fb:
                    stats["untranslated_warnings"] += 1
                if txt:
                    lvl = max(1, min(4, int(fmt.get("heading_level", 2) or 2)))
                    single = re.sub(r"\s+", " ", txt).strip()
                    out.append(f"<h{lvl}>{_render_inline_xhtml(single, blk_im)}</h{lvl}>")
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype in ("image", "figure", "equation"):
                staged = self._stage_image(blk.asset_path or "", images_dir, workspace, staged_names)
                if staged:
                    fname, mtype = staged
                    img_id = f"img_{re.sub(r'[^A-Za-z0-9_]', '_', Path(fname).stem)}"
                    if img_id not in manifest_images:
                        manifest_images[img_id] = (f"images/{fname}", mtype)
                    src_href = str(fmt.get("source_href") or "").lower()
                    if cover_image_ref[0] is None and ("cover" in src_href or is_cover_chapter):
                        cover_image_ref[0] = img_id

                    alt_txt = str(fmt.get("alt_text") or fmt.get("linked_caption") or blk.source_text or fname).strip()
                    figcap_html = ""
                    if i + 1 < len(blocks) and blocks[i + 1].block_type == "caption":
                        cap_blk = blocks[i + 1]
                        cap_txt, cap_fb = self._effective_text(cap_blk)
                        if cap_fb:
                            stats["untranslated_warnings"] += 1
                        if cap_txt:
                            cap_im = (cap_blk.formatting or {}).get("inline_math")
                            figcap_html = f"<figcaption>{_render_inline_xhtml(cap_txt, cap_im)}</figcaption>"
                            stats["blocks_rendered"] += 1
                            i += 1
                    out.append(
                        f'<figure><img src="../images/{_xml_escape(fname)}" alt="{_xml_escape(alt_txt[:220])}"/>{figcap_html}</figure>'
                    )
                    stats["blocks_rendered"] += 1
                    stats["images_embedded"] += 1
                elif btype == "equation":
                    txt, _ = self._effective_text(blk)
                    if txt:
                        out.append(f'<p class="no-indent"><code>{_xml_escape(txt)}</code></p>')
                        stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "caption":
                txt, fb = self._effective_text(blk)
                if fb:
                    stats["untranslated_warnings"] += 1
                if txt:
                    out.append(f'<p class="no-indent"><em>{_render_inline_xhtml(txt, blk_im)}</em></p>')
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "code":
                txt = (blk.source_text or "").strip("\n")
                if txt:
                    out.append(f"<pre><code>{_xml_escape(txt)}</code></pre>")
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "table":
                txt, fb = self._effective_text(blk)
                if fb:
                    stats["untranslated_warnings"] += 1
                rows = _parse_markdown_table(txt)
                if rows:
                    tbl_lines = ["<table>", "<thead><tr>"]
                    for cell in rows[0]:
                        tbl_lines.append(f"<th>{_render_inline_xhtml(cell, blk_im)}</th>")
                    tbl_lines.append("</tr></thead>")
                    if len(rows) > 1:
                        tbl_lines.append("<tbody>")
                        for row in rows[1:]:
                            tbl_lines.append(
                                "<tr>"
                                + "".join(f"<td>{_render_inline_xhtml(c, blk_im)}</td>" for c in row)
                                + "</tr>"
                            )
                        tbl_lines.append("</tbody>")
                    tbl_lines.append("</table>")
                    out.append("\n".join(tbl_lines))
                    stats["blocks_rendered"] += 1
                elif txt:
                    out.append(f"<p>{_render_inline_xhtml(txt, blk_im)}</p>")
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "list":
                txt, fb = self._effective_text(blk)
                if fb:
                    stats["untranslated_warnings"] += 1
                if txt:
                    runs = _parse_list_block_runs(txt)
                    for run in runs:
                        if run["kind"] == "ordered":
                            start_n = int(run["items"][0][0]) if run["items"] else 1
                            ol_items = "\n".join(
                                f'<li value="{num}">{_render_inline_xhtml(body, blk_im)}</li>'
                                for num, body in run["items"]
                            )
                            out.append(f'<ol start="{start_n}">\n{ol_items}\n</ol>')
                        else:
                            ul_items = "\n".join(
                                f"<li>{_render_inline_xhtml(body, blk_im)}</li>"
                                for body in run["items"]
                            )
                            out.append(f"<ul>\n{ul_items}\n</ul>")
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            # Paragraphs / footnotes / citations
            txt, fb = self._effective_text(blk)
            if fb:
                stats["untranslated_warnings"] += 1
            if txt:
                paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()] or [txt]
                rendered_ps: list[str] = []
                for p_part in paras:
                    lines_escaped = "<br/>".join(
                        _render_inline_xhtml(ln.strip(), blk_im)
                        for ln in p_part.splitlines()
                        if ln.strip()
                    )
                    if lines_escaped:
                        rendered_ps.append(f"<p>{lines_escaped}</p>")
                joined = "\n".join(rendered_ps)
                if fmt.get("is_blockquote") or fmt.get("is_callout"):
                    out.append(f"<blockquote>\n{joined}\n</blockquote>")
                else:
                    out.append(joined)
                stats["blocks_rendered"] += 1
            i += 1

        return "\n".join(out)

    @staticmethod
    def _wrap_xhtml(title: str, body_html: str, *, is_cover: bool = False) -> str:
        body_inner = f'<section class="cover-page">\n{body_html}\n</section>' if is_cover else body_html
        return (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<!DOCTYPE html>\n"
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="my" lang="my">\n'
            "<head>\n"
            '  <meta charset="utf-8"/>\n'
            f"  <title>{_xml_escape(title)}</title>\n"
            '  <link rel="stylesheet" type="text/css" href="../styles/book.css"/>\n'
            "</head>\n"
            "<body>\n"
            f"{body_inner}\n"
            "</body>\n"
            "</html>\n"
        )

    def export_epub(
        self,
        ir: DocumentIR,
        output_path: str | Path,
        workspace_dir: str | Path,
        chapter_id: str | None = None,
        allow_partial: bool = False,
        translation_notes: list[Any] | None = None,
        notes_mode: str = "none",
        collision: str = "overwrite",
    ) -> EPUBExportResult:
        """Package translated DocumentIR into an EPUB 3 archive and deliver atomically."""
        mode_norm = (notes_mode or "none").strip().lower()
        if mode_norm not in {"none", "appendix", "chapter-end"}:
            raise ValueError(f"Unsupported notes_mode: {notes_mode!r}")

        completeness = self._check_completeness(ir, chapter_id=chapter_id)
        if not completeness["is_complete"] and not allow_partial:
            raise IncompleteTranslationError(
                f"Refusing to build {'chapter ' + chapter_id if chapter_id else 'full-book'} EPUB: "
                f"{completeness['incomplete_blocks']} translatable block(s) remain unfinished "
                f"across {completeness['incomplete_chapters']}. Pass --allow-partial to override.",
                incomplete_summary=completeness,
            )

        workspace = Path(workspace_dir).expanduser().resolve()
        temp_doc_dir = workspace / "temp" / ir.doc_id / "epub_build"
        if temp_doc_dir.exists():
            shutil.rmtree(temp_doc_dir, ignore_errors=True)
        oebps_dir = temp_doc_dir / "OEBPS"
        xhtml_dir = oebps_dir / "xhtml"
        images_dir = oebps_dir / "images"
        styles_dir = oebps_dir / "styles"
        meta_inf_dir = temp_doc_dir / "META-INF"
        for d in (xhtml_dir, images_dir, styles_dir, meta_inf_dir):
            d.mkdir(parents=True, exist_ok=True)

        (styles_dir / "book.css").write_text(_BOOK_CSS, encoding="utf-8")

        all_blocks = sorted(ir.blocks, key=lambda b: b.order_index)
        ordered_chapters = sorted(ir.chapters, key=lambda c: (c.order_index, c.chapter_id))
        if chapter_id is not None:
            ordered_chapters = [c for c in ordered_chapters if c.chapter_id == chapter_id]

        active_notes = _filter_active_notes(translation_notes, chapter_id=chapter_id) if mode_norm != "none" else []
        inline_math_by_block = {
            b.block_id: list((b.formatting or {}).get("inline_math") or [])
            for b in all_blocks
            if isinstance((b.formatting or {}).get("inline_math"), list) and (b.formatting or {}).get("inline_math")
        }

        stats = {
            "blocks_rendered": 0,
            "images_embedded": 0,
            "untranslated_warnings": 0,
        }
        staged_names: dict[Path, str] = {}
        manifest_images: dict[str, tuple[str, str]] = {}
        cover_image_ref: list[str | None] = [None]
        spine_items: list[tuple[str, str, str]] = []  # (item_id, rel_href, nav_title)
        rendered_note_ids: set[str] = set()
        notes_rendered_total = 0

        blocks_by_ch: dict[str, list[ContentBlock]] = {}
        for b in all_blocks:
            blocks_by_ch.setdefault(b.chapter_id, []).append(b)

        for idx, ch in enumerate(ordered_chapters):
            ch_blocks = blocks_by_ch.get(ch.chapter_id, [])
            is_cov = idx == 0 and ("cover" in (ch.title or "").lower() or any("cover" in str((b.formatting or {}).get("source_href") or "").lower() for b in ch_blocks))
            body_html = self._render_chapter_body(
                ch_blocks,
                images_dir,
                workspace,
                staged_names,
                manifest_images,
                cover_image_ref,
                stats,
                is_cover_chapter=is_cov,
            )
            ch_title = self._chapter_display_title(ch, ch_blocks)
            if not body_html.strip():
                body_html = f"<h1>{_xml_escape(ch_title)}</h1>"

            if mode_norm == "chapter-end" and active_notes:
                ch_notes = [n for n in active_notes if n.get("chapter_id") == ch.chapter_id]
                if ch_notes:
                    n_html, n_cnt = self._render_notes_xhtml_section(
                        ch_notes,
                        "အခန်းမှတ်ချက်များ (Chapter Translation Notes)",
                        inline_math_by_block,
                    )
                    if n_html:
                        body_html += "\n<hr/>\n" + n_html
                        notes_rendered_total += n_cnt
                        rendered_note_ids.update(str(n.get("note_id") or "") for n in ch_notes)

            fname = f"{ch.chapter_id}.xhtml"
            (xhtml_dir / fname).write_text(
                self._wrap_xhtml(ch_title, body_html, is_cover=is_cov),
                encoding="utf-8",
            )
            spine_items.append((f"item_{ch.chapter_id}", f"xhtml/{fname}", ch_title))

        # Cover image fallback to first staged image if none marked on ch_001
        if cover_image_ref[0] is None and manifest_images:
            cover_image_ref[0] = next(iter(manifest_images))

        appendix_notes = (
            active_notes
            if mode_norm == "appendix"
            else (
                [n for n in active_notes if str(n.get("note_id") or "") not in rendered_note_ids]
                if mode_norm == "chapter-end"
                else []
            )
        )
        if appendix_notes:
            app_html, app_cnt = self._render_notes_xhtml_section(
                appendix_notes,
                "ဘာသာပြန် မှတ်ချက်များ (Translation Notes)",
                inline_math_by_block,
            )
            if app_html:
                app_title = "ဘာသာပြန် မှတ်ချက်များ (Translation Notes)"
                (xhtml_dir / "appendix_notes.xhtml").write_text(
                    self._wrap_xhtml(app_title, app_html),
                    encoding="utf-8",
                )
                spine_items.append(("item_appendix_notes", "xhtml/appendix_notes.xhtml", app_title))
                notes_rendered_total += app_cnt

        doc_title = self._derive_book_title(ir, all_blocks)
        epub_meta = (ir.metadata or {}).get("epub_metadata") or {}
        author = str(epub_meta.get("author") or "Unknown Author").strip()
        publisher = str(epub_meta.get("publisher") or "").strip()
        raw_ident = str(epub_meta.get("identifier") or "").strip()
        book_uid = raw_ident if raw_ident else f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, ir.doc_id)}"
        modified_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. nav.xhtml (EPUB 3 navigation)
        nav_li = "\n      ".join(
            f'<li><a href="{_xml_escape(href)}">{_xml_escape(title)}</a></li>'
            for _, href, title in spine_items
        )
        nav_xhtml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<!DOCTYPE html>\n"
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="my" lang="my">\n'
            "<head>\n"
            '  <meta charset="utf-8"/>\n'
            f"  <title>{_xml_escape(doc_title)} — မာတိကာ</title>\n"
            '  <link rel="stylesheet" type="text/css" href="styles/book.css"/>\n'
            "</head>\n"
            "<body>\n"
            '  <nav epub:type="toc" id="toc">\n'
            "    <h1>မာတိကာ (Contents)</h1>\n"
            "    <ol>\n"
            f"      {nav_li}\n"
            "    </ol>\n"
            "  </nav>\n"
            "</body>\n"
            "</html>\n"
        )
        (oebps_dir / "nav.xhtml").write_text(nav_xhtml, encoding="utf-8")

        # 2. toc.ncx (EPUB 2 compatibility)
        ncx_points = "\n    ".join(
            f'<navPoint id="navPoint-{idx}" playOrder="{idx}">'
            f"<navLabel><text>{_xml_escape(title)}</text></navLabel>"
            f'<content src="{_xml_escape(href)}"/>'
            "</navPoint>"
            for idx, (_, href, title) in enumerate(spine_items, start=1)
        )
        toc_ncx = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
            "  <head>\n"
            f'    <meta name="dtb:uid" content="{_xml_escape(book_uid)}"/>\n'
            '    <meta name="dtb:depth" content="1"/>\n'
            '    <meta name="dtb:totalPageCount" content="0"/>\n'
            '    <meta name="dtb:maxPageNumber" content="0"/>\n'
            "  </head>\n"
            f"  <docTitle><text>{_xml_escape(doc_title)}</text></docTitle>\n"
            "  <navMap>\n"
            f"    {ncx_points}\n"
            "  </navMap>\n"
            "</ncx>\n"
        )
        (oebps_dir / "toc.ncx").write_text(toc_ncx, encoding="utf-8")

        # 3. META-INF/container.xml
        container_xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            "  <rootfiles>\n"
            '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            "  </rootfiles>\n"
            "</container>\n"
        )
        (meta_inf_dir / "container.xml").write_text(container_xml, encoding="utf-8")

        # 4. OEBPS/content.opf
        manifest_lines = [
            '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
            '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
            '    <item id="css" href="styles/book.css" media-type="text/css"/>',
        ]
        for img_id, (rel_href, mtype) in manifest_images.items():
            cov_prop = ' properties="cover-image"' if cover_image_ref[0] == img_id else ""
            manifest_lines.append(
                f'    <item id="{_xml_escape(img_id)}" href="{_xml_escape(rel_href)}" media-type="{_xml_escape(mtype)}"{cov_prop}/>'
            )
        for item_id, rel_href, _ in spine_items:
            manifest_lines.append(
                f'    <item id="{_xml_escape(item_id)}" href="{_xml_escape(rel_href)}" media-type="application/xhtml+xml"/>'
            )

        spine_lines = [f'    <itemref idref="{_xml_escape(item_id)}"/>' for item_id, _, _ in spine_items]
        pub_tag = f"\n    <dc:publisher>{_xml_escape(publisher)}</dc:publisher>" if publisher else ""
        cov_meta = (
            f'\n    <meta name="cover" content="{_xml_escape(cover_image_ref[0])}"/>'
            if cover_image_ref[0]
            else ""
        )

        content_opf = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'    <dc:identifier id="bookid">{_xml_escape(book_uid)}</dc:identifier>\n'
            f"    <dc:title>{_xml_escape(doc_title)}</dc:title>\n"
            f"    <dc:creator>{_xml_escape(author)}</dc:creator>\n"
            "    <dc:language>my</dc:language>"
            f"{pub_tag}\n"
            f'    <meta property="dcterms:modified">{modified_iso}</meta>'
            f"{cov_meta}\n"
            "  </metadata>\n"
            "  <manifest>\n"
            + "\n".join(manifest_lines)
            + "\n  </manifest>\n"
            '  <spine toc="ncx">\n'
            + "\n".join(spine_lines)
            + "\n  </spine>\n"
            "</package>\n"
        )
        (oebps_dir / "content.opf").write_text(content_opf, encoding="utf-8")

        # 5. Package ZIP with uncompressed `mimetype` first per OCF spec
        temp_epub = temp_doc_dir / f"{ir.doc_id}.epub"
        with zipfile.ZipFile(temp_epub, "w") as zf:
            zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.write(meta_inf_dir / "container.xml", "META-INF/container.xml", compress_type=zipfile.ZIP_DEFLATED)
            for root_dir, _, files in os.walk(oebps_dir):
                for fn in sorted(files):
                    full_p = Path(root_dir) / fn
                    arcname = "OEBPS/" + full_p.relative_to(oebps_dir).as_posix()
                    zf.write(full_p, arcname, compress_type=zipfile.ZIP_DEFLATED)

        existed_before = Path(output_path).expanduser().resolve().exists()
        delivered_path, sha256 = deliver_epub_atomically(
            temp_epub=temp_epub,
            dest_path=output_path,
            source_path=ir.source_path,
            collision=collision,
        )
        return EPUBExportResult(
            output_path=delivered_path,
            output_pdf_path=delivered_path,
            temp_epub_path=temp_epub,
            sha256=sha256,
            blocks_rendered=stats["blocks_rendered"],
            images_embedded=stats["images_embedded"],
            chapters_written=len(spine_items),
            untranslated_warnings=stats["untranslated_warnings"],
            mode=("chapter" if chapter_id is not None else "full-book"),
            translation_notes_rendered=notes_rendered_total,
            delivery_action=("skipped" if (collision == "skip" and existed_before) else "written"),
        )

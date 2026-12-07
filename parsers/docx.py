"""DOCX document parser using python-docx + direct lxml OOXML traversal.

Extracts structured DocumentIR preserving true reading order across:
- Headings (Title, Subtitle, Heading 1–6) & chapter boundaries
- Paragraphs, inline formatting, hyperlinks, and code blocks
- Ordered & unordered lists (via `w:numPr` + `word/numbering.xml` + style inheritance)
- Tables with merged cells (`w:gridSpan` colspan & `w:vMerge` rowspan) and inline math
- Standalone OMML display equations (`m:oMathPara`) -> `math_mode="typst"`
- Inline OMML equations (`m:oMath`) -> `[[IMATH_NNN]]` + `formatting["inline_math"]`
- Embedded images (`w:drawing`/`a:blip`, legacy `w:pict`/`v:imagedata`), captions,
  and honest embedded OLE object detection (`w:object`/`o:OLEObject`)
- Headers, footers, footnotes (`word/footnotes.xml`), and endnotes (`word/endnotes.xml`)
"""

from __future__ import annotations

import dataclasses
import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import docx
from lxml import etree

from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from parsers.base import (
    BaseParser,
    InspectionReport,
    compute_file_sha256,
    extract_references,
    make_doc_id,
)
from processors.omml import OMML_NS, WORD_NS, convert_omml_element

logger = logging.getLogger(__name__)

# OOXML XML namespaces
_NS = {
    "w": WORD_NS,
    "m": OMML_NS,
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "v": "urn:schemas-microsoft-com:vml",
    "o": "urn:schemas-microsoft-com:office:office",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
}

W = f"{{{WORD_NS}}}"
M = f"{{{OMML_NS}}}"
R = f"{{{_NS['r']}}}"
A = f"{{{_NS['a']}}}"
WP = f"{{{_NS['wp']}}}"
V = f"{{{_NS['v']}}}"
O = f"{{{_NS['o']}}}"
MC = f"{{{_NS['mc']}}}"

_HEADING_STYLE_RE = re.compile(r"^(?:heading|toc)\s*([1-6])$", re.IGNORECASE)
_HEADING_ID_RE = re.compile(r"^heading([1-6])$", re.IGNORECASE)
_CAPTION_PREFIX_RE = re.compile(
    r"^(?:Figure|Fig\.?|Table|Tab\.?|Chart|Diagram|Listing|Algorithm)\s*\d+",
    re.IGNORECASE,
)
_CHAPTER_PATTERN_RE = re.compile(
    r"^(?:Chapter|Part|Module|Unit)\s+(?:\d+|[IVXLCDM]+)\b",
    re.IGNORECASE,
)
_MONO_FONTS: frozenset[str] = frozenset(
    {
        "consolas",
        "courier new",
        "courier",
        "dejavu sans mono",
        "liberation mono",
        "fira code",
        "jetbrains mono",
        "menlo",
        "monaco",
        "source code pro",
        "ubuntu mono",
        "roboto mono",
    }
)
_ORDERED_NUM_FMTS: frozenset[str] = frozenset(
    {
        "decimal",
        "decimalzero",
        "lowerletter",
        "upperletter",
        "lowerroman",
        "upperroman",
        "ordinal",
        "cardinaltext",
    }
)


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[1] if "}" in tag else tag


def _format_ordinal(num: int, num_fmt: str) -> str:
    fmt = (num_fmt or "decimal").lower()
    if fmt == "lowerletter":
        return f"({chr(ord('a') + ((num - 1) % 26))})"
    if fmt == "upperletter":
        return f"({chr(ord('A') + ((num - 1) % 26))})"
    if fmt in {"lowerroman", "upperroman"}:
        vals = [
            (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
            (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
        ]
        n = max(1, num)
        out: list[str] = []
        for v, sym in vals:
            while n >= v:
                out.append(sym)
                n -= v
        roman = "".join(out)
        if fmt == "lowerroman":
            roman = roman.lower()
        return f"{roman}."
    return f"{num}."


def _build_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    norm = [r + [""] * (col_count - len(r)) for r in rows]

    def fmt_row(cells: list[str]) -> str:
        escaped = [c.replace("|", "\\|").replace("\n", " ").strip() for c in cells]
        return "| " + " | ".join(escaped) + " |"

    lines = [fmt_row(norm[0])]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in norm[1:]:
        lines.append(fmt_row(row))
    return "\n".join(lines)


@dataclass
class _ExtractedItem:
    """Intermediate extracted block before final chapter assignment and block_id numbering."""

    block_type: str
    source_text: str
    source_page: int
    asset_path: Optional[str] = None
    formatting: dict[str, Any] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)
    notes: Optional[str] = None
    heading_level: Optional[int] = None
    is_title: bool = False
    is_subtitle: bool = False
    list_key: Optional[tuple[str, str]] = None  # (num_id, list_type) for merging adjacent list items


class _DocxNumberingResolver:
    """Parses `word/numbering.xml` and `word/styles.xml` to classify ordered vs unordered lists."""

    def __init__(self, zf: zipfile.ZipFile) -> None:
        # abstractNumId -> {ilvl: {"numFmt": str, "start": int, "lvlText": str}}
        self._abstract_levels: dict[str, dict[int, dict[str, Any]]] = {}
        # numId -> abstractNumId
        self._num_to_abstract: dict[str, str] = {}
        # styleId -> (numId, ilvl)
        self._style_numpr: dict[str, tuple[str, int]] = {}
        # styleId -> (styleName, basedOnStyleId, outlineLvl)
        self._style_info: dict[str, dict[str, Any]] = {}
        self._counters: dict[tuple[str, int], int] = {}

        self._load_numbering(zf)
        self._load_styles(zf)

    def _load_numbering(self, zf: zipfile.ZipFile) -> None:
        if "word/numbering.xml" not in zf.namelist():
            return
        try:
            root = etree.fromstring(zf.read("word/numbering.xml"))
        except Exception:
            return

        for abs_el in root.findall(f"{W}abstractNum"):
            abs_id = abs_el.get(f"{W}abstractNumId")
            if not abs_id:
                continue
            levels: dict[int, dict[str, Any]] = {}
            for lvl in abs_el.findall(f"{W}lvl"):
                ilvl_str = lvl.get(f"{W}ilvl", "0")
                ilvl = int(ilvl_str) if ilvl_str.isdigit() else 0
                num_fmt_el = lvl.find(f"{W}numFmt")
                start_el = lvl.find(f"{W}start")
                lvl_text_el = lvl.find(f"{W}lvlText")
                num_fmt = num_fmt_el.get(f"{W}val", "decimal") if num_fmt_el is not None else "decimal"
                start_val = start_el.get(f"{W}val", "1") if start_el is not None else "1"
                start_int = int(start_val) if str(start_val).isdigit() else 1
                lvl_text = lvl_text_el.get(f"{W}val", "") if lvl_text_el is not None else ""
                levels[ilvl] = {"numFmt": num_fmt, "start": start_int, "lvlText": lvl_text}
            self._abstract_levels[abs_id] = levels

        for num_el in root.findall(f"{W}num"):
            num_id = num_el.get(f"{W}numId")
            abs_ref = num_el.find(f"{W}abstractNumId")
            if num_id and abs_ref is not None:
                abs_id = abs_ref.get(f"{W}val")
                if abs_id:
                    self._num_to_abstract[num_id] = abs_id

    def _load_styles(self, zf: zipfile.ZipFile) -> None:
        if "word/styles.xml" not in zf.namelist():
            return
        try:
            root = etree.fromstring(zf.read("word/styles.xml"))
        except Exception:
            return

        for style_el in root.findall(f"{W}style"):
            style_id = style_el.get(f"{W}styleId")
            if not style_id:
                continue
            name_el = style_el.find(f"{W}name")
            based_el = style_el.find(f"{W}basedOn")
            ppr = style_el.find(f"{W}pPr")
            outline_lvl: Optional[int] = None
            if ppr is not None:
                ol_el = ppr.find(f"{W}outlineLvl")
                if ol_el is not None:
                    v = ol_el.get(f"{W}val", "")
                    if v.isdigit():
                        outline_lvl = int(v)
                numpr = ppr.find(f"{W}numPr")
                if numpr is not None:
                    nid_el = numpr.find(f"{W}numId")
                    ilvl_el = numpr.find(f"{W}ilvl")
                    if nid_el is not None and nid_el.get(f"{W}val"):
                        ilvl_v = ilvl_el.get(f"{W}val", "0") if ilvl_el is not None else "0"
                        self._style_numpr[style_id] = (
                            nid_el.get(f"{W}val", ""),
                            int(ilvl_v) if ilvl_v.isdigit() else 0,
                        )
            self._style_info[style_id] = {
                "name": name_el.get(f"{W}val", style_id) if name_el is not None else style_id,
                "basedOn": based_el.get(f"{W}val") if based_el is not None else None,
                "outlineLvl": outline_lvl,
            }

    def get_style_name(self, style_id: Optional[str]) -> str:
        if not style_id:
            return ""
        info = self._style_info.get(style_id)
        return info["name"] if info else style_id

    def get_style_outline_level(self, style_id: Optional[str]) -> Optional[int]:
        seen: set[str] = set()
        cur = style_id
        while cur and cur not in seen:
            seen.add(cur)
            info = self._style_info.get(cur)
            if not info:
                break
            if info["outlineLvl"] is not None:
                return int(info["outlineLvl"])
            cur = info["basedOn"]
        return None

    def resolve_list_info(
        self,
        p_el: etree._Element,
        style_id: Optional[str],
    ) -> Optional[dict[str, Any]]:
        """Return list metadata dict if `p_el` is a list item, else None."""
        num_id: Optional[str] = None
        ilvl = 0

        ppr = p_el.find(f"{W}pPr")
        if ppr is not None:
            numpr = ppr.find(f"{W}numPr")
            if numpr is not None:
                nid_el = numpr.find(f"{W}numId")
                ilvl_el = numpr.find(f"{W}ilvl")
                if nid_el is not None:
                    num_id = nid_el.get(f"{W}val")
                if ilvl_el is not None:
                    v = ilvl_el.get(f"{W}val", "0")
                    if v.isdigit():
                        ilvl = int(v)

        # Inherit numPr from style chain if absent directly
        if not num_id and style_id:
            seen: set[str] = set()
            cur = style_id
            while cur and cur not in seen:
                seen.add(cur)
                if cur in self._style_numpr:
                    num_id, ilvl = self._style_numpr[cur]
                    break
                info = self._style_info.get(cur)
                cur = info["basedOn"] if info else None

        style_name_lower = self.get_style_name(style_id).lower()

        if num_id == "0":
            # Explicitly disables numbering
            return None

        num_fmt: Optional[str] = None
        start_val = 1
        if num_id:
            abs_id = self._num_to_abstract.get(num_id)
            if abs_id and abs_id in self._abstract_levels:
                lvl_info = self._abstract_levels[abs_id].get(ilvl) or self._abstract_levels[abs_id].get(0)
                if lvl_info:
                    num_fmt = str(lvl_info.get("numFmt", "decimal"))
                    start_val = int(lvl_info.get("start", 1))

        if not num_id:
            # Fallback to style name for python-docx List Bullet / List Number styles
            if "list bullet" in style_name_lower or style_name_lower.startswith("bullet"):
                num_id = f"style:{style_name_lower}"
                num_fmt = "bullet"
            elif "list number" in style_name_lower or style_name_lower.startswith("number"):
                num_id = f"style:{style_name_lower}"
                num_fmt = "decimal"
            else:
                return None

        if num_fmt is None:
            if "bullet" in style_name_lower:
                num_fmt = "bullet"
            else:
                num_fmt = "decimal"

        is_ordered = num_fmt.lower() in _ORDERED_NUM_FMTS
        list_type = "ordered" if is_ordered else "unordered"

        if is_ordered:
            key = (str(num_id), ilvl)
            if key not in self._counters:
                self._counters[key] = start_val
            else:
                self._counters[key] += 1
            # Reset deeper levels for this num_id
            for deeper_lvl in range(ilvl + 1, 9):
                self._counters.pop((str(num_id), deeper_lvl), None)
            index = self._counters[key]
            prefix = _format_ordinal(index, num_fmt)
        else:
            index = None
            prefix = "-"

        return {
            "num_id": str(num_id),
            "list_type": list_type,
            "list_level": ilvl,
            "list_format": num_fmt,
            "list_index": index,
            "prefix": prefix,
        }


def _load_rels_map(zf: zipfile.ZipFile, rels_path: str) -> dict[str, dict[str, str]]:
    """Parse an OOXML `.rels` file into `{rId: {target, type, target_mode}}`."""
    if rels_path not in zf.namelist():
        return {}
    try:
        root = etree.fromstring(zf.read(rels_path))
    except Exception:
        return {}
    rels: dict[str, dict[str, str]] = {}
    for rel in root:
        if _local(rel.tag) != "Relationship":
            continue
        rid = rel.get("Id")
        if rid:
            rels[rid] = {
                "target": rel.get("Target", ""),
                "type": rel.get("Type", ""),
                "target_mode": rel.get("TargetMode", ""),
            }
    return rels


def _resolve_zip_target(base_dir: str, target: str) -> str:
    """Resolve an OOXML relative target path inside the zip archive."""
    cleaned = target.lstrip("/")
    if target.startswith("/"):
        return cleaned
    parts = [p for p in f"{base_dir}/{cleaned}".split("/") if p and p != "."]
    resolved: list[str] = []
    for part in parts:
        if part == "..":
            if resolved:
                resolved.pop()
        else:
            resolved.append(part)
    return "/".join(resolved)


def _normalize_image_bytes(raw_bytes: bytes, ext_hint: str, dest_base: Path) -> tuple[Optional[Path], dict[str, Any], Optional[str]]:
    """Normalize embedded DOCX image bytes to Typst-safe PNG/JPG via Pillow.

    Returns `(saved_path, dims_dict, warning_or_none)`.
    """
    ext = (ext_hint or "").lower().lstrip(".")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            # Keep clean RGB JPEG directly; normalize everything else to PNG
            if img.format == "JPEG" and img.mode == "RGB":
                out_path = dest_base.with_suffix(".jpg")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw_bytes)
                return out_path, {"width": width, "height": height, "image_format": "jpeg"}, None

            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
            out_path = dest_base.with_suffix(".png")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_path, format="PNG")
            return out_path, {"width": width, "height": height, "image_format": "png"}, None
    except Exception as exc:
        # Fallback: if raw file is already PNG/JPEG/SVG/GIF, write verbatim; otherwise warn honestly (e.g. WMF/EMF)
        if ext in {"png", "jpg", "jpeg", "svg"}:
            suffix = ".jpg" if ext == "jpeg" else f".{ext}"
            out_path = dest_base.with_suffix(suffix)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw_bytes)
            return out_path, {"image_format": ext}, f"Image saved without Pillow re-encoding ({ext}): {exc}"
        return None, {"image_format": ext or "unknown"}, f"Unsupported vector/OLE image format ({ext or 'unknown'}): {exc}"


class DocxParser(BaseParser):
    """Structured DOCX parser preserving chapters, lists, merged tables, media, notes, and OMML math."""

    def _read_notes_map(
        self,
        zf: zipfile.ZipFile,
        xml_path: str,
        rels_path: str,
        note_tag: str,
    ) -> dict[str, dict[str, Any]]:
        """Parse `word/footnotes.xml` or `word/endnotes.xml` into `{id: {text, inline_math, links}}`."""
        if xml_path not in zf.namelist():
            return {}
        try:
            root = etree.fromstring(zf.read(xml_path))
        except Exception:
            return {}
        rels = _load_rels_map(zf, rels_path)
        notes: dict[str, dict[str, Any]] = {}
        for note_el in root.findall(f"{W}{note_tag}"):
            nid = note_el.get(f"{W}id")
            ntype = (note_el.get(f"{W}type") or "").lower()
            if not nid or ntype in {"separator", "continuationseparator", "continuationnotice"}:
                continue
            try:
                if int(nid) <= 0:
                    continue
            except ValueError:
                pass

            inline_math: list[dict[str, Any]] = []
            links: list[dict[str, str]] = []
            para_texts: list[str] = []
            for p_el in note_el.findall(f"{W}p"):
                ptxt, _, _, _ = self._extract_inline_content(
                    p_el,
                    rels=rels,
                    inline_math=inline_math,
                    links=links,
                )
                if ptxt.strip():
                    para_texts.append(ptxt.strip())

            full_text = "\n".join(para_texts).strip()
            if full_text:
                notes[str(nid)] = {
                    "text": full_text,
                    "inline_math": inline_math,
                    "links": links,
                }
        return notes

    def _extract_inline_content(
        self,
        container_el: etree._Element,
        *,
        rels: dict[str, dict[str, str]],
        inline_math: list[dict[str, Any]],
        links: list[dict[str, str]],
    ) -> tuple[str, list[dict[str, Any]], list[tuple[str, str]], bool]:
        """Extract inline text, OMML tokens, hyperlinks, image refs, and note refs from a paragraph/cell.

        Returns `(text, media_events, note_refs, has_page_break)`.
        `media_events`: list of `{"kind": "image"|"ole", "rid": ..., "alt": ...}`
        `note_refs`: list of `("footnote"|"endnote", note_id)`
        """
        parts: list[str] = []
        media_events: list[dict[str, Any]] = []
        note_refs: list[tuple[str, str]] = []
        has_page_break = False

        def walk(el: etree._Element) -> None:
            nonlocal has_page_break
            for child in el:
                lname = _local(child.tag)
                if not lname:
                    continue
                if lname in {"pPr", "rPr", "bookmarkStart", "bookmarkEnd", "proofErr", "oMathPara"}:
                    continue

                # Handle mc:AlternateContent -> prefer mc:Choice if it has drawing/math, else mc:Fallback
                if child.tag == f"{MC}AlternateContent":
                    choice = child.find(f"{MC}Choice")
                    fallback = child.find(f"{MC}Fallback")
                    target = choice if choice is not None else fallback
                    if target is not None:
                        walk(target)
                    continue

                # Inline OMML equation
                if child.tag == f"{M}oMath":
                    conv = convert_omml_element(child)
                    if conv.math_typst or conv.fallback_text:
                        token = f"[[IMATH_{len(inline_math) + 1:03d}]]"
                        entry: dict[str, Any] = {
                            "token": token,
                            "typst": conv.math_typst,
                            "latex": conv.math_latex,
                            "fallback_text": conv.fallback_text,
                        }
                        if conv.fallback_reason:
                            entry["fallback_reason"] = conv.fallback_reason
                        inline_math.append(entry)
                        parts.append(token)
                    continue

                # Hyperlink
                if child.tag == f"{W}hyperlink":
                    rid = child.get(f"{R}id")
                    anchor = child.get(f"{W}anchor")
                    url = ""
                    if rid and rid in rels:
                        url = rels[rid].get("target", "")
                    elif anchor:
                        url = f"#{anchor}"

                    sub_parts: list[str] = []
                    for sub in child.iter():
                        if sub.tag == f"{W}t" and sub.text:
                            sub_parts.append(sub.text)
                        elif sub.tag == f"{W}tab":
                            sub_parts.append(" ")
                    label = "".join(sub_parts).strip()
                    if url and url.startswith(("http://", "https://", "mailto:")):
                        links.append({"label": label or url, "url": url})
                        if not label or label.strip().rstrip("/") == url.strip().rstrip("/"):
                            parts.append(url)
                        else:
                            parts.append(f"[{label}]({url})")
                    elif label:
                        if url:
                            links.append({"label": label, "url": url})
                        parts.append(label)
                    continue

                # Run (<w:r>)
                if child.tag == f"{W}r":
                    for sub in child:
                        slname = _local(sub.tag)
                        if sub.tag == f"{W}t" and sub.text:
                            parts.append(sub.text)
                        elif sub.tag == f"{W}tab":
                            parts.append("\t")
                        elif sub.tag == f"{W}br":
                            br_type = (sub.get(f"{W}type") or "").lower()
                            if br_type == "page":
                                has_page_break = True
                            else:
                                parts.append("\n")
                        elif sub.tag == f"{W}cr":
                            parts.append("\n")
                        elif sub.tag == f"{W}lastRenderedPageBreak":
                            has_page_break = True
                        elif sub.tag == f"{W}noBreakHyphen":
                            parts.append("-")
                        elif sub.tag == f"{W}softHyphen":
                            pass
                        elif sub.tag == f"{W}footnoteReference":
                            fid = sub.get(f"{W}id")
                            if fid:
                                note_refs.append(("footnote", str(fid)))
                                parts.append(f"[{fid}]")
                        elif sub.tag == f"{W}endnoteReference":
                            eid = sub.get(f"{W}id")
                            if eid:
                                note_refs.append(("endnote", str(eid)))
                                parts.append(f"[{eid}]")
                        elif sub.tag == f"{W}drawing":
                            # Extract DrawingML blip(s)
                            alt_text = ""
                            docpr = sub.find(f".//{WP}docPr")
                            if docpr is not None:
                                alt_text = (docpr.get("descr") or docpr.get("title") or docpr.get("name") or "").strip()
                            for blip in sub.findall(f".//{A}blip"):
                                embed_rid = blip.get(f"{R}embed")
                                link_rid = blip.get(f"{R}link")
                                if embed_rid:
                                    media_events.append({"kind": "image", "rid": embed_rid, "alt": alt_text})
                                elif link_rid:
                                    media_events.append({"kind": "external_image", "rid": link_rid, "alt": alt_text})
                        elif sub.tag == f"{W}object":
                            ole_el = sub.find(f".//{O}OLEObject")
                            prog_id = ole_el.get("ProgID", "OLEObject") if ole_el is not None else "OLEObject"
                            preview_rid = None
                            imgdata = sub.find(f".//{V}imagedata")
                            if imgdata is not None:
                                preview_rid = imgdata.get(f"{R}id")
                            media_events.append(
                                {"kind": "ole", "rid": preview_rid, "prog_id": prog_id, "alt": prog_id}
                            )
                        elif sub.tag == f"{W}pict":
                            for imgdata in sub.findall(f".//{V}imagedata"):
                                rid = imgdata.get(f"{R}id")
                                if rid:
                                    media_events.append(
                                        {"kind": "image", "rid": rid, "alt": (imgdata.get(f"{O}title") or "").strip()}
                                    )
                        elif sub.tag == f"{MC}AlternateContent":
                            choice = sub.find(f"{MC}Choice")
                            fallback = sub.find(f"{MC}Fallback")
                            target = choice if choice is not None else fallback
                            if target is not None:
                                walk(target)
                        elif slname == "sym":
                            ch_code = sub.get(f"{W}char")
                            if ch_code:
                                try:
                                    parts.append(chr(int(ch_code, 16)))
                                except ValueError:
                                    pass
                    continue

                # Insertions / smartTags / field wrappers
                if child.tag in {f"{W}ins", f"{W}smartTag", f"{W}sdt", f"{W}sdtContent"}:
                    walk(child)
                    continue
                # Deletions (<w:del>) are intentionally skipped (tracked deletions)
                if child.tag == f"{W}del":
                    continue

        walk(container_el)
        text = "".join(parts)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text).strip()
        return text, media_events, note_refs, has_page_break

    def _is_code_paragraph(self, p_el: etree._Element, style_name: str) -> bool:
        sl = (style_name or "").lower()
        if any(k in sl for k in ("code", "verbatim", "preformatted", "source text", "console")):
            return True
        runs = p_el.findall(f"{W}r")
        if not runs:
            return False
        text_runs = 0
        mono_runs = 0
        for r in runs:
            t = "".join(x.text or "" for x in r.findall(f"{W}t")).strip()
            if not t:
                continue
            text_runs += 1
            rpr = r.find(f"{W}rPr")
            if rpr is not None:
                rf = rpr.find(f"{W}rFonts")
                if rf is not None:
                    fname = (rf.get(f"{W}ascii") or rf.get(f"{W}hAnsi") or rf.get(f"{W}cs") or "").lower()
                    if fname in _MONO_FONTS:
                        mono_runs += 1
        return text_runs > 0 and mono_runs == text_runs

    def _detect_heading_level(
        self,
        p_el: etree._Element,
        style_id: Optional[str],
        style_name: str,
        num_resolver: _DocxNumberingResolver,
    ) -> tuple[Optional[int], bool, bool]:
        """Return `(heading_level_1_to_6_or_0_for_title, is_title, is_subtitle)`."""
        sname = (style_name or "").strip()
        sid = (style_id or "").strip()
        sl = sname.lower()

        if sl == "title" or sid.lower() == "title":
            return 0, True, False
        if sl == "subtitle" or sid.lower() == "subtitle":
            return None, False, True

        m = _HEADING_STYLE_RE.match(sname)
        if m:
            return int(m.group(1)), False, False
        m2 = _HEADING_ID_RE.match(sid)
        if m2:
            return int(m2.group(1)), False, False

        # Direct outlineLvl on paragraph or inherited from style
        ppr = p_el.find(f"{W}pPr")
        if ppr is not None:
            ol = ppr.find(f"{W}outlineLvl")
            if ol is not None:
                v = ol.get(f"{W}val", "")
                if v.isdigit():
                    lvl = int(v) + 1
                    if 1 <= lvl <= 6:
                        return lvl, False, False

        style_ol = num_resolver.get_style_outline_level(style_id)
        if style_ol is not None and 0 <= style_ol <= 5:
            return style_ol + 1, False, False

        return None, False, False

    def _extract_table(
        self,
        tbl_el: etree._Element,
        *,
        rels: dict[str, dict[str, str]],
        page_num: int,
    ) -> Optional[_ExtractedItem]:
        """Extract a DOCX `<w:tbl>` including `w:gridSpan`, `w:vMerge`, inline OMML, and hyperlinks."""
        trs = tbl_el.findall(f"{W}tr")
        if not trs:
            return None

        inline_math: list[dict[str, Any]] = []
        links: list[dict[str, str]] = []
        has_header_row = False

        # First pass: collect raw row cell entries with gridSpan and vMerge metadata
        raw_grid: list[list[dict[str, Any]]] = []
        for r_idx, tr in enumerate(trs):
            trpr = tr.find(f"{W}trPr")
            if r_idx == 0 and trpr is not None and trpr.find(f"{W}tblHeader") is not None:
                has_header_row = True

            row_entries: list[dict[str, Any]] = []
            col_cursor = 0
            for tc in tr.findall(f"{W}tc"):
                tcpr = tc.find(f"{W}tcPr")
                colspan = 1
                vmerge_state: Optional[str] = None
                if tcpr is not None:
                    gs = tcpr.find(f"{W}gridSpan")
                    if gs is not None:
                        gv = gs.get(f"{W}val", "1")
                        if gv.isdigit() and int(gv) >= 1:
                            colspan = int(gv)
                    vm = tcpr.find(f"{W}vMerge")
                    if vm is not None:
                        vm_val = (vm.get(f"{W}val") or "continue").lower()
                        vmerge_state = "restart" if vm_val == "restart" else "continue"

                # Extract paragraphs inside the cell
                cell_lines: list[str] = []
                for p_el in tc.findall(f"{W}p"):
                    # Handle display math inside a table cell as inline math token
                    for mp in p_el.findall(f"{M}oMathPara"):
                        conv = convert_omml_element(mp)
                        if conv.math_typst or conv.fallback_text:
                            token = f"[[IMATH_{len(inline_math) + 1:03d}]]"
                            entry: dict[str, Any] = {
                                "token": token,
                                "typst": conv.math_typst,
                                "latex": conv.math_latex,
                                "fallback_text": conv.fallback_text,
                            }
                            if conv.fallback_reason:
                                entry["fallback_reason"] = conv.fallback_reason
                            inline_math.append(entry)
                            cell_lines.append(token)
                    ptxt, _, _, _ = self._extract_inline_content(
                        p_el,
                        rels=rels,
                        inline_math=inline_math,
                        links=links,
                    )
                    if ptxt:
                        cell_lines.append(ptxt)

                cell_text = " ".join(cell_lines).strip()
                row_entries.append(
                    {
                        "col": col_cursor,
                        "colspan": colspan,
                        "vmerge": vmerge_state,
                        "text": cell_text,
                    }
                )
                col_cursor += colspan
            raw_grid.append(row_entries)

        max_cols = max((sum(c["colspan"] for c in r) for r in raw_grid), default=0)
        if max_cols == 0:
            return None

        num_rows = len(raw_grid)
        if num_rows >= 2 and not has_header_row:
            # Default to header row = True for standard multi-row DOCX tables per contract
            has_header_row = True

        table_cells: list[list[str]] = [["" for _ in range(max_cols)] for _ in range(num_rows)]
        # Track active anchor cell (row, col, colspan, rowspan) per column for vMerge
        active_vmerge_anchor: dict[int, dict[str, int]] = {}
        spans_by_coord: dict[tuple[int, int], dict[str, int]] = {}

        for r_idx, row_entries in enumerate(raw_grid):
            for cell in row_entries:
                c_idx = cell["col"]
                cs = cell["colspan"]
                vm = cell["vmerge"]
                if c_idx >= max_cols:
                    continue

                if vm == "continue" and c_idx in active_vmerge_anchor:
                    anchor = active_vmerge_anchor[c_idx]
                    anchor["rowspan"] += 1
                    # Covered cell stays empty in table_cells
                    continue

                table_cells[r_idx][c_idx] = cell["text"]
                span_info = {"row": r_idx, "col": c_idx, "colspan": cs, "rowspan": 1}
                spans_by_coord[(r_idx, c_idx)] = span_info

                if vm == "restart":
                    for k in range(c_idx, min(max_cols, c_idx + cs)):
                        active_vmerge_anchor[k] = span_info
                else:
                    for k in range(c_idx, min(max_cols, c_idx + cs)):
                        active_vmerge_anchor.pop(k, None)

        table_spans = [
            s
            for s in sorted(spans_by_coord.values(), key=lambda x: (x["row"], x["col"]))
            if s["colspan"] > 1 or s["rowspan"] > 1
        ]

        md_text = _build_markdown_table(table_cells)
        if not md_text.strip():
            return None

        fmt: dict[str, Any] = {
            "table_cells": table_cells,
            "table_spans": table_spans,
            "has_header_row": has_header_row,
            "table_rows": num_rows,
            "table_cols": max_cols,
        }
        if inline_math:
            fmt["inline_math"] = inline_math
        if links:
            fmt["links"] = links

        return _ExtractedItem(
            block_type="table",
            source_text=md_text,
            source_page=page_num,
            formatting=fmt,
            references=extract_references(md_text),
        )

    def _emit_display_equation(
        self,
        math_el: etree._Element,
        page_num: int,
    ) -> Optional[_ExtractedItem]:
        conv = convert_omml_element(math_el)
        canonical_src = conv.math_latex or conv.fallback_text or conv.math_typst
        if not canonical_src.strip():
            return None

        fmt: dict[str, Any] = {
            "math_mode": "typst" if conv.math_typst else "display",
            "math_typst": conv.math_typst,
            "math_latex": conv.math_latex,
            "math_source_format": "omml",
            "math_fallback_text": conv.fallback_text,
        }
        notes: Optional[str] = None
        if conv.fallback_reason:
            fmt["math_fallback_reason"] = conv.fallback_reason
            notes = conv.fallback_reason

        return _ExtractedItem(
            block_type="equation",
            source_text=canonical_src,
            source_page=page_num,
            formatting=fmt,
            references=extract_references(canonical_src),
            notes=notes,
        )

    def _save_docx_image(
        self,
        zf: zipfile.ZipFile,
        rels: dict[str, dict[str, str]],
        rid: Optional[str],
        assets_dir: Optional[Path],
        img_counter: list[int],
    ) -> tuple[Optional[Path], dict[str, Any], Optional[str]]:
        if not rid or rid not in rels:
            return None, {}, f"Missing relationship for embedded media ({rid})"
        rel = rels[rid]
        if rel.get("target_mode", "").lower() == "external":
            return None, {"external_url": rel.get("target", "")}, f"External linked image not embedded: {rel.get('target', '')}"
        zip_member = _resolve_zip_target("word", rel.get("target", ""))
        if zip_member not in zf.namelist():
            return None, {}, f"Referenced media file missing from DOCX package: {zip_member}"

        img_counter[0] += 1
        if assets_dir is None:
            # Inspection mode: don't write files to disk
            return Path(zip_member), {"image_format": Path(zip_member).suffix.lstrip(".").lower()}, None

        raw_bytes = zf.read(zip_member)
        ext = Path(zip_member).suffix.lstrip(".").lower()
        dest_base = assets_dir / f"docx_img_{img_counter[0]:03d}"
        return _normalize_image_bytes(raw_bytes, ext, dest_base)

    def _parse_docx_internal(
        self,
        source_path: Path,
        assets_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Shared core parser used by both `inspect()` and `extract()`."""
        resolved = source_path.expanduser().resolve()
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"DOCX file not found: {resolved}")

        source_sha256 = compute_file_sha256(resolved)
        doc_id = make_doc_id(resolved, source_sha256)
        file_size = resolved.stat().st_size

        py_doc = docx.Document(str(resolved))
        props = py_doc.core_properties
        metadata: dict[str, Any] = {
            "author": (props.author or "").strip(),
            "subject": (props.subject or "").strip(),
            "keywords": (props.keywords or "").strip(),
            "comments": (props.comments or "").strip(),
            "language": (props.language or "").strip(),
            "created": props.created.isoformat() if props.created else None,
            "modified": props.modified.isoformat() if props.modified else None,
        }
        metadata = {k: v for k, v in metadata.items() if v}

        warnings: list[str] = []
        items: list[_ExtractedItem] = []
        img_counter = [0]
        image_count = 0
        equation_count = 0
        table_count = 0
        ole_count = 0
        page_num = 1

        with zipfile.ZipFile(resolved, "r") as zf:
            num_resolver = _DocxNumberingResolver(zf)
            doc_rels = _load_rels_map(zf, "word/_rels/document.xml.rels")
            footnotes_map = self._read_notes_map(zf, "word/footnotes.xml", "word/_rels/footnotes.xml.rels", "footnote")
            endnotes_map = self._read_notes_map(zf, "word/endnotes.xml", "word/_rels/endnotes.xml.rels", "endnote")
            emitted_notes: set[tuple[str, str]] = set()

            # Headers and footers across sections (deduplicated)
            seen_headers: set[str] = set()
            seen_footers: set[str] = set()
            for hf_name in sorted(zf.namelist()):
                if re.fullmatch(r"word/header\d*\.xml", hf_name):
                    try:
                        hroot = etree.fromstring(zf.read(hf_name))
                        htxt = " ".join(
                            (t.text or "").strip() for t in hroot.findall(f".//{W}t") if (t.text or "").strip()
                        ).strip()
                        if htxt and htxt not in seen_headers:
                            seen_headers.add(htxt)
                            items.append(
                                _ExtractedItem(
                                    block_type="header",
                                    source_text=htxt,
                                    source_page=1,
                                    formatting={"source_part": hf_name},
                                )
                            )
                    except Exception:
                        pass
                elif re.fullmatch(r"word/footer\d*\.xml", hf_name):
                    try:
                        froot = etree.fromstring(zf.read(hf_name))
                        ftxt = " ".join(
                            (t.text or "").strip() for t in froot.findall(f".//{W}t") if (t.text or "").strip()
                        ).strip()
                        if ftxt and ftxt not in seen_footers:
                            seen_footers.add(ftxt)
                            items.append(
                                _ExtractedItem(
                                    block_type="footer",
                                    source_text=ftxt,
                                    source_page=1,
                                    formatting={"source_part": hf_name},
                                )
                            )
                    except Exception:
                        pass

            def process_paragraph(p_el: etree._Element) -> None:
                nonlocal page_num, image_count, equation_count, ole_count

                ppr = p_el.find(f"{W}pPr")
                if ppr is not None and ppr.find(f"{W}pageBreakBefore") is not None and items:
                    page_num += 1

                style_id: Optional[str] = None
                if ppr is not None:
                    ps = ppr.find(f"{W}pStyle")
                    if ps is not None:
                        style_id = ps.get(f"{W}val")
                style_name = num_resolver.get_style_name(style_id)

                # Check for standalone <m:oMathPara> children inside <w:p>
                math_paras = p_el.findall(f"{M}oMathPara")
                inline_math: list[dict[str, Any]] = []
                links: list[dict[str, str]] = []
                text, media_events, note_refs, has_page_break = self._extract_inline_content(
                    p_el,
                    rels=doc_rels,
                    inline_math=inline_math,
                    links=links,
                )

                # Emit any embedded images / OLE objects found in this paragraph
                for ev in media_events:
                    if ev["kind"] == "image":
                        saved_path, dims, warn = self._save_docx_image(
                            zf, doc_rels, ev.get("rid"), assets_dir, img_counter
                        )
                        if warn:
                            warnings.append(warn)
                        if saved_path is not None:
                            image_count += 1
                            fmt = dict(dims)
                            if ev.get("alt"):
                                fmt["alt_text"] = ev["alt"]
                            items.append(
                                _ExtractedItem(
                                    block_type="image",
                                    source_text="",
                                    source_page=page_num,
                                    asset_path=str(saved_path),
                                    formatting=fmt,
                                    notes=warn,
                                )
                            )
                        else:
                            items.append(
                                _ExtractedItem(
                                    block_type="image",
                                    source_text=ev.get("alt") or "[Unsupported embedded image]",
                                    source_page=page_num,
                                    formatting=dims,
                                    notes=warn or "Embedded image could not be decoded",
                                )
                            )
                    elif ev["kind"] == "external_image":
                        warn = f"External linked image skipped (not embedded): {ev.get('rid')}"
                        warnings.append(warn)
                    elif ev["kind"] == "ole":
                        ole_count += 1
                        prog_id = ev.get("prog_id", "OLEObject")
                        warn = f"Embedded OLE object detected ({prog_id}); flagged for manual review."
                        warnings.append(warn)
                        saved_path = None
                        dims: dict[str, Any] = {"ole_object": True, "prog_id": prog_id}
                        if ev.get("rid"):
                            sp, d, w2 = self._save_docx_image(
                                zf, doc_rels, ev.get("rid"), assets_dir, img_counter
                            )
                            if sp is not None:
                                saved_path = sp
                                image_count += 1
                                dims.update(d)
                            if w2:
                                warnings.append(w2)
                        items.append(
                            _ExtractedItem(
                                block_type="image",
                                source_text=f"[Embedded OLE Object: {prog_id}]" if not saved_path else "",
                                source_page=page_num,
                                asset_path=str(saved_path) if saved_path else None,
                                formatting=dims,
                                notes=warn,
                            )
                        )

                # If paragraph contains ONLY a single inline <m:oMath> with no surrounding prose, treat as display equation
                if not math_paras and len(inline_math) == 1 and text.strip() == inline_math[0]["token"]:
                    omath_el = p_el.find(f"{M}oMath")
                    if omath_el is not None:
                        eq_item = self._emit_display_equation(omath_el, page_num)
                        if eq_item is not None:
                            equation_count += 1
                            items.append(eq_item)
                            if has_page_break:
                                page_num += 1
                            return

                # Emit paragraph prose (if non-empty)
                if text:
                    h_lvl, is_title, is_subtitle = self._detect_heading_level(
                        p_el, style_id, style_name, num_resolver
                    )
                    list_info = (
                        None
                        if (h_lvl is not None or is_title)
                        else num_resolver.resolve_list_info(p_el, style_id)
                    )
                    is_caption = (
                        "caption" in style_name.lower()
                        or bool(_CAPTION_PREFIX_RE.match(text))
                        and len(text) <= 280
                        and bool(items)
                        and items[-1].block_type in {"image", "figure", "table", "equation"}
                    )
                    is_code = (
                        h_lvl is None
                        and not list_info
                        and self._is_code_paragraph(p_el, style_name)
                    )

                    fmt: dict[str, Any] = {}
                    if style_name:
                        fmt["docx_style"] = style_name
                    if inline_math:
                        fmt["inline_math"] = inline_math
                    if links:
                        fmt["links"] = links

                    if h_lvl is not None:
                        fmt["heading_level"] = h_lvl if h_lvl > 0 else 1
                        if is_title:
                            fmt["is_title"] = True
                            fmt["is_document_title"] = True
                        items.append(
                            _ExtractedItem(
                                block_type="heading",
                                source_text=text,
                                source_page=page_num,
                                formatting=fmt,
                                references=extract_references(text),
                                heading_level=h_lvl,
                                is_title=is_title,
                            )
                        )
                    elif is_code:
                        items.append(
                            _ExtractedItem(
                                block_type="code",
                                source_text=text,
                                source_page=page_num,
                                formatting=fmt,
                            )
                        )
                    elif is_caption:
                        if items and items[-1].block_type in {"image", "figure", "table"}:
                            fmt["linked_previous_type"] = items[-1].block_type
                        items.append(
                            _ExtractedItem(
                                block_type="caption",
                                source_text=text,
                                source_page=page_num,
                                formatting=fmt,
                                references=extract_references(text),
                            )
                        )
                    elif list_info is not None:
                        prefix = list_info["prefix"]
                        item_line = f"{prefix} {text}" if not text.startswith(prefix) else text
                        fmt["list_type"] = list_info["list_type"]
                        fmt["list_level"] = list_info["list_level"]
                        fmt["list_format"] = list_info["list_format"]
                        if list_info["list_index"] is not None:
                            fmt["list_index"] = list_info["list_index"]
                        items.append(
                            _ExtractedItem(
                                block_type="list",
                                source_text=item_line,
                                source_page=page_num,
                                formatting=fmt,
                                references=extract_references(text),
                                list_key=(list_info["num_id"], list_info["list_type"]),
                            )
                        )
                    else:
                        if is_subtitle:
                            fmt["is_subtitle"] = True
                            fmt["is_document_subtitle"] = True
                        if "quote" in style_name.lower():
                            fmt["is_blockquote"] = True
                        items.append(
                            _ExtractedItem(
                                block_type="paragraph",
                                source_text=text,
                                source_page=page_num,
                                formatting=fmt,
                                references=extract_references(text),
                                is_subtitle=is_subtitle,
                            )
                        )

                # Emit any <m:oMathPara> display equations in this paragraph
                for mp in math_paras:
                    eq_item = self._emit_display_equation(mp, page_num)
                    if eq_item is not None:
                        equation_count += 1
                        items.append(eq_item)

                # Emit referenced footnotes / endnotes immediately after referencing paragraph
                for kind, nid in note_refs:
                    if (kind, nid) in emitted_notes:
                        continue
                    note_dict = (footnotes_map if kind == "footnote" else endnotes_map).get(nid)
                    if note_dict:
                        emitted_notes.add((kind, nid))
                        n_fmt: dict[str, Any] = {"footnote_id": nid, "note_kind": kind}
                        if note_dict["inline_math"]:
                            n_fmt["inline_math"] = note_dict["inline_math"]
                        if note_dict["links"]:
                            n_fmt["links"] = note_dict["links"]
                        items.append(
                            _ExtractedItem(
                                block_type="footnote",
                                source_text=f"[{nid}] {note_dict['text']}",
                                source_page=page_num,
                                formatting=n_fmt,
                                references=extract_references(note_dict["text"]),
                            )
                        )

                if has_page_break:
                    page_num += 1

            def walk_body_container(container: etree._Element) -> None:
                nonlocal equation_count, table_count
                for child in container:
                    if child.tag == f"{W}p":
                        process_paragraph(child)
                    elif child.tag == f"{W}tbl":
                        tbl_item = self._extract_table(child, rels=doc_rels, page_num=page_num)
                        if tbl_item is not None:
                            table_count += 1
                            items.append(tbl_item)
                    elif child.tag in {f"{M}oMathPara", f"{M}oMath"}:
                        eq_item = self._emit_display_equation(child, page_num)
                        if eq_item is not None:
                            equation_count += 1
                            items.append(eq_item)
                    elif child.tag == f"{W}sdt":
                        # Skip Word auto-generated Table of Contents SDTs (exporter rebuilds Burmese TOC)
                        sdt_pr = child.find(f"{W}sdtPr")
                        is_toc_sdt = False
                        if sdt_pr is not None:
                            gal = sdt_pr.find(f".//{W}docPartGallery")
                            if gal is not None and "table of contents" in (gal.get(f"{W}val") or "").lower():
                                is_toc_sdt = True
                        if not is_toc_sdt:
                            sdt_content = child.find(f"{W}sdtContent")
                            if sdt_content is not None:
                                walk_body_container(sdt_content)

            walk_body_container(py_doc.element.body)

            # Append any remaining unreferenced footnotes/endnotes so nothing is silently lost
            for kind, nmap in (("footnote", footnotes_map), ("endnote", endnotes_map)):
                for nid, note_dict in sorted(nmap.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 9999):
                    if (kind, nid) in emitted_notes:
                        continue
                    emitted_notes.add((kind, nid))
                    n_fmt = {"footnote_id": nid, "note_kind": kind}
                    if note_dict["inline_math"]:
                        n_fmt["inline_math"] = note_dict["inline_math"]
                    if note_dict["links"]:
                        n_fmt["links"] = note_dict["links"]
                    items.append(
                        _ExtractedItem(
                            block_type="footnote",
                            source_text=f"[{nid}] {note_dict['text']}",
                            source_page=page_num,
                            formatting=n_fmt,
                            references=extract_references(note_dict["text"]),
                        )
                    )

        # Merge consecutive list items belonging to the same list while preserving IMATH token uniqueness
        merged_items = self._merge_adjacent_list_items(items)

        # Determine document title: core properties -> Title block -> first short frontmatter paragraph -> first Heading 1 -> filename stem
        core_title = (props.title or "").strip()
        # Treat generic Word default titles as empty
        if core_title.lower() in {"word document", "document", "document1", "untitled"}:
            core_title = ""
        title_block_text = next((it.source_text for it in merged_items if it.is_title), "")
        first_h1_idx = next(
            (i for i, it in enumerate(merged_items) if it.heading_level == 1 and not it.is_title),
            None,
        )
        frontmatter_title = ""
        if not core_title and not title_block_text and first_h1_idx is not None and first_h1_idx > 0:
            for it in merged_items[:first_h1_idx]:
                if it.block_type in {"paragraph", "heading"} and it.source_text.strip():
                    cand = it.source_text.strip()
                    if len(cand) <= 140 and "\n" not in cand:
                        frontmatter_title = cand
                        it.is_title = True
                        it.formatting["is_title"] = True
                        it.formatting["is_document_title"] = True
                        break
        first_h1_text = merged_items[first_h1_idx].source_text if first_h1_idx is not None else ""
        doc_title = core_title or title_block_text or frontmatter_title or first_h1_text or resolved.stem

        # Assign chapters & build canonical ContentBlocks
        chapters, blocks, chapter_detection = self._assign_chapters_and_blocks(
            merged_items, doc_title=doc_title
        )

        # Update total page count
        max_page = max((b.source_page or 1 for b in blocks), default=1)
        page_count = max(1, page_num, max_page)

        if ole_count > 0:
            metadata["ole_object_count"] = ole_count
        metadata["chapter_detection"] = chapter_detection

        return {
            "doc_id": doc_id,
            "source_path": str(resolved),
            "source_sha256": source_sha256,
            "file_size_bytes": file_size,
            "title": doc_title,
            "page_count": page_count,
            "chapters": chapters,
            "blocks": blocks,
            "image_count": image_count,
            "equation_count": equation_count,
            "table_count": table_count,
            "metadata": metadata,
            "warnings": warnings,
        }

    @staticmethod
    def _merge_adjacent_list_items(items: list[_ExtractedItem]) -> list[_ExtractedItem]:
        """Group consecutive list items sharing the same `(num_id, list_type)` into clean list blocks."""
        merged: list[_ExtractedItem] = []
        for item in items:
            if (
                item.block_type == "list"
                and item.list_key is not None
                and merged
                and merged[-1].block_type == "list"
                and merged[-1].list_key == item.list_key
            ):
                prev = merged[-1]
                new_text = item.source_text
                # Re-number any inline_math tokens in `item` so tokens stay unique within the merged block
                prev_imaths = list(prev.formatting.get("inline_math") or [])
                curr_imaths = list(item.formatting.get("inline_math") or [])
                if curr_imaths:
                    offset = len(prev_imaths)
                    for idx, im in enumerate(curr_imaths, start=1):
                        old_tok = im["token"]
                        new_tok = f"[[IMATH_{offset + idx:03d}]]"
                        new_text = new_text.replace(old_tok, new_tok, 1)
                        updated_im = dict(im)
                        updated_im["token"] = new_tok
                        prev_imaths.append(updated_im)
                    prev.formatting["inline_math"] = prev_imaths

                prev_links = list(prev.formatting.get("links") or [])
                curr_links = list(item.formatting.get("links") or [])
                if curr_links:
                    prev.formatting["links"] = prev_links + curr_links

                prev.source_text = f"{prev.source_text}\n{new_text}"
                for ref in item.references:
                    if ref not in prev.references:
                        prev.references.append(ref)
            else:
                merged.append(item)
        return merged

    @staticmethod
    def _assign_chapters_and_blocks(
        items: list[_ExtractedItem],
        *,
        doc_title: str,
    ) -> tuple[list[ChapterInfo], list[ContentBlock], dict[str, Any]]:
        """Segment extracted items into chapters and assign canonical block_ids."""
        h1_indices = [
            i for i, it in enumerate(items)
            if it.block_type == "heading" and it.heading_level == 1 and not it.is_title
        ]
        h2_indices = [
            i for i, it in enumerate(items)
            if it.block_type == "heading" and it.heading_level == 2
        ]
        pat_indices = [
            i for i, it in enumerate(items)
            if it.block_type in {"heading", "paragraph"} and _CHAPTER_PATTERN_RE.match(it.source_text or "")
        ]

        if h1_indices:
            split_indices = h1_indices
            detection_source = "docx_heading"
            confidence = 0.92
            ch_level = 1
        elif len(h2_indices) >= 2:
            split_indices = h2_indices
            detection_source = "docx_heading"
            confidence = 0.80
            ch_level = 2
        elif pat_indices:
            split_indices = pat_indices
            detection_source = "heading_pattern"
            confidence = 0.75
            ch_level = 1
        else:
            split_indices = []
            detection_source = "fallback_single"
            confidence = 0.50
            ch_level = 1

        # Build chapter slices: [(chapter_id, title, order_index, start_i, end_i)]
        slices: list[tuple[str, str, int, int, int]] = []
        if not split_indices:
            slices.append(("ch_001", doc_title or "Document", 0, 0, len(items)))
        else:
            first_split = split_indices[0]
            # Check if there is any non-header/footer content before the first chapter heading
            has_frontmatter = any(
                items[i].block_type not in {"header", "footer"} for i in range(0, first_split)
            )
            order_idx = 0
            if first_split > 0 and has_frontmatter:
                slices.append(("ch_000", "Front Matter", order_idx, 0, first_split))
                order_idx += 1
            elif first_split > 0:
                # Attach leading header/footer blocks to ch_001 so no block is orphaned
                split_indices = [0] + split_indices[1:]

            for k, start_i in enumerate(split_indices):
                end_i = split_indices[k + 1] if k + 1 < len(split_indices) else len(items)
                ch_id = f"ch_{k + 1:03d}"
                # Find the heading item for this chapter's title
                ch_title = items[start_i].source_text.strip()
                if items[start_i].block_type in {"header", "footer"}:
                    for j in range(start_i, end_i):
                        if items[j].block_type == "heading":
                            ch_title = items[j].source_text.strip()
                            break
                slices.append((ch_id, ch_title or f"Chapter {k + 1}", order_idx, start_i, end_i))
                order_idx += 1

        chapters: list[ChapterInfo] = []
        blocks: list[ContentBlock] = []
        global_order = 0

        for ch_id, ch_title, ch_order, start_i, end_i in slices:
            ch_items = items[start_i:end_i]
            ch_blocks: list[ContentBlock] = []
            section_counter = 0
            current_section = f"{ch_id}_sec_000"

            for item in ch_items:
                if item.block_type == "heading":
                    section_counter += 1
                    current_section = f"{ch_id}_sec_{section_counter:03d}"

                global_order += 1
                block_id = f"blk_{global_order:05d}"

                # Link caption block to immediately preceding image/table block_id
                fmt = dict(item.formatting)
                if item.block_type == "caption" and "linked_previous_type" in fmt and ch_blocks:
                    fmt["linked_asset_block_id"] = ch_blocks[-1].block_id

                blk = ContentBlock(
                    block_id=block_id,
                    order_index=global_order,
                    block_type=item.block_type,
                    chapter_id=ch_id,
                    section_id=current_section,
                    source_page=item.source_page,
                    source_text=item.source_text,
                    asset_path=item.asset_path,
                    formatting=fmt,
                    references=list(item.references),
                    notes=item.notes,
                )
                ch_blocks.append(blk)
                blocks.append(blk)

            pages = [b.source_page for b in ch_blocks if b.source_page is not None]
            chapters.append(
                ChapterInfo(
                    chapter_id=ch_id,
                    title=ch_title,
                    order_index=ch_order,
                    start_page=min(pages) if pages else 1,
                    end_page=max(pages) if pages else 1,
                    detection_source=detection_source,
                    confidence=confidence,
                    heading_level=ch_level,
                    start_block_id=ch_blocks[0].block_id if ch_blocks else None,
                    end_block_id=ch_blocks[-1].block_id if ch_blocks else None,
                    metadata={"block_count": len(ch_blocks)},
                )
            )

        chapter_detection = {
            "method": detection_source,
            "confidence": confidence,
            "chapter_count": len(chapters),
            "heading_level": ch_level,
        }
        return chapters, blocks, chapter_detection

    def inspect(self, source_path: str | Path) -> InspectionReport:
        """Inspect DOCX structure, headings/chapters, images, tables, and OMML equations."""
        parsed = self._parse_docx_internal(Path(source_path), assets_dir=None)
        chapters_dicts = [
            {
                "chapter_id": ch.chapter_id,
                "title": ch.title,
                "order_index": ch.order_index,
                "start_page": ch.start_page,
                "end_page": ch.end_page,
                "detection_source": ch.detection_source,
                "confidence": ch.confidence,
                "heading_level": ch.heading_level,
            }
            for ch in parsed["chapters"]
        ]
        toc_entries = [
            {
                "level": ch.heading_level,
                "title": ch.title,
                "page": ch.start_page or 1,
            }
            for ch in parsed["chapters"]
            if ch.chapter_id != "ch_000"
        ]

        # Populate all InspectionReport fields compatibly across Phase 2 & Phase 3 parsers/base.py
        field_names = {f.name for f in dataclasses.fields(InspectionReport)}
        kwargs: dict[str, Any] = {
            "source_path": parsed["source_path"],
            "source_sha256": parsed["source_sha256"],
            "source_format": "docx",
            "file_size_bytes": parsed["file_size_bytes"],
            "title": parsed["title"],
            "page_count": parsed["page_count"],
            "pdf_classification": None,
            "has_toc": bool(toc_entries),
            "toc_entries": toc_entries,
            "chapters": chapters_dicts,
            "total_images": parsed["image_count"],
            "ocr_dependent_pages": [],
            "page_stats": [],
            "warnings": parsed["warnings"],
        }
        if "image_count" in field_names:
            kwargs["image_count"] = parsed["image_count"]
        if "equation_count" in field_names:
            kwargs["equation_count"] = parsed["equation_count"]
        if "table_count" in field_names:
            kwargs["table_count"] = parsed["table_count"]
        if "metadata" in field_names:
            kwargs["metadata"] = parsed["metadata"]

        report = InspectionReport(**{k: v for k, v in kwargs.items() if k in field_names})
        return report

    def extract(
        self,
        source_path: str | Path,
        workspace_dir: str | Path,
        pages: list[int] | None = None,
        doc_id: str | None = None,
    ) -> DocumentIR:
        """Extract canonical DocumentIR + normalized visual assets from a DOCX file."""
        resolved = Path(source_path).expanduser().resolve()
        ws = Path(workspace_dir).expanduser().resolve()
        source_sha256 = compute_file_sha256(resolved)
        effective_doc_id = doc_id or make_doc_id(resolved, source_sha256)
        assets_dir = ws / "temp" / effective_doc_id / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        parsed = self._parse_docx_internal(resolved, assets_dir=assets_dir)

        blocks = parsed["blocks"]
        chapters = parsed["chapters"]
        if pages is not None:
            allowed = set(pages)
            blocks = [b for b in blocks if (b.source_page or 1) in allowed]
            kept_ch_ids = {b.chapter_id for b in blocks}
            chapters = [ch for ch in chapters if ch.chapter_id in kept_ch_ids]

        metadata = dict(parsed["metadata"])
        metadata["image_count"] = parsed["image_count"]
        metadata["equation_count"] = parsed["equation_count"]
        metadata["table_count"] = parsed["table_count"]
        if parsed["warnings"]:
            metadata["extraction_warnings"] = parsed["warnings"]

        return DocumentIR(
            doc_id=effective_doc_id,
            source_path=parsed["source_path"],
            source_sha256=parsed["source_sha256"],
            source_format="docx",
            pdf_classification=None,
            title=parsed["title"],
            page_count=parsed["page_count"],
            metadata=metadata,
            chapters=chapters,
            blocks=blocks,
        )

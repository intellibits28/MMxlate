"""EPUB 2/3 inspector and structured DocumentIR extractor using ebooklib + lxml + BeautifulSoup."""

from __future__ import annotations

import io
import posixpath
import re
import warnings
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub
from lxml import etree
from PIL import Image

from engine.ir import ChapterInfo, ContentBlock, DocumentIR
from parsers.base import (
    BaseParser,
    InspectionReport,
    compute_file_sha256,
    extract_references,
    make_doc_id,
)


_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Table|Tab\.?|Diagram|Chart|Scheme|Plate|Algorithm|Listing)\s+\d+(?:\.\d+)?\s*[:\.\-–—]",
    re.IGNORECASE,
)

# Presentation MathML symbol -> (Typst math, LaTeX) mappings
_MATH_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    "α": ("alpha", r"\alpha"),
    "β": ("beta", r"\beta"),
    "γ": ("gamma", r"\gamma"),
    "δ": ("delta", r"\delta"),
    "ε": ("epsilon", r"\epsilon"),
    "ϵ": ("epsilon", r"\epsilon"),
    "ζ": ("zeta", r"\zeta"),
    "η": ("eta", r"\eta"),
    "θ": ("theta", r"\theta"),
    "ϑ": ("theta.alt", r"\vartheta"),
    "ι": ("iota", r"\iota"),
    "κ": ("kappa", r"\kappa"),
    "λ": ("lambda", r"\lambda"),
    "μ": ("mu", r"\mu"),
    "ν": ("nu", r"\nu"),
    "ξ": ("xi", r"\xi"),
    "π": ("pi", r"\pi"),
    "ρ": ("rho", r"\rho"),
    "σ": ("sigma", r"\sigma"),
    "τ": ("tau", r"\tau"),
    "υ": ("upsilon", r"\upsilon"),
    "φ": ("phi", r"\phi"),
    "ϕ": ("phi.alt", r"\varphi"),
    "χ": ("chi", r"\chi"),
    "ψ": ("psi", r"\psi"),
    "ω": ("omega", r"\omega"),
    "Γ": ("Gamma", r"\Gamma"),
    "Δ": ("Delta", r"\Delta"),
    "Θ": ("Theta", r"\Theta"),
    "Λ": ("Lambda", r"\Lambda"),
    "Ξ": ("Xi", r"\Xi"),
    "Π": ("Pi", r"\Pi"),
    "Σ": ("Sigma", r"\Sigma"),
    "Φ": ("Phi", r"\Phi"),
    "Ψ": ("Psi", r"\Psi"),
    "Ω": ("Omega", r"\Omega"),
    "∞": ("infinity", r"\infty"),
    "∂": ("diff", r"\partial"),
    "∇": ("nabla", r"\nabla"),
    "∫": ("integral", r"\int"),
    "∬": ("integral.double", r"\iint"),
    "∮": ("integral.cont", r"\oint"),
    "∑": ("sum", r"\sum"),
    "∏": ("product", r"\prod"),
    "±": ("plus.minus", r"\pm"),
    "∓": ("minus.plus", r"\mp"),
    "×": ("times", r"\times"),
    "÷": ("div", r"\div"),
    "·": ("dot.op", r"\cdot"),
    "⋅": ("dot.op", r"\cdot"),
    "≤": ("<=", r"\le"),
    "≥": (">=", r"\ge"),
    "≠": ("!=", r"\ne"),
    "≈": ("approx", r"\approx"),
    "≡": ("equiv", r"\equiv"),
    "∝": ("prop", r"\propto"),
    "∈": ("in", r"\in"),
    "∉": ("in.not", r"\notin"),
    "⊂": ("subset", r"\subset"),
    "⊆": ("subset.eq", r"\subseteq"),
    "∪": ("union", r"\cup"),
    "∩": ("sect", r"\cap"),
    "∀": ("forall", r"\forall"),
    "∃": ("exists", r"\exists"),
    "→": ("arrow.r", r"\to"),
    "←": ("arrow.l", r"\leftarrow"),
    "↔": ("arrow.l.r", r"\leftrightarrow"),
    "⇒": ("arrow.r.double", r"\Rightarrow"),
    "⇔": ("arrow.l.r.double", r"\Leftrightarrow"),
    "−": ("-", "-"),
    "–": ("-", "-"),
    "′": ("'", "'"),
    "…": ("dots.h", r"\ldots"),
    "⋯": ("dots.c", r"\cdots"),
    "ℝ": ("RR", r"\mathbb{R}"),
    "ℕ": ("NN", r"\mathbb{N}"),
    "ℤ": ("ZZ", r"\mathbb{Z}"),
    "ℂ": ("CC", r"\mathbb{C}"),
    "𝔼": ("EE", r"\mathbb{E}"),
}

_KNOWN_MATH_FUNCS: set[str] = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "ln", "exp", "lim", "min", "max", "sup", "inf",
    "det", "dim", "ker", "deg", "gcd", "arg", "argmin", "argmax", "softmax",
}

_BIG_OP_CHARS: set[str] = {"∫", "∬", "∮", "∑", "∏", "⋃", "⋂"}


def _local_tag(elem: etree._Element) -> str:
    """Return lowercase XML local name without namespace prefix."""
    tag = getattr(elem, "tag", None)
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _normalize_href(href: str) -> str:
    """Normalize an EPUB internal href (strip fragment, unquote, posix normpath)."""
    clean = unquote((href or "").split("#", 1)[0]).strip()
    if not clean:
        return ""
    norm = posixpath.normpath(clean).lstrip("./")
    return norm


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _format_table_markdown(rows: list[list[str]]) -> str:
    """Serialize 2D table rows into Markdown pipe-table text."""
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    if col_count == 0:
        return ""
    norm_rows: list[list[str]] = []
    for r in rows:
        padded = list(r) + [""] * (col_count - len(r))
        norm_rows.append(
            [_collapse_ws(str(c or "")).replace("|", "\\|") for c in padded]
        )
    lines = ["| " + " | ".join(norm_rows[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _math_token_to_typst(text: str, is_ident: bool = False) -> str:
    t = _collapse_ws(text)
    if not t:
        return ""
    if t in _MATH_SYMBOL_MAP:
        return _MATH_SYMBOL_MAP[t][0]
    if is_ident and t.lower() in _KNOWN_MATH_FUNCS:
        return f'op("{t}")' if t not in ("sin", "cos", "tan", "log", "ln", "exp", "lim", "min", "max", "sup", "inf", "det", "dim", "gcd") else t
    if is_ident and len(t) > 1 and t.isalpha():
        return f'"{t}"'
    # Replace embedded Unicode math characters one by one
    out_parts: list[str] = []
    buf = ""
    for ch in t:
        if ch in _MATH_SYMBOL_MAP:
            if buf:
                out_parts.append(buf)
                buf = ""
            out_parts.append(_MATH_SYMBOL_MAP[ch][0])
        else:
            buf += ch
    if buf:
        out_parts.append(buf)
    return " ".join(out_parts)


def _math_token_to_latex(text: str, is_ident: bool = False) -> str:
    t = _collapse_ws(text)
    if not t:
        return ""
    if t in _MATH_SYMBOL_MAP:
        return _MATH_SYMBOL_MAP[t][1]
    if is_ident and t.lower() in _KNOWN_MATH_FUNCS:
        if t in ("sin", "cos", "tan", "log", "ln", "exp", "lim", "min", "max", "sup", "inf", "det", "dim", "gcd"):
            return f"\\{t}"
        return f"\\operatorname{{{t}}}"
    out: list[str] = []
    for ch in t:
        if ch in _MATH_SYMBOL_MAP:
            out.append(_MATH_SYMBOL_MAP[ch][1] + " ")
        else:
            out.append(ch)
    return "".join(out).strip()


def _wrap_typst_group(expr: str) -> str:
    s = expr.strip()
    if not s:
        return "()"
    if re.fullmatch(r"[A-Za-z0-9]+", s) or s in ("alpha", "beta", "gamma", "delta", "theta", "lambda", "mu", "pi", "sigma", "omega", "infinity", "diff", "nabla", "integral", "sum", "product"):
        return s
    if re.fullmatch(r"(?:hat|vec|arrow|overline|tilde|dot)\([^()]+\)", s):
        return s
    if s.startswith("(") and s.endswith(")"):
        return s
    return f"({s})"


def mathml_to_typst_and_latex(math_elem: etree._Element) -> dict[str, Any]:
    """Convert a Presentation MathML `<math>` element into Typst math, LaTeX, and plain text.

    Tracks any unrecognized MathML tags honestly in `unsupported_tags` so callers can
    populate `math_fallback_reason` instead of silently discarding structure.
    """
    unsupported: list[str] = []

    def _conv(el: etree._Element) -> tuple[str, str, str]:
        tag = _local_tag(el)
        children = [c for c in el if isinstance(getattr(c, "tag", None), str)]

        if tag in ("math", "mrow", "mstyle", "mpadded", "mphantom", "merror"):
            if not children:
                txt = _collapse_ws("".join(el.itertext()))
                return _math_token_to_typst(txt), _math_token_to_latex(txt), txt
            parts = [_conv(c) for c in children]
            t_str = " ".join(p[0] for p in parts if p[0]).strip()
            l_str = " ".join(p[1] for p in parts if p[1]).strip()
            p_str = " ".join(p[2] for p in parts if p[2]).strip()
            return t_str, l_str, p_str

        if tag == "semantics":
            tex_ann = ""
            body_child = None
            for c in children:
                ctag = _local_tag(c)
                if ctag == "annotation":
                    enc = (c.get("encoding") or "").lower()
                    if "tex" in enc or "latex" in enc:
                        tex_ann = _collapse_ws("".join(c.itertext()))
                elif ctag != "annotation-xml" and body_child is None:
                    body_child = c
            if body_child is not None:
                t_str, l_str, p_str = _conv(body_child)
                return t_str, (tex_ann or l_str), (p_str or tex_ann)
            return tex_ann, tex_ann, tex_ann

        if tag == "mi":
            raw = _collapse_ws("".join(el.itertext()))
            return _math_token_to_typst(raw, is_ident=True), _math_token_to_latex(raw, is_ident=True), raw

        if tag == "mn":
            raw = _collapse_ws("".join(el.itertext()))
            return raw, raw, raw

        if tag == "mo":
            raw = _collapse_ws("".join(el.itertext()))
            # Typst interprets raw '/' as fraction; keep explicit math slash safe if needed
            if raw == "|":
                return "bar.v", "|", "|"
            return _math_token_to_typst(raw), _math_token_to_latex(raw), raw

        if tag == "mtext":
            raw = _collapse_ws("".join(el.itertext()))
            esc = raw.replace("\\", "\\\\").replace('"', '\\"')
            return (f'"{esc}"' if raw else ""), (f"\\text{{{raw}}}" if raw else ""), raw

        if tag == "mspace":
            return "quad", r"\,", " "

        if tag == "mfrac" and len(children) >= 2:
            nt, nl, np_ = _conv(children[0])
            dt, dl, dp = _conv(children[1])
            return f"({nt})/({dt})", f"\\frac{{{nl}}}{{{dl}}}", f"({np_})/({dp})"

        if tag == "msup" and len(children) >= 2:
            bt, bl, bp = _conv(children[0])
            st, sl, sp = _conv(children[1])
            return f"{_wrap_typst_group(bt)}^{_wrap_typst_group(st)}", f"{{{bl}}}^{{{sl}}}", f"{bp}^{sp}"

        if tag == "msub" and len(children) >= 2:
            bt, bl, bp = _conv(children[0])
            st, sl, sp = _conv(children[1])
            return f"{_wrap_typst_group(bt)}_{_wrap_typst_group(st)}", f"{{{bl}}}_{{{sl}}}", f"{bp}_{sp}"

        if tag == "msubsup" and len(children) >= 3:
            bt, bl, bp = _conv(children[0])
            subt, subl, subp = _conv(children[1])
            supt, supl, supp = _conv(children[2])
            return (
                f"{_wrap_typst_group(bt)}_{_wrap_typst_group(subt)}^{_wrap_typst_group(supt)}",
                f"{{{bl}}}_{{{subl}}}^{{{supl}}}",
                f"{bp}_{subp}^{supp}",
            )

        if tag == "munder" and len(children) >= 2:
            bt, bl, bp = _conv(children[0])
            ut, ul, up = _conv(children[1])
            raw_base = _collapse_ws("".join(children[0].itertext()))
            if raw_base in _BIG_OP_CHARS or raw_base in ("lim", "min", "max", "sup", "inf", "argmin", "argmax"):
                return f"limits({bt})_{_wrap_typst_group(ut)}", f"{{{bl}}}_{{{ul}}}", f"{bp}_{up}"
            return f"limits({bt})_{_wrap_typst_group(ut)}", f"\\underset{{{ul}}}{{{bl}}}", f"{bp}_{up}"

        if tag == "mover" and len(children) >= 2:
            bt, bl, bp = _conv(children[0])
            ot, ol, op_ = _conv(children[1])
            raw_over = _collapse_ws("".join(children[1].itertext()))
            accent_map = {
                "^": ("hat", r"\hat"),
                "ˆ": ("hat", r"\hat"),
                "→": ("arrow", r"\vec"),
                "¯": ("overline", r"\bar"),
                "‾": ("overline", r"\bar"),
                "~": ("tilde", r"\tilde"),
                "˙": ("dot", r"\dot"),
            }
            if raw_over in accent_map:
                t_fn, l_fn = accent_map[raw_over]
                return f"{t_fn}({bt})", f"{l_fn}{{{bl}}}", f"{bp}"
            return f"limits({bt})^{_wrap_typst_group(ot)}", f"\\overset{{{ol}}}{{{bl}}}", f"{bp}^{op_}"

        if tag == "munderover" and len(children) >= 3:
            bt, bl, bp = _conv(children[0])
            ut, ul, up = _conv(children[1])
            ot, ol, op_ = _conv(children[2])
            return (
                f"limits({bt})_{_wrap_typst_group(ut)}^{_wrap_typst_group(ot)}",
                f"{{{bl}}}_{{{ul}}}^{{{ol}}}",
                f"{bp}_{up}^{op_}",
            )

        if tag == "msqrt":
            parts = [_conv(c) for c in children]
            t_in = " ".join(p[0] for p in parts if p[0])
            l_in = " ".join(p[1] for p in parts if p[1])
            p_in = " ".join(p[2] for p in parts if p[2])
            return f"sqrt({t_in})", f"\\sqrt{{{l_in}}}", f"sqrt({p_in})"

        if tag == "mroot" and len(children) >= 2:
            bt, bl, bp = _conv(children[0])
            it, il, ip = _conv(children[1])
            return f"root({it}, {bt})", f"\\sqrt[{il}]{{{bl}}}", f"root({ip}, {bp})"

        if tag == "mfenced":
            opn = el.get("open", "(")
            cls = el.get("close", ")")
            seps = el.get("separators", ",") or ","
            parts = [_conv(c) for c in children]
            sep = seps[0] if seps else ","
            t_in = f" {sep} ".join(p[0] for p in parts if p[0])
            l_in = f" {sep} ".join(p[1] for p in parts if p[1])
            p_in = f"{sep} ".join(p[2] for p in parts if p[2])
            return f"lr({opn} {t_in} {cls})", f"\\left{opn} {l_in} \\right{cls}", f"{opn}{p_in}{cls}"

        if tag == "mtable":
            t_rows: list[str] = []
            l_rows: list[str] = []
            p_rows: list[str] = []
            for r in children:
                if _local_tag(r) != "mtr":
                    continue
                cells = [_conv(td) for td in r if _local_tag(td) == "mtd"]
                t_rows.append(", ".join(c[0] for c in cells))
                l_rows.append(" & ".join(c[1] for c in cells))
                p_rows.append(", ".join(c[2] for c in cells))
            l_joined = " \\\\ ".join(l_rows)
            return (
                f"mat({'; '.join(t_rows)})",
                f"\\begin{{matrix}} {l_joined} \\end{{matrix}}",
                f"[{'; '.join(p_rows)}]",
            )

        if tag in ("mtr", "mtd"):
            parts = [_conv(c) for c in children]
            return (
                " ".join(p[0] for p in parts if p[0]),
                " ".join(p[1] for p in parts if p[1]),
                " ".join(p[2] for p in parts if p[2]),
            )

        # Fallback for unrecognized MathML elements: record honestly and extract inner text
        if tag and tag not in unsupported:
            unsupported.append(tag)
        if children:
            parts = [_conv(c) for c in children]
            return (
                " ".join(p[0] for p in parts if p[0]),
                " ".join(p[1] for p in parts if p[1]),
                " ".join(p[2] for p in parts if p[2]),
            )
        raw = _collapse_ws("".join(el.itertext()))
        return _math_token_to_typst(raw), _math_token_to_latex(raw), raw

    typst_expr, latex_expr, plain_expr = _conv(math_elem)
    result: dict[str, Any] = {
        "math_typst": typst_expr.strip(),
        "math_latex": latex_expr.strip(),
        "plain_text": plain_expr.strip(),
        "unsupported_tags": unsupported,
    }
    if unsupported:
        result["math_fallback_reason"] = f"Unsupported MathML element(s): {', '.join(unsupported)}"
    return result


def _parse_xhtml_tree(raw_bytes: bytes) -> etree._Element | None:
    """Parse EPUB XHTML preserving XML/MathML/SVG tags, falling back to BeautifulSoup."""
    try:
        parser = etree.XMLParser(recover=True, remove_comments=True, resolve_entities=False)
        root = etree.fromstring(raw_bytes, parser=parser)
        if root is not None:
            return root
    except Exception:
        pass
    try:
        soup = BeautifulSoup(raw_bytes, "lxml-xml")
        xml_str = str(soup)
        parser = etree.XMLParser(recover=True, remove_comments=True)
        return etree.fromstring(xml_str.encode("utf-8"), parser=parser)
    except Exception:
        return None


def _save_normalized_media(
    raw_bytes: bytes,
    orig_name: str,
    assets_dir: Path,
    stem: str,
) -> tuple[str, int, int] | None:
    """Save EPUB raster/SVG image into Typst-safe PNG, JPEG, or SVG under `assets_dir`."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(orig_name).suffix.lower()

    if ext == ".svg" or raw_bytes.lstrip()[:5].lower() in (b"<svg ", b"<?xml"):
        if b"<svg" in raw_bytes[:2048].lower():
            out_path = assets_dir / f"{stem}.svg"
            out_path.write_bytes(raw_bytes)
            return str(out_path), 0, 0

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w < 16 or h < 16:
                return None
            fmt = (img.format or "").upper()
            mode = img.mode
            if fmt in ("PNG", "JPEG") and mode in ("RGB", "RGBA", "L", "LA") and ext in (".png", ".jpg", ".jpeg"):
                out_ext = ".png" if fmt == "PNG" else ".jpg"
                out_path = assets_dir / f"{stem}{out_ext}"
                out_path.write_bytes(raw_bytes)
                return str(out_path), w, h

            # Normalize CMYK, WebP, GIF, palette, TIFF, BMP -> Typst-safe PNG
            converted = img.convert("RGBA" if "A" in mode or mode == "P" else "RGB")
            out_path = assets_dir / f"{stem}.png"
            converted.save(str(out_path), format="PNG")
            return str(out_path), w, h
    except Exception:
        return None


class EPUBParser(BaseParser):
    """EPUB 2/3 inspector and extractor built on ebooklib, lxml, and Pillow."""

    def _read_book(self, src: Path) -> epub.EpubBook:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return epub.read_epub(str(src), options={"ignore_ncx": False})

    def _extract_metadata(self, book: epub.EpubBook, src: Path) -> dict[str, Any]:
        def _first_dc(field_name: str) -> str:
            vals = book.get_metadata("DC", field_name)
            if vals:
                v = str(vals[0][0] or "").strip()
                if v:
                    return v
            return ""

        title = _first_dc("title") or src.stem
        return {
            "title": title,
            "author": _first_dc("creator"),
            "language": _first_dc("language"),
            "publisher": _first_dc("publisher"),
            "identifier": _first_dc("identifier"),
            "description": _first_dc("description"),
        }

    def _extract_toc_map(
        self, book: epub.EpubBook
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str, int]]]:
        """Extract ordered TOC entries and href -> (title, level) lookup from NCX + NAV."""
        toc_entries: list[dict[str, Any]] = []
        href_map: dict[str, tuple[str, int]] = {}

        def _walk_toc(nodes: Any, level: int = 1) -> None:
            if not nodes:
                return
            for node in nodes:
                if isinstance(node, epub.Link):
                    title = _collapse_ws(node.title or "")
                    href = _normalize_href(node.href or "")
                    if title:
                        toc_entries.append({"level": level, "title": title, "href": href})
                        if href and href not in href_map:
                            href_map[href] = (title, level)
                elif isinstance(node, tuple) and len(node) == 2:
                    sec, children = node
                    if isinstance(sec, (epub.Section, epub.Link)):
                        title = _collapse_ws(getattr(sec, "title", "") or "")
                        href = _normalize_href(getattr(sec, "href", "") or "")
                        if title:
                            toc_entries.append({"level": level, "title": title, "href": href})
                            if href and href not in href_map:
                                href_map[href] = (title, level)
                    _walk_toc(children, level + 1)

        _walk_toc(book.toc, 1)

        # Also inspect EPUB 3 NAV XHTML if book.toc was sparse/empty
        if not href_map:
            for item in book.get_items_of_type(ebooklib.ITEM_NAVIGATION):
                tree = _parse_xhtml_tree(item.get_content())
                if tree is None:
                    continue
                nav_base = posixpath.dirname(item.get_name() or "")
                for nav in tree.iter():
                    if _local_tag(nav) != "nav":
                        continue
                    etype = " ".join(str(v) for k, v in nav.attrib.items() if k.endswith("type") or k == "role").lower()
                    if etype and "toc" not in etype:
                        continue
                    for a in nav.iter():
                        if _local_tag(a) != "a":
                            continue
                        raw_href = a.get("href") or ""
                        title = _collapse_ws("".join(a.itertext()))
                        if not raw_href or not title:
                            continue
                        joined = _normalize_href(posixpath.join(nav_base, raw_href))
                        toc_entries.append({"level": 1, "title": title, "href": joined})
                        if joined and joined not in href_map:
                            href_map[joined] = (title, 1)

        return toc_entries, href_map

    def _is_pure_nav_doc(self, item: Any, tree: etree._Element | None) -> bool:
        """Detect standalone EPUB3 navigation TOC XHTML files that shouldn't become chapters."""
        if item.get_type() == ebooklib.ITEM_NAVIGATION:
            return True
        name_l = (item.get_name() or "").lower()
        if tree is None:
            return False
        has_toc_nav = False
        for el in tree.iter():
            if _local_tag(el) == "nav":
                for k, v in el.attrib.items():
                    if (k.endswith("type") or k == "role") and "toc" in str(v).lower():
                        has_toc_nav = True
                        break
        if not has_toc_nav:
            return False
        # Pure nav doc has almost no <p> prose outside <nav>
        p_count = sum(1 for el in tree.iter() if _local_tag(el) == "p" and _collapse_ws("".join(el.itertext())))
        return p_count == 0 or name_l.endswith("nav.xhtml")

    def _spine_documents(self, book: epub.EpubBook) -> list[tuple[Any, str, etree._Element]]:
        """Return ordered non-nav spine XHTML documents `(item, normalized_href, xml_root)`."""
        docs: list[tuple[Any, str, etree._Element]] = []
        seen_ids: set[str] = set()
        for spine_entry in book.spine or []:
            item_id = spine_entry[0] if isinstance(spine_entry, tuple) else str(spine_entry)
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            item = book.get_item_with_id(item_id)
            if item is None:
                continue
            if item.get_type() not in (ebooklib.ITEM_DOCUMENT, ebooklib.ITEM_NAVIGATION):
                continue
            tree = _parse_xhtml_tree(item.get_content())
            if tree is None:
                continue
            if self._is_pure_nav_doc(item, tree):
                continue
            href = _normalize_href(item.get_name() or "")
            docs.append((item, href, tree))
        return docs

    def _find_first_heading(self, tree: etree._Element) -> str:
        for el in tree.iter():
            if _local_tag(el) in ("h1", "h2", "h3"):
                txt = _collapse_ws("".join(el.itertext()))
                if txt:
                    return txt
        return ""

    def _resolve_media_bytes(
        self,
        book: epub.EpubBook,
        zip_ref: zipfile.ZipFile | None,
        doc_href: str,
        raw_src: str,
    ) -> tuple[bytes, str] | None:
        """Resolve an `<img src>` path inside the EPUB archive."""
        if not raw_src or raw_src.startswith(("http://", "https://", "data:")):
            return None
        base_dir = posixpath.dirname(doc_href)
        target_rel = _normalize_href(posixpath.join(base_dir, unquote(raw_src)))
        target_base = posixpath.basename(target_rel)

        # 1. Exact ebooklib lookup
        item = book.get_item_with_href(target_rel)
        if item is not None:
            return item.get_content(), item.get_name() or target_rel

        # 2. Suffix/basename match across book items
        for candidate in book.get_items():
            cname = _normalize_href(candidate.get_name() or "")
            if cname == target_rel or cname.endswith("/" + target_rel) or (target_base and posixpath.basename(cname) == target_base):
                if candidate.get_type() in (ebooklib.ITEM_IMAGE, ebooklib.ITEM_COVER, ebooklib.ITEM_UNKNOWN):
                    return candidate.get_content(), cname

        # 3. Direct zipfile fallback
        if zip_ref is not None:
            for zname in zip_ref.namelist():
                zn = _normalize_href(zname)
                if zn == target_rel or zn.endswith("/" + target_rel) or (target_base and posixpath.basename(zn) == target_base):
                    return zip_ref.read(zname), zname
        return None

    def inspect(self, source_path: str | Path) -> InspectionReport:
        src = Path(source_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Source EPUB not found: {src}")

        source_sha256 = compute_file_sha256(src)
        file_size = src.stat().st_size
        book = self._read_book(src)
        meta = self._extract_metadata(book, src)
        toc_entries, href_map = self._extract_toc_map(book)
        spine_docs = self._spine_documents(book)

        chapters: list[dict[str, Any]] = []
        total_images = 0
        total_equations = 0
        total_tables = 0
        page_stats: list[dict[str, Any]] = []
        warnings_list: list[str] = []

        for idx, (_item, href, tree) in enumerate(spine_docs, start=1):
            body = None
            for el in tree.iter():
                if _local_tag(el) == "body":
                    body = el
                    break
            scope = body if body is not None else tree

            imgs = sum(1 for el in scope.iter() if _local_tag(el) in ("img", "svg"))
            eqs = sum(1 for el in scope.iter() if _local_tag(el) == "math")
            tbls = sum(1 for el in scope.iter() if _local_tag(el) == "table")
            text = _collapse_ws("".join(scope.itertext()))
            total_images += imgs
            total_equations += eqs
            total_tables += tbls

            # Determine chapter title & detection provenance
            if href in href_map:
                ch_title, ch_level = href_map[href]
                det_src, conf = "toc", 0.95
            else:
                # Try matching by basename if EPUB prefix differs
                matched = None
                for kh, val in href_map.items():
                    if kh.endswith("/" + href) or href.endswith("/" + kh) or posixpath.basename(kh) == posixpath.basename(href):
                        matched = val
                        break
                if matched:
                    ch_title, ch_level = matched
                    det_src, conf = "toc", 0.95
                else:
                    h_title = self._find_first_heading(scope)
                    if h_title:
                        ch_title, ch_level = h_title, 1
                        det_src, conf = "heading_pattern", 0.80
                    else:
                        ch_title, ch_level = f"Section {idx}", 1
                        det_src, conf = "epub_spine", 0.70

            chapters.append(
                {
                    "chapter_id": f"ch_{idx:03d}",
                    "title": ch_title,
                    "order_index": idx - 1,
                    "start_page": idx,
                    "end_page": idx,
                    "page_count": 1,
                    "detection_source": det_src,
                    "confidence": conf,
                    "heading_level": ch_level,
                    "metadata": {"source_href": href},
                }
            )
            page_stats.append(
                {
                    "page": idx,
                    "source_href": href,
                    "char_count": len(re.sub(r"\s+", "", text)),
                    "word_count": len(text.split()),
                    "image_count": imgs,
                    "equation_count": eqs,
                    "table_count": tbls,
                    "classification": "epub",
                    "ocr_needed": False,
                }
            )

        if not spine_docs:
            warnings_list.append("EPUB spine contained no readable XHTML content documents.")

        return InspectionReport(
            source_path=str(src),
            source_sha256=source_sha256,
            source_format="epub",
            file_size_bytes=file_size,
            title=meta["title"],
            page_count=len(spine_docs),
            pdf_classification=None,
            has_toc=bool(toc_entries),
            toc_entries=[
                {"level": e["level"], "title": e["title"], "page": idx + 1, "href": e["href"]}
                for idx, e in enumerate(toc_entries)
            ],
            chapters=chapters,
            total_images=total_images,
            image_count=total_images,
            equation_count=total_equations,
            table_count=total_tables,
            ocr_dependent_pages=[],
            page_stats=page_stats,
            warnings=warnings_list,
            metadata=meta,
        )

    def _extract_inline_content(
        self,
        elem: etree._Element,
        imath_counter: list[int],
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
        """Extract text from an XHTML element preserving inline MathML (`[[IMATH_NNN]]`), links, and code."""
        inline_math: list[dict[str, Any]] = []
        links: list[dict[str, str]] = []
        parts: list[str] = []

        def _walk(node: etree._Element) -> None:
            tag = _local_tag(node)

            if tag == "math":
                imath_counter[0] += 1
                token = f"[[IMATH_{imath_counter[0]:03d}]]"
                conv = mathml_to_typst_and_latex(node)
                entry: dict[str, Any] = {
                    "token": token,
                    "typst": conv["math_typst"],
                    "latex": conv["math_latex"],
                    "fallback_text": conv["plain_text"],
                    "source_format": "mathml",
                }
                if conv.get("math_fallback_reason"):
                    entry["fallback_reason"] = conv["math_fallback_reason"]
                inline_math.append(entry)
                parts.append(f" {token} ")
                return

            if tag == "br":
                parts.append("\x00BR\x00")
                return

            if tag == "code":
                code_txt = _collapse_ws("".join(node.itertext()))
                if code_txt:
                    parts.append(f" `{code_txt}` ")
                return

            if tag == "a":
                href = (node.get("href") or "").strip()
                # Collect link label recursively in case it holds math/formatting
                sub_parts_start = len(parts)
                if node.text:
                    parts.append(node.text)
                for c in node:
                    if isinstance(getattr(c, "tag", None), str):
                        _walk(c)
                    if c.tail:
                        parts.append(c.tail)
                label = _collapse_ws("".join(parts[sub_parts_start:]))
                if href.startswith(("http://", "https://", "mailto:")):
                    links.append({"text": label, "url": href})
                    # Replace raw label with Markdown link so URL survives translation verbatim
                    if label and href not in label:
                        parts[sub_parts_start:] = [f"[{label}]({href})"]
                return

            if tag in ("img", "svg"):
                return

            if node.text:
                parts.append(node.text)
            for child in node:
                if isinstance(getattr(child, "tag", None), str):
                    _walk(child)
                if child.tail:
                    parts.append(child.tail)

        _walk(elem)
        raw = "".join(parts)
        # In XHTML, source newlines are whitespace; only explicit <br> creates line breaks
        segments = [_collapse_ws(seg) for seg in raw.split("\x00BR\x00")]
        text = "\n".join(seg for seg in segments if seg).strip()
        return text, inline_math, links

    def _parse_html_table(
        self,
        table_el: etree._Element,
        imath_counter: list[int],
    ) -> tuple[list[list[str]], list[dict[str, int]], bool, list[dict[str, Any]], list[dict[str, str]]]:
        """Parse an HTML `<table>` preserving `colspan`/`rowspan` and inline math."""
        tr_elements: list[etree._Element] = []
        has_thead = False
        for child in table_el:
            ctag = _local_tag(child)
            if ctag == "thead":
                has_thead = True
                tr_elements.extend(c for c in child if _local_tag(c) == "tr")
            elif ctag in ("tbody", "tfoot"):
                tr_elements.extend(c for c in child if _local_tag(c) == "tr")
            elif ctag == "tr":
                tr_elements.append(child)

        if not tr_elements:
            return [], [], False, [], []

        grid: list[list[str]] = []
        occupied: dict[tuple[int, int], bool] = {}
        spans: list[dict[str, int]] = []
        all_imath: list[dict[str, Any]] = []
        all_links: list[dict[str, str]] = []
        first_row_all_th = True

        for r_idx, tr in enumerate(tr_elements):
            row_cells: list[str] = []
            c_idx = 0
            cell_els = [c for c in tr if _local_tag(c) in ("td", "th")]
            if r_idx == 0 and cell_els:
                first_row_all_th = all(_local_tag(c) == "th" for c in cell_els)

            for cell_el in cell_els:
                while occupied.get((r_idx, c_idx)):
                    row_cells.append("")
                    c_idx += 1

                try:
                    colspan = max(1, int(cell_el.get("colspan") or 1))
                except ValueError:
                    colspan = 1
                try:
                    rowspan = max(1, int(cell_el.get("rowspan") or 1))
                except ValueError:
                    rowspan = 1

                cell_txt, c_imath, c_links = self._extract_inline_content(cell_el, imath_counter)
                all_imath.extend(c_imath)
                all_links.extend(c_links)

                row_cells.append(cell_txt)
                if colspan > 1 or rowspan > 1:
                    spans.append(
                        {"row": r_idx, "col": c_idx, "colspan": colspan, "rowspan": rowspan}
                    )

                for dr in range(rowspan):
                    for dc in range(colspan):
                        occupied[(r_idx + dr, c_idx + dc)] = True
                for _ in range(colspan - 1):
                    row_cells.append("")
                c_idx += colspan

            grid.append(row_cells)

        max_cols = max((len(r) for r in grid), default=0)
        if max_cols == 0:
            return [], [], False, [], []
        normalized_grid = [r + [""] * (max_cols - len(r)) for r in grid]
        has_header = has_thead or first_row_all_th
        return normalized_grid, spans, has_header, all_imath, all_links

    def extract(
        self,
        source_path: str | Path,
        workspace_dir: str | Path,
        pages: list[int] | None = None,
        doc_id: str | None = None,
    ) -> DocumentIR:
        src = Path(source_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Source EPUB not found: {src}")

        report = self.inspect(src)
        resolved_doc_id = doc_id or make_doc_id(src, report.source_sha256)
        workspace = Path(workspace_dir).expanduser().resolve()
        assets_dir = workspace / "temp" / resolved_doc_id / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        book = self._read_book(src)
        spine_docs = self._spine_documents(book)
        selected_indices = set(pages) if pages else set(range(1, len(spine_docs) + 1))

        blocks: list[ContentBlock] = []
        chapter_infos: list[ChapterInfo] = []
        block_counter = 0
        section_counter = 0
        img_counter = 0
        imath_counter = [0]

        def _next_block_id() -> str:
            nonlocal block_counter
            block_counter += 1
            return f"blk_{block_counter:04d}"

        zip_ref: zipfile.ZipFile | None = None
        try:
            zip_ref = zipfile.ZipFile(str(src), "r")
        except Exception:
            zip_ref = None

        try:
            for spine_idx, (_item, href, tree) in enumerate(spine_docs, start=1):
                if spine_idx not in selected_indices:
                    continue
                ch_spec = report.chapters[spine_idx - 1]
                ch_id = ch_spec["chapter_id"]
                ch_title = ch_spec["title"]
                current_section_id = f"sec_{section_counter:03d}"

                body = None
                for el in tree.iter():
                    if _local_tag(el) == "body":
                        body = el
                        break
                root_scope = body if body is not None else tree

                ch_start_idx = len(blocks)

                def _emit_image_el(
                    img_el: etree._Element,
                    linked_caption: str | None = None,
                ) -> bool:
                    nonlocal img_counter
                    tag = _local_tag(img_el)
                    raw_bytes: bytes | None = None
                    orig_name = "image.png"
                    alt_text = _collapse_ws(img_el.get("alt") or "")

                    if tag == "svg":
                        raw_bytes = etree.tostring(img_el, encoding="utf-8")
                        orig_name = "diagram.svg"
                    else:
                        raw_src = img_el.get("src") or ""
                        resolved = self._resolve_media_bytes(book, zip_ref, href, raw_src)
                        if resolved is not None:
                            raw_bytes, orig_name = resolved

                    if not raw_bytes:
                        return False

                    img_counter += 1
                    saved = _save_normalized_media(
                        raw_bytes=raw_bytes,
                        orig_name=orig_name,
                        assets_dir=assets_dir,
                        stem=f"epub_img_{img_counter:03d}",
                    )
                    if saved is None:
                        return False

                    saved_path, w, h = saved
                    btype = "figure" if linked_caption else "image"
                    fmt: dict[str, Any] = {
                        "source_href": href,
                        "width": w,
                        "height": h,
                        "aspect_ratio": round(w / max(1, h), 4) if h > 0 else 1.0,
                        "source_type": "svg" if saved_path.endswith(".svg") else "raster",
                    }
                    if alt_text:
                        fmt["alt_text"] = alt_text
                    if linked_caption:
                        fmt["linked_caption"] = linked_caption
                    blocks.append(
                        ContentBlock(
                            block_id=_next_block_id(),
                            order_index=len(blocks),
                            block_type=btype,
                            chapter_id=ch_id,
                            section_id=current_section_id,
                            source_page=spine_idx,
                            source_text="",
                            asset_path=saved_path,
                            translated_text=None,
                            formatting=fmt,
                            references=[],
                            translation_status="skipped",
                            validation_status="unchecked",
                            notes=f"Visual asset preserved from EPUB ({fmt['source_type']})",
                        )
                    )
                    return True

                def _emit_display_math(math_el: etree._Element) -> None:
                    conv = mathml_to_typst_and_latex(math_el)
                    src_txt = conv["math_latex"] or conv["plain_text"] or conv["math_typst"]
                    if not src_txt:
                        return
                    fmt: dict[str, Any] = {
                        "math_mode": "typst" if conv["math_typst"] else "display",
                        "math_typst": conv["math_typst"],
                        "math_latex": conv["math_latex"],
                        "math_source_format": "mathml",
                        "source_href": href,
                    }
                    note = "Verbatim MathML display equation preserved"
                    if conv.get("math_fallback_reason"):
                        fmt["math_fallback_reason"] = conv["math_fallback_reason"]
                        note = f"MathML equation preserved with fallback note: {conv['math_fallback_reason']}"
                    blocks.append(
                        ContentBlock(
                            block_id=_next_block_id(),
                            order_index=len(blocks),
                            block_type="equation",
                            chapter_id=ch_id,
                            section_id=current_section_id,
                            source_page=spine_idx,
                            source_text=src_txt,
                            asset_path=None,
                            translated_text=None,
                            formatting=fmt,
                            references=[],
                            translation_status="skipped",
                            validation_status="unchecked",
                            notes=note,
                        )
                    )

                def _walk_body(container: etree._Element) -> None:
                    nonlocal section_counter, current_section_id
                    for child in container:
                        if not isinstance(getattr(child, "tag", None), str):
                            continue
                        tag = _local_tag(child)

                        # Structural wrapper containers: descend in DOM order
                        if tag in ("div", "section", "article", "main", "header", "footer"):
                            epub_type = " ".join(
                                str(v) for k, v in child.attrib.items() if k.endswith("type") or k == "role"
                            ).lower()
                            cls_attr = (child.get("class") or "").lower()
                            if "footnote" in epub_type or "endnote" in epub_type or "footnote" in cls_attr:
                                # Extract inner paragraphs/items as footnotes
                                fn_txt, fn_imath, fn_links = self._extract_inline_content(child, imath_counter)
                                if fn_txt:
                                    fn_fmt: dict[str, Any] = {"source_href": href}
                                    if fn_imath:
                                        fn_fmt["inline_math"] = fn_imath
                                    if fn_links:
                                        fn_fmt["links"] = fn_links
                                    blocks.append(
                                        ContentBlock(
                                            block_id=_next_block_id(),
                                            order_index=len(blocks),
                                            block_type="footnote",
                                            chapter_id=ch_id,
                                            section_id=current_section_id,
                                            source_page=spine_idx,
                                            source_text=fn_txt,
                                            asset_path=None,
                                            translated_text=None,
                                            formatting=fn_fmt,
                                            references=extract_references(fn_txt),
                                            translation_status="pending",
                                            validation_status="unchecked",
                                            notes=None,
                                        )
                                    )
                                continue
                            _walk_body(child)
                            continue

                        if tag == "aside":
                            fn_txt, fn_imath, fn_links = self._extract_inline_content(child, imath_counter)
                            if fn_txt:
                                fn_fmt = {"source_href": href}
                                if fn_imath:
                                    fn_fmt["inline_math"] = fn_imath
                                if fn_links:
                                    fn_fmt["links"] = fn_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="footnote",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=fn_txt,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=fn_fmt,
                                        references=extract_references(fn_txt),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                            h_txt, h_imath, h_links = self._extract_inline_content(child, imath_counter)
                            if h_txt:
                                section_counter += 1
                                current_section_id = f"sec_{section_counter:03d}"
                                level = max(1, min(4, int(tag[1])))
                                h_fmt: dict[str, Any] = {
                                    "heading_level": level,
                                    "source_href": href,
                                }
                                if h_imath:
                                    h_fmt["inline_math"] = h_imath
                                if h_links:
                                    h_fmt["links"] = h_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="heading",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=h_txt,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=h_fmt,
                                        references=extract_references(h_txt),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag == "math":
                            _emit_display_math(child)
                            continue

                        if tag == "figure":
                            cap_el = next((c for c in child.iter() if _local_tag(c) == "figcaption"), None)
                            cap_txt = ""
                            cap_imath: list[dict[str, Any]] = []
                            cap_links: list[dict[str, str]] = []
                            if cap_el is not None:
                                cap_txt, cap_imath, cap_links = self._extract_inline_content(cap_el, imath_counter)
                            visual_els = [c for c in child.iter() if _local_tag(c) in ("img", "svg")]
                            for vel in visual_els:
                                _emit_image_el(vel, linked_caption=cap_txt or None)
                            if cap_txt:
                                c_fmt: dict[str, Any] = {"source_href": href}
                                if cap_imath:
                                    c_fmt["inline_math"] = cap_imath
                                if cap_links:
                                    c_fmt["links"] = cap_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="caption",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=cap_txt,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=c_fmt,
                                        references=extract_references(cap_txt),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag in ("img", "svg"):
                            _emit_image_el(child, linked_caption=None)
                            continue

                        if tag == "pre":
                            code_txt = "".join(child.itertext()).strip("\n")
                            if code_txt.strip():
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="code",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=code_txt,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting={"source_href": href},
                                        references=[],
                                        translation_status="skipped",
                                        validation_status="unchecked",
                                        notes="Verbatim source code preserved",
                                    )
                                )
                            continue

                        if tag in ("ol", "ul"):
                            is_ordered = tag == "ol"
                            try:
                                start_num = int(child.get("start") or 1)
                            except ValueError:
                                start_num = 1
                            li_lines: list[str] = []
                            l_imath: list[dict[str, Any]] = []
                            l_links: list[dict[str, str]] = []
                            item_num = start_num
                            for li in child:
                                if _local_tag(li) != "li":
                                    continue
                                li_txt, ci, cl = self._extract_inline_content(li, imath_counter)
                                if not li_txt:
                                    continue
                                l_imath.extend(ci)
                                l_links.extend(cl)
                                prefix = f"{item_num}. " if is_ordered else "- "
                                li_lines.append(f"{prefix}{_collapse_ws(li_txt)}")
                                item_num += 1
                            if li_lines:
                                list_src = "\n".join(li_lines)
                                l_fmt: dict[str, Any] = {
                                    "list_style": "ordered" if is_ordered else "unordered",
                                    "source_href": href,
                                }
                                if l_imath:
                                    l_fmt["inline_math"] = l_imath
                                if l_links:
                                    l_fmt["links"] = l_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="list",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=list_src,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=l_fmt,
                                        references=extract_references(list_src),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag == "table":
                            grid, spans, has_header, t_imath, t_links = self._parse_html_table(child, imath_counter)
                            if grid:
                                md_tbl = _format_table_markdown(grid)
                                t_fmt: dict[str, Any] = {
                                    "row_count": len(grid),
                                    "col_count": len(grid[0]),
                                    "table_cells": grid,
                                    "table_rows": grid,
                                    "has_header_row": has_header,
                                    "source_href": href,
                                }
                                if spans:
                                    t_fmt["table_spans"] = spans
                                if t_imath:
                                    t_fmt["inline_math"] = t_imath
                                if t_links:
                                    t_fmt["links"] = t_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="table",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=md_tbl,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=t_fmt,
                                        references=extract_references(md_tbl),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag == "blockquote":
                            bq_txt, bq_imath, bq_links = self._extract_inline_content(child, imath_counter)
                            if bq_txt:
                                bq_fmt: dict[str, Any] = {
                                    "is_blockquote": True,
                                    "source_href": href,
                                }
                                if bq_imath:
                                    bq_fmt["inline_math"] = bq_imath
                                if bq_links:
                                    bq_fmt["links"] = bq_links
                                blocks.append(
                                    ContentBlock(
                                        block_id=_next_block_id(),
                                        order_index=len(blocks),
                                        block_type="paragraph",
                                        chapter_id=ch_id,
                                        section_id=current_section_id,
                                        source_page=spine_idx,
                                        source_text=bq_txt,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=bq_fmt,
                                        references=extract_references(bq_txt),
                                        translation_status="pending",
                                        validation_status="unchecked",
                                        notes=None,
                                    )
                                )
                            continue

                        if tag == "p":
                            # Check for standalone display math or standalone image inside <p>
                            child_els = [c for c in child if isinstance(getattr(c, "tag", None), str)]
                            non_ws_outer = _collapse_ws((child.text or "") + "".join(c.tail or "" for c in child_els))
                            if len(child_els) == 1 and not non_ws_outer:
                                only_tag = _local_tag(child_els[0])
                                if only_tag == "math":
                                    _emit_display_math(child_els[0])
                                    continue
                                if only_tag in ("img", "svg"):
                                    _emit_image_el(child_els[0], linked_caption=None)
                                    continue

                            # Extract any embedded images inside <p> before text
                            for sub_img in [c for c in child.iter() if _local_tag(c) in ("img", "svg")]:
                                _emit_image_el(sub_img, linked_caption=None)

                            # Check for explicit <math display="block"> inside <p>
                            block_maths = [
                                c for c in child_els
                                if _local_tag(c) == "math" and (c.get("display") or "").lower() == "block"
                            ]
                            if block_maths and not non_ws_outer:
                                for bm in block_maths:
                                    _emit_display_math(bm)
                                continue

                            p_txt, p_imath, p_links = self._extract_inline_content(child, imath_counter)
                            if not p_txt:
                                continue
                            btype = "caption" if _CAPTION_RE.match(p_txt) else "paragraph"
                            p_fmt: dict[str, Any] = {"source_href": href}
                            if p_imath:
                                p_fmt["inline_math"] = p_imath
                                p_fmt["math_mode"] = "inline"
                            if p_links:
                                p_fmt["links"] = p_links
                            blocks.append(
                                ContentBlock(
                                    block_id=_next_block_id(),
                                    order_index=len(blocks),
                                    block_type=btype,
                                    chapter_id=ch_id,
                                    section_id=current_section_id,
                                    source_page=spine_idx,
                                    source_text=p_txt,
                                    asset_path=None,
                                    translated_text=None,
                                    formatting=p_fmt,
                                    references=extract_references(p_txt),
                                    translation_status="pending",
                                    validation_status="unchecked",
                                    notes=None,
                                )
                            )
                            continue

                _walk_body(root_scope)

                ch_blks = blocks[ch_start_idx:]
                chapter_infos.append(
                    ChapterInfo(
                        chapter_id=ch_id,
                        title=ch_title,
                        translated_title=None,
                        order_index=len(chapter_infos),
                        start_page=spine_idx,
                        end_page=spine_idx,
                        status="pending",
                        detection_source=ch_spec["detection_source"],
                        confidence=float(ch_spec["confidence"]),
                        heading_level=int(ch_spec.get("heading_level", 1)),
                        start_block_id=ch_blks[0].block_id if ch_blks else None,
                        end_block_id=ch_blks[-1].block_id if ch_blks else None,
                        validation_status="unchecked",
                        metadata={
                            "source_href": href,
                            "block_count": len(ch_blks),
                        },
                    )
                )
        finally:
            if zip_ref is not None:
                zip_ref.close()

        primary_src = chapter_infos[0].detection_source if chapter_infos else "epub_spine"
        primary_conf = chapter_infos[0].confidence if chapter_infos else 0.70

        metadata: dict[str, Any] = {
            "epub_metadata": report.metadata,
            "assets_dir": str(assets_dir),
            "has_toc": report.has_toc,
            "ocr_dependent_pages": [],
            "chapter_detection": {
                "source": primary_src,
                "confidence": primary_conf,
                "chapter_count": len(chapter_infos),
                "has_frontmatter": any(c.chapter_id == "ch_000" for c in chapter_infos),
                "ambiguity_notes": [],
            },
            "warnings": report.warnings,
        }

        return DocumentIR(
            doc_id=resolved_doc_id,
            source_path=str(src),
            source_sha256=report.source_sha256,
            source_format="epub",
            pdf_classification=None,
            title=report.title,
            translated_title=None,
            page_count=len(chapter_infos),
            metadata=metadata,
            chapters=chapter_infos,
            blocks=blocks,
        )

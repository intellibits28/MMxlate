"""Typst-based Myanmar Unicode PDF exporter with FUSE-safe atomic delivery."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.ir import ChapterInfo, ContentBlock, DocumentIR, MathStatus, set_math_status
from exporters.override_registry import (
    MATRIX_CALCULUS_SOURCE_SHA256,
    VerifiedOverrideRegistry,
    build_matrix_calculus_override_registry,
    is_valid_sha256,
)
from processors.mathematics import render_equation_crop, wrap_burmese_in_typst_math
from engine.notes import CATEGORY_LABELS_MY, MODEL_SUSPECTED_DISCLAIMER_MY

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}


def get_default_font_paths() -> tuple[str, ...]:
    """Discover Typst font search paths across Termux/Android, Linux, macOS, and Windows."""
    candidates: list[str] = []
    env_fonts = os.environ.get("MMXLATE_FONT_PATHS", "").strip()
    if env_fonts:
        for part in env_fonts.split(os.pathsep):
            if part.strip():
                candidates.append(str(Path(part.strip()).expanduser()))

    repo_fonts = _REPO_ROOT / "fonts"
    if repo_fonts.is_dir():
        candidates.append(str(repo_fonts))

    if os.environ.get("TERMUX_VERSION") or Path("/data/data/com.termux").exists() or Path("/system/fonts").exists():
        candidates.extend([
            "/system/fonts",
            "/data/data/com.termux/files/usr/share/fonts/TTF",
            "/data/data/com.termux/files/usr/share/fonts",
        ])

    if sys.platform == "darwin":
        candidates.extend([
            "/System/Library/Fonts",
            "/Library/Fonts",
            str(Path.home() / "Library" / "Fonts"),
        ])
    elif os.name == "nt":
        win_dir = os.environ.get("WINDIR", "C:/Windows")
        candidates.append(str(Path(win_dir) / "Fonts"))
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(str(Path(local_app) / "Microsoft" / "Windows" / "Fonts"))
    else:
        candidates.extend([
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            str(Path.home() / ".local" / "share" / "fonts"),
            str(Path.home() / ".fonts"),
        ])

    seen: set[str] = set()
    existing: list[str] = []
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        if Path(norm).is_dir():
            existing.append(norm)

    if not existing:
        return ("/system/fonts", "/data/data/com.termux/files/usr/share/fonts/TTF")
    return tuple(existing)


DEFAULT_FONT_PATHS: tuple[str, ...] = get_default_font_paths()

# Max usable content width on A4 (595.28pt) with 2.2cm (62.36pt) left+right margins -> ~470pt
_MAX_CONTENT_WIDTH_PT = 465.0
# Usable printable body height on A4 (841.89pt - 2*62.36pt - header/footer)
_A4_PRINTABLE_BODY_HEIGHT_PT = 695.0
# Slide paired image cap in a4-reflow mode (<= 38% of A4 printable body height -> ~257pt)
_A4_PAIRED_IMAGE_MAX_HEIGHT_RATIO = 0.37

VALID_LAYOUT_MODES = ("preserve-slide", "a4-reflow", "images-separate")

_LIST_BULLET_RE = re.compile(r"^\s*([•◦▪▸►–—\-\*☐☑✓])\s+(.*)$")
_LIST_ORDERED_RE = re.compile(
    r"^\s*(?:"
    r"(?P<num>\d{1,4})(?P<num_sep>[\.\)])|"
    r"\((?P<pnum>\d{1,4})\)|"
    r"(?P<mynum>[၀-၉]{1,4})(?P<mynum_sep>[\.\)])|"
    r"\((?P<pmynum>[၀-၉]{1,4})\)|"
    r"(?P<roman>[ivxIVX]{2,6})(?P<roman_sep>[\.\)])|"
    r"\((?P<proman>[ivxIVX]{2,6})\)|"
    r"(?P<alpha>[a-zA-Z])(?P<alpha_sep>[\.\)])|"
    r"\((?P<palpha>[a-zA-Z])\)"
    r")\s+(?P<body>.+)$"
)
_MD_TABLE_SEP_RE = re.compile(r"^[\s\|\-\:\+]+$")

_GENERIC_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\s*[-–—].*|powerpoint\s+presentation|"
    r"slide\s+\d+|page\s+\d+|\d{4}\.\d{4,5}(?:v\d+)?|[\w\-]+\.pdf)$",
    re.IGNORECASE,
)

_MYANMAR_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

_ROMAN_MAP: dict[str, int] = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _parse_roman(token: str) -> int | None:
    """Parse a valid small Roman numeral (1..399) or return None."""
    s = token.upper()
    if not s or not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_MAP[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 399 else None


def _parse_ordered_list_line(line: str) -> tuple[str, int, str] | None:
    """Parse an ordered list item into `(typst_numbering_pattern, item_number, body_text)`.

    Supports decimal (`4.`, `4)`, `(4)`), Myanmar digits (`၄.`), Roman (`ii.`, `(iv)`),
    and alphabetic (`a)`, `(a)`, `A.`) markers. Returns None if not an ordered list item.
    """
    m = _LIST_ORDERED_RE.match(line)
    if not m:
        return None
    body = m.group("body").strip()
    if not body:
        return None

    if m.group("num") is not None:
        return f"1{m.group('num_sep')}", int(m.group("num")), body
    if m.group("pnum") is not None:
        return "(1)", int(m.group("pnum")), body

    if m.group("mynum") is not None:
        num = int(m.group("mynum").translate(_MYANMAR_DIGIT_TRANS))
        return f"1{m.group('mynum_sep')}", num, body
    if m.group("pmynum") is not None:
        num = int(m.group("pmynum").translate(_MYANMAR_DIGIT_TRANS))
        return "(1)", num, body

    if m.group("roman") is not None:
        tok, sep = m.group("roman"), m.group("roman_sep")
        val = _parse_roman(tok)
        if val is not None:
            pat = ("I" if tok.isupper() else "i") + sep
            return pat, val, body
    if m.group("proman") is not None:
        tok = m.group("proman")
        val = _parse_roman(tok)
        if val is not None:
            pat = "(I)" if tok.isupper() else "(i)"
            return pat, val, body

    if m.group("alpha") is not None:
        ch, sep = m.group("alpha"), m.group("alpha_sep")
        if ch.lower() == "i" and sep == ".":
            return ("I." if ch.isupper() else "i."), 1, body
        base = "A" if ch.isupper() else "a"
        return f"{base}{sep}", ord(ch.lower()) - ord("a") + 1, body
    if m.group("palpha") is not None:
        ch = m.group("palpha")
        base = "A" if ch.isupper() else "a"
        return f"({base})", ord(ch.lower()) - ord("a") + 1, body

    return None


def _is_filename_or_generic_title(title: str, source_path: str) -> bool:
    """Return True when title is empty, generic metadata, or matches the raw filename stem."""
    t = (title or "").strip()
    if not t or len(t) < 2:
        return True
    if source_path:
        stem = Path(source_path).stem.strip()
        norm_t = re.sub(r"[\s_\-]+", " ", t).strip().lower()
        norm_stem = re.sub(r"[\s_\-]+", " ", stem).strip().lower()
        if norm_t == norm_stem:
            return True
    if _GENERIC_TITLE_RE.match(t):
        return True
    if " " not in t and (t.count("_") >= 2 or t.count("-") >= 3):
        return True
    return False


def _parse_list_block_runs(text: str) -> list[dict[str, Any]]:
    """Split a list block's lines into contiguous ordered or unordered runs."""
    runs: list[dict[str, Any]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parsed_ord = _parse_ordered_list_line(ln)
        if parsed_ord is not None:
            numbering, num, body = parsed_ord
            if runs and runs[-1]["kind"] == "ordered" and runs[-1]["numbering"] == numbering:
                runs[-1]["items"].append((num, body))
            else:
                runs.append({"kind": "ordered", "numbering": numbering, "items": [(num, body)]})
            continue

        m_b = _LIST_BULLET_RE.match(ln)
        if m_b is not None:
            marker = m_b.group(1)
            body = m_b.group(2).strip()
            marker_group = marker if marker in ("☐", "☑", "✓") else "•"
            if runs and runs[-1]["kind"] == "unordered" and runs[-1].get("marker", "•") == marker_group:
                runs[-1]["items"].append(body)
            else:
                runs.append({"kind": "unordered", "marker": marker_group, "items": [body]})
            continue

        # Continuation line: attach to previous list item when possible
        if runs:
            if runs[-1]["kind"] == "ordered":
                prev_num, prev_body = runs[-1]["items"][-1]
                runs[-1]["items"][-1] = (prev_num, f"{prev_body} {ln}".strip())
            else:
                runs[-1]["items"][-1] = f"{runs[-1]['items'][-1]} {ln}".strip()
        else:
            runs.append({"kind": "unordered", "items": [ln]})
    return runs


# ---------------------------------------------------------------------------
_VERIFIED_IMATH_TYPST: dict[str, str] = {
    # [[IMATH_354]] — its own stored typst is ALMOST correct: it contains
    # `times.circle`, which is not valid Typst 0.15 (the exporter never
    # compiled it because use_image=true, so the error was latent; neither
    # `times.circle` nor `otimes` exists — the literal Unicode ⊗ does). The
    # crop image is also defective (it captured the next line's "e, we get:"
    # fragment), so native math replaces it.
    "[[IMATH_354]]": 'y = bold(f) ( bold(w) ) dot.op bold(g) ( bold(x) ) = sum_(i)^(n) ( w_(i) x_(i) ) = "sum" ( bold(w) ⊗ bold(x) )',
    # [[IMATH_364]] — Σ^b_{i=a} x_i; its own stored typst is correct.
    "[[IMATH_364]]": "sum_(i = a)^(b) x_(i)",
    # [[IMATH_356]] — the three §8.5 chain-rule formulas. The entry's stored
    # typst is garbled ("d x^(d f) = ...") — do NOT use it. This replacement
    # was read off imath_blk_0399_356.png and the original (p31).
    # CAREFUL (v6 fix): the three columns do NOT all use ∂. Col 1
    # (Single-variable rule) is ordinary d: df/dx = df/du·du/dx — v5 wrongly
    # wrote partial there. Col 3 (Vector rule) needs BOLD vector x and g:
    # ∂/∂𝐱 f(g(𝐱)) = ∂f/∂𝐠·∂𝐠/∂𝐱 — v5 had non-bold x/g. Col 2 uses ∂ with
    # bold 𝐮 and scalar (non-bold) x. Check each cell against original p31.
    "[[IMATH_356]]": "(dif f) / (dif x) = (dif f) / (dif u) (dif u) / (dif x) quad (partial f (u_1, dots.h, u_n)) / (partial x) = (partial f) / (partial bold(u)) (partial bold(u)) / (partial x) quad partial / (partial bold(x)) f (g (bold(x))) = (partial f) / (partial bold(g)) (partial bold(g)) / (partial bold(x))",
    # [[IMATH_301]] (§5, blk_0288) — same dot-product formula and same
    # `times.circle` defect as IMATH_354/370; imath_blk_0288_301.png read:
    # Σ^n_i (w_i x_i) = sum(w ⊗ x).
    "[[IMATH_301]]": 'sum_(i)^(n) ( w_(i) x_(i) ) = "sum" ( bold(w) ⊗ bold(x) )',
    # [[IMATH_370]] (§9 dot product) — stored typst has the same
    # `times.circle` defect as IMATH_354 (not valid Typst 0.15); the image
    # imath_blk_0408_370.png was read: Σ^n_i (w_i x_i) = sum(w ⊗ x).
    "[[IMATH_370]]": 'sum_(i)^(n) ( w_(i) x_(i) ) = "sum" ( bold(w) ⊗ bold(x) )',
    # [[IMATH_372]] / [[IMATH_373]] / [[IMATH_375]] / [[IMATH_377]] (§9
    # differentiation) — stored typst is garbled: the 1D compiler mangled
    # the differential operator (e.g. `d x^(d)` for d/dx, `d f_(d x)^(( x ))`
    # for df(x)/dx). The crop images were read directly:
    # 372 = d/dx, 373 = d/dx f(x), 375 = df(x)/dx,
    # 377 = dy/dx = df(x)/dx = d/dx f(x).
    "[[IMATH_372]]": "dif / (dif x)",
    "[[IMATH_373]]": "dif / (dif x) f (x)",
    "[[IMATH_375]]": "(dif f (x)) / (dif x)",
    "[[IMATH_377]]": "(dif y) / (dif x) = (dif f (x)) / (dif x) = dif / (dif x) f (x)",
    # [[IMATH_236]] (§5, blk_0219) — original p19: "as ∂u2/∂u1 would lead us
    # to believe". The stored typst is doubly wrong: it reads
    # `partial u_(2) / u_(1)` — no ∂ in the denominator AND a bare numerator,
    # so v6 rendered ∂·(u₂/u₁). Fixed: parenthesised numerator, ∂ in both.
    "[[IMATH_236]]": "(partial u_(2)) / (partial u_(1))",
    # [[IMATH_243]] (§5, blk_0227) — original p19: Wikipedia "uses
    # df(x, u1, ..., un)/dx instead" (ordinary d). The stored typst reads
    # `d f (x, u_(1), ..., u_(n)) / d x` — bare numerator and bare
    # denominator, so v6 rendered df·((x, ...)/dx). Fixed with `dif`
    # (upright d, the scalar-d convention of §2/§9) and both sides grouped.
    "[[IMATH_243]]": "(dif f (x, u_(1), dots.h, u_(n))) / (dif x)",
}

_VERIFIED_DISPLAY_MATH: dict[str, str] = {
    # blk_0372 — Jacobian ∂y/∂x, all three matrix forms (verified against eq_blk_0372.png).
    "blk_0372": '(partial bold(y)) / (partial bold(x)) = mat(delim: "[", nabla f_1 (bold(x)); nabla f_2 (bold(x)); dots.v; nabla f_m (bold(x))) = mat(delim: "[", partial / (partial bold(x)) f_1 (bold(x)); partial / (partial bold(x)) f_2 (bold(x)); dots.v; partial / (partial bold(x)) f_m (bold(x))) = mat(delim: "[", (partial f_1 (bold(x))) / (partial x_1), dots.h, (partial f_1 (bold(x))) / (partial x_n); dots.v, dots.h, dots.v; (partial f_m (bold(x))) / (partial x_1), dots.h, (partial f_m (bold(x))) / (partial x_n))',
    # blk_0379 — J_w matrix (verified against eq_blk_0379.png). Operator is the
    # small circle (circle.small), as in the source.
    "blk_0379": 'J_bold(w) = (partial bold(y)) / (partial bold(w)) = mat(delim: "[", partial / (partial w_1) (f_1 (bold(w)) circle.small g_1 (bold(x))), partial / (partial w_2) (f_1 (bold(w)) circle.small g_1 (bold(x))), dots.h, partial / (partial w_n) (f_1 (bold(w)) circle.small g_1 (bold(x))); dots.v, dots.v, dots.h, dots.v; partial / (partial w_1) (f_n (bold(w)) circle.small g_n (bold(x))), partial / (partial w_2) (f_n (bold(w)) circle.small g_n (bold(x))), dots.h, partial / (partial w_n) (f_n (bold(w)) circle.small g_n (bold(x))))',
    # blk_0381 — diag simplification (verified against eq_blk_0381.png).
    "blk_0381": '(partial bold(y)) / (partial bold(w)) = op("diag") (partial / (partial w_1) (f_1 (w_1) circle.small g_1 (x_1)), partial / (partial w_2) (f_2 (w_2) circle.small g_2 (x_2)), dots.h, partial / (partial w_n) (f_n (w_n) circle.small g_n (x_n)))',
}

# blk_0383 — §8.2 operator table (original p30). The original table has no
# ruling lines at all (whitespace-aligned columns only); extraction captured
# it as an equation image. Content verified against eq_blk_0383.png and the
# original: Op | Partial w.r.t. w | Partial w.r.t. x; rows +, -, ⊗, ⊘.
# Rendered as a real Typst #table in the exporter's own table style.
_VERIFIED_TABLE_BLOCKS: dict[str, str] = {
    "blk_0383": """#block(width: 100%, above: 1.35em, below: 1.2em)[#set par(first-line-indent: 0pt, justify: false)
#text(font: ("Noto Sans Myanmar", "DejaVu Sans"), size: 9pt)[
#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.5pt + luma(185),
  inset: 5pt,
  fill: (_, y) => if y == 0 { luma(238) },
  text(weight: "bold")[အော်ပရေတာ (Op)], text(weight: "bold")[w နှင့်စပ်လျဉ်းသော တစ်စိတ်တစ်ပိုင်း ဒယ်ရီဗေးတစ်], text(weight: "bold")[x နှင့်စပ်လျဉ်းသော တစ်စိတ်တစ်ပိုင်း ဒယ်ရီဗေးတစ်],
  $+$, $(partial (bold(w) + bold(x))) / (partial bold(w)) = I$, $(partial (bold(w) + bold(x))) / (partial bold(x)) = I$,
  $-$, $(partial (bold(w) - bold(x))) / (partial bold(w)) = I$, $(partial (bold(w) - bold(x))) / (partial bold(x)) = -I$,
  $⊗$, $(partial (bold(w) ⊗ bold(x))) / (partial bold(w)) = op("diag") (bold(x))$, $(partial (bold(w) ⊗ bold(x))) / (partial bold(x)) = op("diag") (bold(w))$,
  $⊘$, $(partial (bold(w) ⊘ bold(x))) / (partial bold(w)) = op("diag") (dots.h, 1 / x_i, dots.h)$, $(partial (bold(w) ⊘ bold(x))) / (partial bold(x)) = op("diag") (dots.h, -w_i / x_i^2, dots.h)$,
)]]
""",
    # blk_0122 — §4.2 operator table (original p11), the EXPANDED form of the
    # §8.2 table: same 4 rows, but each cell shows the diag(...) expansion.
    # The extractor split the one table into TWO equation blocks by column:
    # blk_0122 holds (Op, Partial w) and blk_0123 holds (Partial x), each
    # image repeating the Op column. Both images were read; this single
    # table recombines them. blk_0123 renders nothing (see
    # _MERGED_INTO_TABLE). `vec(1)` is the ones-vector 1⃗.
    "blk_0122": """#block(width: 100%, above: 1.35em, below: 1.2em)[#set par(first-line-indent: 0pt, justify: false)
#text(font: ("Noto Sans Myanmar", "DejaVu Sans"), size: 9pt)[
#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.5pt + luma(185),
  inset: 5pt,
  fill: (_, y) => if y == 0 { luma(238) },
  text(weight: "bold")[အော်ပရေတာ (Op)], text(weight: "bold")[w နှင့်စပ်လျဉ်းသော တစ်စိတ်တစ်ပိုင်း ဒယ်ရီဗေးတစ်], text(weight: "bold")[x နှင့်စပ်လျဉ်းသော တစ်စိတ်တစ်ပိုင်း ဒယ်ရီဗေးတစ်],
  $+$, $(partial (bold(w) + bold(x))) / (partial bold(w)) = op("diag") (dots.h, (partial (w_i + x_i)) / (partial w_i), dots.h) = op("diag") (vec(1)) = I$, $(partial (bold(w) + bold(x))) / (partial bold(x)) = I$,
  $-$, $(partial (bold(w) - bold(x))) / (partial bold(w)) = op("diag") (dots.h, (partial (w_i - x_i)) / (partial w_i), dots.h) = op("diag") (vec(1)) = I$, $(partial (bold(w) - bold(x))) / (partial bold(x)) = op("diag") (dots.h, (partial (w_i - x_i)) / (partial x_i), dots.h) = op("diag") (-vec(1)) = -I$,
  $⊗$, $(partial (bold(w) ⊗ bold(x))) / (partial bold(w)) = op("diag") (dots.h, (partial (w_i times x_i)) / (partial w_i), dots.h) = op("diag") (bold(x))$, $(partial (bold(w) ⊗ bold(x))) / (partial bold(x)) = op("diag") (bold(w))$,
  $⊘$, $(partial (bold(w) ⊘ bold(x))) / (partial bold(w)) = op("diag") (dots.h, (partial (w_i / x_i)) / (partial w_i), dots.h) = op("diag") (dots.h, 1 / x_i, dots.h)$, $(partial (bold(w) ⊘ bold(x))) / (partial bold(x)) = op("diag") (dots.h, -w_i / x_i^2, dots.h)$,
)]]
""",
    # blk_0399 — §8.5 chain-rule table (original p31). The IR has no table
    # block type: this is a paragraph whose translated text is the three
    # column headers (comma-separated) followed by [[IMATH_356]], the single
    # inline-math image holding all three formulas. The three formulas were
    # read off imath_blk_0399_356.png (see _VERIFIED_IMATH_TYPST) and are
    # split here into one cell each under their Burmese headers.
    # v6: col 1 is dif (single-variable rule, df/dx), col 3 uses bold 𝐱/𝐠 —
    # see the IMATH_356 comment; do not "unify" the three columns to ∂.
    "blk_0399": """#block(width: 100%, above: 1.35em, below: 1.2em)[#set par(first-line-indent: 0pt, justify: false)
#text(font: ("Noto Sans Myanmar", "DejaVu Sans"), size: 9pt)[
#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + luma(185),
  inset: 5pt,
  fill: (_, y) => if y == 0 { luma(238) },
  text(weight: "bold")[ကိန်းရှင်တစ်လုံးတည်း စည်းမျဉ်း], text(weight: "bold")[ကိန်းရှင်တစ်လုံးတည်း စုစုပေါင်း ဒယ်ရီဗေးတစ် စည်းမျဉ်း], text(weight: "bold")[ဗက်တာ စည်းမျဉ်း],
  $(dif f) / (dif x) = (dif f) / (dif u) (dif u) / (dif x)$, $(partial f (u_1, dots.h, u_n)) / (partial x) = (partial f) / (partial bold(u)) (partial bold(u)) / (partial x)$, $partial / (partial bold(x)) f (g (bold(x))) = (partial f) / (partial bold(g)) (partial bold(g)) / (partial bold(x))$,
)]]
""",
    # blk_0080 — §4.1 Jacobian-shape table (original p8). The original is a
    # 3x3 visual grid (corner empty; column headers scalar/vector x, row
    # labels scalar/vector f; cells ∂f/∂x with scalar/bold f and x). The
    # extractor shattered it into label paragraphs + tiny equation fragments
    # (blk_0080–blk_0089), which render in v2 as a broken vertical stack
    # (grey box, misaligned fragments, giant ∂f/∂x). This single table
    # recombines them; blk_0081–blk_0089 render nothing (see
    # _MERGED_INTO_TABLE). Labels use the blocks' own translated text
    # ("စကေလာ (scalar)", "ဗက်တာ (vector)"); cell contents verified
    # against original p8.
    "blk_0080": """#block(width: 100%, above: 1.35em, below: 1.2em)[#set par(first-line-indent: 0pt, justify: false)
#text(font: ("Noto Sans Myanmar", "DejaVu Sans"), size: 9pt)[
#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.5pt + luma(185),
  inset: 5pt,
  align: center + horizon,
  fill: (_, y) => if y == 0 { luma(238) },
  [], align(center, stack(dir: ttb, spacing: 2pt, text(weight: "bold")[စကေလာ (scalar)], $x$)), align(center, stack(dir: ttb, spacing: 2pt, text(weight: "bold")[ဗက်တာ (vector)], $bold(x)$)),
  align(center, stack(dir: ttb, spacing: 2pt, text(weight: "bold")[စကေလာ (scalar)], $f$)), $(partial f) / (partial x)$, $(partial f) / (partial bold(x))$,
  align(center, stack(dir: ttb, spacing: 2pt, text(weight: "bold")[ဗက်တာ (vector)], $bold(f)$)), $(partial bold(f)) / (partial x)$, $(partial bold(f)) / (partial bold(x))$,
)]]
""",
    # blk_0040 — §2 scalar derivative rules table (original p5). The
    # original is a 4-column borderless table (Rule | f(x) | Scalar
    # derivative notation w.r.t. x | Example; 7 rows); extraction flattened
    # it into ONE paragraph (blk_0040) whose notation/example cells are
    # inline-math image crops (imath_blk_0040_017–023, each crop spanning
    # several rows), plus two orphaned equation blocks: blk_0041 ("cf c
    # df/dx", the Multiplication row's f(x)/notation) and blk_0042
    # ("d/dx 3x = 3", its Example). In v2 AND v3 that renders as jumbled
    # flowing text with the two orphan images stranded mid-page (v3 p6).
    # This single #table recombines all three blocks; blk_0041/blk_0042
    # render nothing (see _MERGED_INTO_TABLE). Row labels use the block's
    # own translated text ("ကိန်းသေ (Constant)" etc.); every cell verified
    # against original p5 (PyMuPDF spans: Rule x0=78, f(x) x0=183.5,
    # notation x0=230.8, Example x0=383) and the imath crops read visually.
    # The Product example is faithful to the original's own sloppy form:
    # d/dx x^2 x = x^2 + x2x = 3x^2.
    "blk_0040": """#block(width: 100%, above: 1.35em, below: 1.2em)[#set par(first-line-indent: 0pt, justify: false)
#text(font: ("Noto Sans Myanmar", "DejaVu Sans"), size: 9pt)[
#table(
  columns: (auto, auto, 1fr, 1fr),
  stroke: 0.5pt + luma(185),
  inset: 5pt,
  fill: (_, y) => if y == 0 { luma(238) },
  text(weight: "bold")[စည်းမျဉ်း], $f (x)$, text(weight: "bold")[စကေလာ ဒယ်ရီဗေးတစ် သင်္ကေတ x နှင့်စပ်လျဉ်းသော], text(weight: "bold")[ဥပမာ],
  text()[ကိန်းသေ (Constant)], $c$, $0$, $dif / (dif x) 99 = 0$,
  text()[ကိန်းသေဖြင့် မြှောက်ခြင်း (Multiplication by constant)], $c f$, $c (dif f) / (dif x)$, $dif / (dif x) 3 x = 3$,
  text()[ထပ်ညွှန်းစည်းမျဉ်း (Power Rule)], $x^n$, $n x^(n - 1)$, $dif / (dif x) x^3 = 3 x^2$,
  text()[ပေါင်းလဒ်စည်းမျဉ်း (Sum Rule)], $f + g$, $(dif f) / (dif x) + (dif g) / (dif x)$, $dif / (dif x) (x^2 + 3 x) = 2 x + 3$,
  text()[ခြားနားချက်စည်းမျဉ်း (Difference Rule)], $f - g$, $(dif f) / (dif x) - (dif g) / (dif x)$, $dif / (dif x) (x^2 - 3 x) = 2 x - 3$,
  text()[မြှောက်လဒ်စည်းမျဉ်း (Product Rule)], $f g$, $f (dif g) / (dif x) + (dif f) / (dif x) g$, $dif / (dif x) x^2 x = x^2 + x 2 x = 3 x^2$,
  text()[ကွင်းဆက်စည်းမျဉ်း (Chain Rule)], $f (g (x))$, $(dif f (u)) / (dif u) (dif u) / (dif x), "let " u = g (x)$, $dif / (dif x) ln (x^2) = 1 / x^2 2 x = 2 / x$,
)]]
""",
}

# Blocks that render as multi-display / prose Typst markup (not a single
# math expression and not a table), emitted verbatim. The string is full
# Typst markup — it is NOT wrapped in `$ ... $` (unlike
# _VERIFIED_DISPLAY_MATH entries), so it may contain several #block
# displays and text lines.
_VERIFIED_BLOCK_MARKUP: dict[str, str] = {
    # blk_0091 — §4.1 Jacobian chain for the identity function (original
    # p8). The stored asset eq_blk_0091.png is TRUNCATED: its last line
    # reads "= I (I is the identity matrix with on" — the extraction crop
    # box cut the line ("ones on the diagonal" is missing). The same
    # truncated asset is in v2 (identical bbox on v2 p14). The chain below
    # is verified against original p8 and eq_blk_0091.png: ∂y/∂x = ∇-stack
    # = ∂/∂x-stack = full matrix = x-matrix = (and since ∂/∂x_j x_i = 0
    # for j≠i) diagonal matrix = identity matrix = I (I is the identity
    # matrix with ones on the diagonal). The first three matrices are
    # identical to blk_0372 (§8.1), already verified.
    "blk_0091": """#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ (partial bold(y)) / (partial bold(x)) = mat(delim: "[", nabla f_1 (bold(x)); nabla f_2 (bold(x)); dots.v; nabla f_m (bold(x))) = mat(delim: "[", partial / (partial bold(x)) f_1 (bold(x)); partial / (partial bold(x)) f_2 (bold(x)); dots.v; partial / (partial bold(x)) f_m (bold(x))) = mat(delim: "[", (partial f_1 (bold(x))) / (partial x_1), dots.h, (partial f_1 (bold(x))) / (partial x_n); dots.v, dots.h, dots.v; (partial f_m (bold(x))) / (partial x_1), dots.h, (partial f_m (bold(x))) / (partial x_n)) $]]
#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ = mat(delim: "[", (partial x_1) / (partial x_1), (partial x_1) / (partial x_2), dots.h, (partial x_1) / (partial x_n); (partial x_2) / (partial x_1), (partial x_2) / (partial x_2), dots.h, (partial x_2) / (partial x_n); dots.v, dots.h, dots.v; (partial x_n) / (partial x_1), (partial x_n) / (partial x_2), dots.h, (partial x_n) / (partial x_n)) $]]
#align(center)[(and since $partial / (partial x_j) x_i = 0$ for $j != i$)]
#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ = mat(delim: "[", (partial x_1) / (partial x_1), 0, dots.h, 0; 0, (partial x_2) / (partial x_2), dots.h, 0; dots.v, dots.h, dots.v; 0, 0, dots.h, (partial x_n) / (partial x_n)) $]]
#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ = mat(delim: "[", 1, 0, dots.h, 0; 0, 1, dots.h, 0; dots.v, dots.h, dots.v; 0, 0, dots.h, 1) $]]
#align(center)[$= I$ (I is the identity matrix with ones on the diagonal)]
""",
}

# Blocks whose content is merged into another block's verified table and
# must render nothing themselves (value = the block that renders the table).
# blk_0123 is the second half of the §4.2 table (see blk_0122 above).
# blk_0081–blk_0089 are the fragments of the §4.1 shape table (see blk_0080).
# blk_0041/blk_0042 are the orphaned fragments of the §2 rules table
# (see blk_0040): without this they render as stray equation images
# stranded mid-page (v3 p6).
_MERGED_INTO_TABLE: dict[str, str] = {
    "blk_0123": "blk_0122",
    "blk_0041": "blk_0040",
    "blk_0042": "blk_0040",
    "blk_0081": "blk_0080",
    "blk_0082": "blk_0080",
    "blk_0083": "blk_0080",
    "blk_0084": "blk_0080",
    "blk_0085": "blk_0080",
    "blk_0086": "blk_0080",
    "blk_0087": "blk_0080",
    "blk_0088": "blk_0080",
    "blk_0089": "blk_0080",
}

# ---------------------------------------------------------------------------
# Matrix Calculus v3 verified overrides (v3 DB block IDs after borderless
# table extraction; every string verified against 300-dpi original crops).
# ---------------------------------------------------------------------------
_VERIFIED_V3_IMATH_TYPST: dict[str, str] = {
    "[[IMATH_093]]": "bold(y) = bold(f) (bold(w)) circle.small bold(g) (bold(x))",
    "[[IMATH_095]]": "circle.small",
    "[[IMATH_096]]": "bold(y) = bold(f) (bold(w)) circle.small bold(g) (bold(x))",
    "[[IMATH_098]]": "partial / (partial w_j) (f_i (bold(w)) circle.small g_i (bold(x)))",
    "[[IMATH_099]]": "j != i",
    "[[IMATH_106]]": "circle.small",
    "[[IMATH_115]]": "f_i (bold(w)) circle.small g_i (bold(x))",
    "[[IMATH_116]]": "f_i (w_i) circle.small g_i (x_i)",
    "[[IMATH_121]]": "j != i",
    "[[IMATH_130]]": "partial / (partial w_i) (f_i (w_i) circle.small g_i (x_i))",
    "[[IMATH_281]]": "j != i",
    "[[IMATH_334]]": "circle.small",
}

_VERIFIED_V3_DISPLAY_MATH: dict[str, str] = {
    "blk_0067": 'bold(x) = mat(delim: "[", x_1; x_2; dots.v; x_n)',
    "blk_0075": _VERIFIED_DISPLAY_MATH["blk_0372"],
    "blk_0088": 'mat(delim: "[", y_1; y_2; dots.v; y_n) = mat(delim: "[", f_1 (bold(w)) circle.small g_1 (bold(x)); f_2 (bold(w)) circle.small g_2 (bold(x)); dots.v; f_n (bold(w)) circle.small g_n (bold(x)))',
    "blk_0091": _VERIFIED_DISPLAY_MATH["blk_0379"],
    "blk_0093": 'J_bold(x) = (partial bold(y)) / (partial bold(x)) = mat(delim: "[", partial / (partial x_1) (f_1 (bold(w)) circle.small g_1 (bold(x))), partial / (partial x_2) (f_1 (bold(w)) circle.small g_1 (bold(x))), dots.h, partial / (partial x_n) (f_1 (bold(w)) circle.small g_1 (bold(x))); partial / (partial x_1) (f_2 (bold(w)) circle.small g_2 (bold(x))), partial / (partial x_2) (f_2 (bold(w)) circle.small g_2 (bold(x))), dots.h, partial / (partial x_n) (f_2 (bold(w)) circle.small g_2 (bold(x))); dots.v, dots.v, dots.h, dots.v; partial / (partial x_1) (f_n (bold(w)) circle.small g_n (bold(x))), partial / (partial x_2) (f_n (bold(w)) circle.small g_n (bold(x))), dots.h, partial / (partial x_n) (f_n (bold(w)) circle.small g_n (bold(x))))',
    "blk_0100": '(partial bold(y)) / (partial bold(w)) = mat(delim: "[", partial / (partial w_1) (f_1 (w_1) circle.small g_1 (x_1)), , , 0; , partial / (partial w_2) (f_2 (w_2) circle.small g_2 (x_2)), , ; , , dots.h, ; 0, , , partial / (partial w_n) (f_n (w_n) circle.small g_n (x_n)))',
    "blk_0103": '(partial bold(y)) / (partial bold(w)) = op("diag") (partial / (partial w_1) (f_1 (w_1) circle.small g_1 (x_1)), partial / (partial w_2) (f_2 (w_2) circle.small g_2 (x_2)), dots.h, partial / (partial w_n) (f_n (w_n) circle.small g_n (x_n))) \\ "and" \\ (partial bold(y)) / (partial bold(x)) = op("diag") (partial / (partial x_1) (f_1 (w_1) circle.small g_1 (x_1)), partial / (partial x_2) (f_2 (w_2) circle.small g_2 (x_2)), dots.h, partial / (partial x_n) (f_n (w_n) circle.small g_n (x_n)))',
    "blk_0119": '(partial bold(y)) / (partial bold(x)) = op("diag") (dots.h, partial / (partial x_i) (f_i (x_i) circle.small g_i (z)), dots.h)',
    "blk_0261": 'partial / (partial bold(x)) bold(f) (bold(g) (bold(x))) = mat(delim: "[", (partial f_1) / (partial g_1), (partial f_1) / (partial g_2), dots.h, (partial f_1) / (partial g_k); (partial f_2) / (partial g_1), (partial f_2) / (partial g_2), dots.h, (partial f_2) / (partial g_k); dots.v, dots.v, dots.h, dots.v; (partial f_m) / (partial g_1), (partial f_m) / (partial g_2), dots.h, (partial f_m) / (partial g_k)) mat(delim: "[", (partial g_1) / (partial x_1), (partial g_1) / (partial x_2), dots.h, (partial g_1) / (partial x_n); (partial g_2) / (partial x_1), (partial g_2) / (partial x_2), dots.h, (partial g_2) / (partial x_n); dots.v, dots.v, dots.h, dots.v; (partial g_k) / (partial x_1), (partial g_k) / (partial x_2), dots.h, (partial g_k) / (partial x_n))',
    "blk_0295": 'max (0, bold(x)) = mat(delim: "[", max (0, x_1); max (0, x_2); dots.v; max (0, x_n))',
    "blk_0298": 'partial / (partial x_i) max (0, x_i) = cases(0 & quad x_i <= 0, (dif x_i) / (dif x_i) = 1 & quad x_i > 0) \\ partial / (partial bold(x)) max (0, bold(x)) = mat(delim: "[", partial / (partial x_1) max (0, x_1); partial / (partial x_2) max (0, x_2); dots.v; partial / (partial x_n) max (0, x_n))',
    "blk_0361": _VERIFIED_DISPLAY_MATH["blk_0372"],
    "blk_0366": 'mat(delim: "[", y_1; y_2; dots.v; y_n) = mat(delim: "[", f_1 (bold(w)) circle.small g_1 (bold(x)); f_n (bold(w)) circle.small g_2 (bold(x)); dots.v; f_n (bold(w)) circle.small g_n (bold(x)))',
    "blk_0368": _VERIFIED_DISPLAY_MATH["blk_0379"],
    "blk_0370": _VERIFIED_DISPLAY_MATH["blk_0381"],
}

_VERIFIED_V3_TABLE_BLOCKS: dict[str, str] = {
    "blk_0040": _VERIFIED_TABLE_BLOCKS["blk_0040"],
}

_VERIFIED_V3_BLOCK_MARKUP: dict[str, str] = {
    "blk_0080": _VERIFIED_BLOCK_MARKUP["blk_0091"],
    "blk_0201": """#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ (partial u_1 (x)) / (partial x) = 2 x quad ("same as " (dif u_1 (x)) / (dif x)) $]]
#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ (partial u_2 (x, u_1)) / (partial u_1) = partial / (partial u_1) (x + u_1) = 0 + 1 = 1 $]]
#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ (partial u_2 (x, u_1)) / (partial x) ≠ partial / (partial x) (x + u_1) = 1 + 0 = 1 quad ("something's not quite right here!") $]]
""",
}


def _select_verified_overrides(
    doc_id: str | None,
    source_sha256: str | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """Select verified Matrix Calculus overrides only when both doc_id and source_sha256 validate."""
    src_clean = (source_sha256 or "").strip().lower()
    if not is_valid_sha256(src_clean) or src_clean != MATRIX_CALCULUS_SOURCE_SHA256:
        return ({}, {}, {}, {}, {})
    if doc_id == "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3":
        return (
            _VERIFIED_V3_IMATH_TYPST,
            _VERIFIED_V3_DISPLAY_MATH,
            _VERIFIED_V3_TABLE_BLOCKS,
            _VERIFIED_V3_BLOCK_MARKUP,
            {},
        )
    if doc_id in (
        "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v2",
        "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc",
    ):
        return (
            _VERIFIED_IMATH_TYPST,
            _VERIFIED_DISPLAY_MATH,
            _VERIFIED_TABLE_BLOCKS,
            _VERIFIED_BLOCK_MARKUP,
            _MERGED_INTO_TABLE,
        )
    return ({}, {}, {}, {}, {})


DEFAULT_VERIFIED_OVERRIDE_REGISTRY = build_matrix_calculus_override_registry(
    v2_imath=_VERIFIED_IMATH_TYPST,
    v2_display=_VERIFIED_DISPLAY_MATH,
    v2_tables=_VERIFIED_TABLE_BLOCKS,
    v2_markup=_VERIFIED_BLOCK_MARKUP,
    v2_merged=_MERGED_INTO_TABLE,
    v3_imath=_VERIFIED_V3_IMATH_TYPST,
    v3_display=_VERIFIED_V3_DISPLAY_MATH,
    v3_tables=_VERIFIED_V3_TABLE_BLOCKS,
    v3_markup=_VERIFIED_V3_BLOCK_MARKUP,
)


_IMATH_TOKEN_RE = re.compile(r"(\[\[IMATH_\d{3,}\]\])")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+|mailto:[^)\s]+)\)")
_PROTECTED_SPAN_SPLIT_RE = re.compile(r"(\[\[(?:IMATH|MATH|CODE)_\d{3,}\]\])")
_INLINE_BACKTICK_RE = re.compile(r"`([^`\n]+)`")

_CITATION_FLIPPED_URL_PAREN_RE = re.compile(
    r"([A-Za-z0-9._/-]+\.[A-Za-z]{2,})\s*\)\s*([^()\n]{2,80}?)\s*\("
)
_CITATION_FLIPPED_URL_YEAR_CLOSE_RE = re.compile(
    r"([A-Za-z0-9._/-]+\.[A-Za-z]{2,})\s*\)\s*((?:19|20)\d{2}[^()\n]{0,60}?)\s*\)"
)
_CITATION_FLIPPED_YEAR_PAREN_RE = re.compile(
    r"(?<=\s)\)\s*((?:19|20)\d{2}(?:\s+[^\s()]{1,25}){0,6})\s*\("
)
_CITATION_DOUBLE_CLOSE_YEAR_RE = re.compile(r"(?<=\s)\)\s*((?:19|20)\d{2})\s*\)")
_CITATION_DOUBLE_OPEN_YEAR_RE = re.compile(r"(?<=\s)\(\s*((?:19|20)\d{2})\s*\(")

_MYANMAR_COMBINING_RE = re.compile(
    r"[\u102B-\u103E\u1056-\u1059\u105E-\u1060\u1062-\u1064\u1067-\u106D\u1071-\u1074\u1082-\u108D\u108F\u109A-\u109D]"
)
_MYANMAR_CHAR_RE = re.compile(r"[\u1000-\u109F]")


def normalize_citation_punctuation(text: str) -> str:
    """Repair flipped or doubled parentheses in citations/URLs while preserving math/code tokens."""
    if not text or (")" not in text and "(" not in text):
        return text
    parts = _PROTECTED_SPAN_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if not seg or (")" not in seg and "(" not in seg):
            continue
        seg = _CITATION_FLIPPED_URL_PAREN_RE.sub(r"\1 (\2)", seg)
        seg = _CITATION_FLIPPED_URL_YEAR_CLOSE_RE.sub(r"\1 (\2)", seg)
        seg = _CITATION_FLIPPED_YEAR_PAREN_RE.sub(r"(\1)", seg)
        seg = _CITATION_DOUBLE_CLOSE_YEAR_RE.sub(r"(\1)", seg)
        seg = _CITATION_DOUBLE_OPEN_YEAR_RE.sub(r"(\1)", seg)
        parts[idx] = seg
    return "".join(parts)


def sanitize_prose_backticks(text: str) -> str:
    """Remove stray backticks wrapping Burmese words or unmatched isolated backticks in prose."""
    if not text or "`" not in text:
        return text
    parts = _PROTECTED_SPAN_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if not seg or "`" not in seg:
            continue

        def _clean_pair(m: re.Match[str]) -> str:
            inner = m.group(1)
            if _MYANMAR_CHAR_RE.search(inner):
                return inner
            return m.group(0)

        seg = _INLINE_BACKTICK_RE.sub(_clean_pair, seg)
        # Strip only unmatched backticks (keep valid balanced ASCII `code` pairs intact)
        if "`" in seg:
            out_parts: list[str] = []
            last = 0
            for m in _INLINE_BACKTICK_RE.finditer(seg):
                out_parts.append(seg[last : m.start()].replace("`", ""))
                out_parts.append(m.group(0))
                last = m.end()
            out_parts.append(seg[last:].replace("`", ""))
            seg = "".join(out_parts)
        parts[idx] = seg
    return "".join(parts)


_MYANMAR_SPACE_PUNCT_RE = re.compile(r"[ \t]+([။၊])")
_MYANMAR_JOIN_PUNCT_RE = re.compile(r"(?<=\S)([။၊])")
_TYPST_PUNCT_STOP_CHARS = frozenset("\\#*_`$<>[]~/")


def _bind_myanmar_punctuation(text: str) -> str:
    """Remove stray spaces before Myanmar punctuation and bind ။/၊ to the preceding glyph with WJ (U+2060)."""
    if not text or ("။" not in text and "၊" not in text):
        return text
    s = _MYANMAR_SPACE_PUNCT_RE.sub(r"\1", text)
    return _MYANMAR_JOIN_PUNCT_RE.sub("\u2060\\1", s)


def _protect_myanmar_punct_typst(escaped_text: str) -> str:
    """Wrap trailing word/syllable + WJ + ။/၊ in #box[...] so Typst never orphans punctuation."""
    if not escaped_text or "\u2060" not in escaped_text:
        return escaped_text
    out: list[str] = []
    pos = 0
    n = len(escaped_text)
    while pos < n:
        wj_idx = escaped_text.find("\u2060", pos)
        if wj_idx == -1 or wj_idx + 1 >= n or escaped_text[wj_idx + 1] not in ("။", "၊"):
            out.append(escaped_text[pos:])
            break
        punct = escaped_text[wj_idx + 1]
        # Walk backwards from wj_idx up to 8 safe characters, stopping at whitespace or Typst syntax
        start = wj_idx
        steps = 0
        while start > pos and steps < 8:
            ch = escaped_text[start - 1]
            if ch.isspace() or ch in _TYPST_PUNCT_STOP_CHARS:
                break
            start -= 1
            steps += 1
        # Advance start forward if it landed inside a Myanmar combining mark or after virama U+1039
        while start < wj_idx and (
            _MYANMAR_COMBINING_RE.match(escaped_text[start])
            or (start > 0 and escaped_text[start - 1] == "\u1039")
        ):
            start += 1
        if start < wj_idx:
            out.append(escaped_text[pos:start])
            tail = escaped_text[start:wj_idx]
            out.append(f"#box[{tail}\u2060{punct}]")
        else:
            out.append(escaped_text[pos : wj_idx + 2])
        pos = wj_idx + 2
    return "".join(out)


def _escape_typst_inline(text: str) -> str:
    """Escape an inline text segment without adding line-start escapes mid-line."""
    if not text:
        return ""
    s = _bind_myanmar_punctuation(text.replace("\r\n", "\n").replace("\r", "\n"))
    s = s.replace("\\", "\\\\")
    for ch in ("#", "*", "_", "`", "$", "<", ">", "@", "[", "]", "~"):
        s = s.replace(ch, f"\\{ch}")
    s = s.replace("//", "\\//").replace("/*", "\\/*")
    return _protect_myanmar_punct_typst(s)


def _render_links_and_escape(text: str, is_line_start: bool = True) -> str:
    """Escape text while converting Markdown `[label](url)` links and ASCII `` `code` `` spans into Typst."""
    if not text:
        return ""
    cleaned = sanitize_prose_backticks(normalize_citation_punctuation(text))

    def _render_plain_or_code(seg: str, *, line_start: bool) -> str:
        if "`" not in seg:
            return escape_typst_content(seg) if line_start else _escape_typst_inline(seg)
        parts: list[str] = []
        last_c = 0
        for cm in _INLINE_BACKTICK_RE.finditer(seg):
            pre = seg[last_c : cm.start()]
            if pre:
                parts.append(escape_typst_content(pre) if (line_start and last_c == 0) else _escape_typst_inline(pre))
            code_inner = cm.group(1).strip()
            if code_inner:
                parts.append(f'#raw("{escape_typst_string(code_inner)}")')
            last_c = cm.end()
        post = seg[last_c:]
        if post:
            parts.append(escape_typst_content(post) if (line_start and last_c == 0) else _escape_typst_inline(post))
        return "".join(parts)

    out: list[str] = []
    last = 0
    for m in _MD_LINK_RE.finditer(cleaned):
        before = cleaned[last : m.start()]
        if before:
            out.append(_render_plain_or_code(before, line_start=(is_line_start and last == 0)))
        label = m.group(1).strip()
        url = m.group(2).strip()
        out.append(f'#link("{escape_typst_string(url)}")[{_escape_typst_inline(label)}]')
        last = m.end()
    tail = cleaned[last:]
    if tail:
        out.append(_render_plain_or_code(tail, line_start=(is_line_start and last == 0)))
    return "".join(out)


def _render_rich_text_typst(
    text: str,
    inline_math: list[dict[str, Any]] | None = None,
    failed_math_keys: set[str] | None = None,
    asset_stager: Any | None = None,
    verified_imath: dict[str, str] | None = None,
    fallback_events: list[dict[str, Any]] | None = None,
    block_id: str | None = None,
    source_page: int | None = None,
) -> str:
    """Render text with inline `[[IMATH_NNN]]` Typst math (or inline 300-DPI crop) and Markdown links."""
    if not text:
        return ""
    imath_map: dict[str, dict[str, Any]] = {}
    for entry in inline_math or []:
        if isinstance(entry, dict) and entry.get("token"):
            imath_map[str(entry["token"])] = entry

    if not imath_map and "[[IMATH_" not in text:
        return _render_links_and_escape(text, is_line_start=True)

    parts = _IMATH_TOKEN_RE.split(text)
    rendered: list[str] = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        if _IMATH_TOKEN_RE.fullmatch(part):
            if verified_imath and part in verified_imath:
                rendered.append(f"${verified_imath[part]}$")
                continue
            entry = imath_map.get(part)
            if entry is not None:
                use_img = bool(entry.get("use_image"))
                asset_p = str(entry.get("asset_path") or "").strip()
                fb = str(entry.get("fallback_text") or entry.get("latex") or "").strip()
                if use_img:
                    staged = asset_stager(asset_p) if (asset_p and asset_stager is not None) else None
                    if staged:
                        px_h = float(entry.get("height", 0) or 0)
                        dpi = float(entry.get("dpi", 300) or 300)
                        nat_h = ((px_h * 72.0) / dpi) * 1.05 if px_h > 0 else 15.0
                        h_pt = max(9.5, min(26.0, nat_h))
                        b_ratio = float(entry.get("baseline_ratio", 0.28) or 0.28)
                        b_pct = max(8, min(48, int(round(b_ratio * 100))))
                        rendered.append(
                            f'#box(baseline: {b_pct}%, image("{escape_typst_string(staged)}", height: {h_pt:.1f}pt));'
                        )
                    else:
                        fail_reason = "inline_math_asset_stage_failed"
                        set_math_status(
                            entry,
                            MathStatus.RECONSTRUCTION_FAILED,
                            reason=fail_reason,
                            requires_verification=True,
                        )
                        if fallback_events is not None:
                            fallback_events.append(
                                {
                                    "block_id": block_id,
                                    "source_page": source_page,
                                    "token": part,
                                    "scope": "inline",
                                    "math_status": MathStatus.RECONSTRUCTION_FAILED.value,
                                    "math_fallback_reason": fail_reason,
                                    "math_requires_verification": True,
                                }
                            )
                        logger.warning(
                            "Inline math crop %s failed to stage (%r); marking reconstruction_failed",
                            part,
                            asset_p,
                        )
                        label = fb if fb else part
                        rendered.append(
                            f'#box(fill: rgb("#fffbeb"), stroke: 0.4pt + rgb("#b45309"), '
                            f'inset: (x: 2pt, y: 0.5pt), radius: 1pt)[{_escape_typst_inline(label)}]'
                        )
                    continue
                typst_expr = str(entry.get("typst") or "").strip()
                key = f"inline:{part}"
                rejected = bool(failed_math_keys and key in failed_math_keys)
                if typst_expr and not rejected:
                    # No inner spaces around `$...$` keeps Typst math strictly inline
                    rendered.append(f"${wrap_burmese_in_typst_math(typst_expr)}$")
                else:
                    reason = "inline_typst_compile_rejected" if rejected else "inline_typst_missing"
                    staged = asset_stager(asset_p) if (asset_p and asset_stager is not None) else None
                    if staged:
                        set_math_status(
                            entry,
                            MathStatus.RASTER_FALLBACK,
                            reason=reason,
                            requires_verification=True,
                        )
                        if fallback_events is not None:
                            fallback_events.append(
                                {
                                    "block_id": block_id,
                                    "source_page": source_page,
                                    "token": part,
                                    "scope": "inline",
                                    "math_status": MathStatus.RASTER_FALLBACK.value,
                                    "math_fallback_reason": reason,
                                    "math_requires_verification": True,
                                }
                            )
                        px_h = float(entry.get("height", 0) or 0)
                        dpi = float(entry.get("dpi", 300) or 300)
                        nat_h = ((px_h * 72.0) / dpi) * 1.05 if px_h > 0 else 15.0
                        h_pt = max(9.5, min(26.0, nat_h))
                        b_ratio = float(entry.get("baseline_ratio", 0.28) or 0.28)
                        b_pct = max(8, min(48, int(round(b_ratio * 100))))
                        rendered.append(
                            f'#box(baseline: {b_pct}%, image("{escape_typst_string(staged)}", height: {h_pt:.1f}pt));'
                        )
                    else:
                        fail_reason = f"{reason}_and_crop_unavailable"
                        set_math_status(
                            entry,
                            MathStatus.RECONSTRUCTION_FAILED,
                            reason=fail_reason,
                            requires_verification=True,
                        )
                        if fallback_events is not None:
                            fallback_events.append(
                                {
                                    "block_id": block_id,
                                    "source_page": source_page,
                                    "token": part,
                                    "scope": "inline",
                                    "math_status": MathStatus.RECONSTRUCTION_FAILED.value,
                                    "math_fallback_reason": fail_reason,
                                    "math_requires_verification": True,
                                }
                            )
                        logger.warning(
                            "Inline math %s (block=%s) failed Typst rendering (%s); marking reconstruction_failed",
                            part,
                            block_id or "<unknown>",
                            fail_reason,
                        )
                        label = fb if fb else part
                        rendered.append(
                            f'#box(fill: rgb("#fffbeb"), stroke: 0.4pt + rgb("#b45309"), '
                            f'inset: (x: 2pt, y: 0.5pt), radius: 1pt)[{_escape_typst_inline(label)}]'
                        )
            else:
                # Never leak raw [[IMATH_NNN]] token into rendered PDF
                rendered.append("")
        else:
            rendered.append(_render_links_and_escape(part, is_line_start=(idx == 0)))
    return "".join(rendered)


def _render_enum_typst(
    numbering: str,
    items: list[tuple[int, str]],
    inline_math: list[dict[str, Any]] | None = None,
    failed_math_keys: set[str] | None = None,
    asset_stager: Any | None = None,
    verified_imath: dict[str, str] | None = None,
    fallback_events: list[dict[str, Any]] | None = None,
    block_id: str | None = None,
    source_page: int | None = None,
) -> str:
    """Render an ordered list as a native Typst `#enum(...)` preserving exact item numbers."""
    item_lines = [
        f"  enum.item({num})[{_render_rich_text_typst(body, inline_math=inline_math, failed_math_keys=failed_math_keys, asset_stager=asset_stager, verified_imath=verified_imath, fallback_events=fallback_events, block_id=block_id, source_page=source_page)}],"
        for num, body in items
    ]
    return (
        f'#enum(\n  numbering: "{escape_typst_string(numbering)}",\n'
        "  tight: false,\n  spacing: 1.05em,\n"
        + "\n".join(item_lines)
        + "\n)\n"
    )


class TypstCompileError(RuntimeError):
    """Raised when `typst compile` exits non-zero."""


class IncompleteTranslationError(RuntimeError):
    """Raised when full-book or chapter export is attempted with unfinished blocks."""

    def __init__(self, message: str, incomplete_summary: dict[str, Any]) -> None:
        super().__init__(message)
        self.incomplete_summary = incomplete_summary


@dataclass
class ExportResult:
    """Metadata returned by TypstPDFExporter.export_pdf."""

    typ_path: Path
    temp_pdf_path: Path
    output_pdf_path: Path
    sha256: str
    blocks_rendered: int
    images_embedded: int
    equation_images_embedded: int
    untranslated_warnings: int
    mode: str = "full-book"
    chapter_pdfs: list[dict[str, Any]] = field(default_factory=list)
    translation_notes_rendered: int = 0
    math_fallback_events: list[dict[str, Any]] = field(default_factory=list)
    math_status_counts: dict[str, int] = field(default_factory=dict)
    override_decisions: list[dict[str, Any]] = field(default_factory=list)
    delivery_action: str = "written"
    layout_mode: str = "a4-reflow"


def _filter_active_notes(
    translation_notes: list[Any] | None,
    chapter_id: str | None = None,
) -> list[dict[str, Any]]:
    """Convert TranslationNote/dict items to dicts, excluding dismissed or out-of-scope notes."""
    if not translation_notes:
        return []
    active: list[dict[str, Any]] = []
    for raw in translation_notes:
        item = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw)
        if (str(item.get("status") or "open")).strip().lower() == "dismissed":
            continue
        if chapter_id is not None and item.get("chapter_id") != chapter_id:
            continue
        active.append(item)
    active.sort(
        key=lambda n: (
            int(n["source_page"]) if n.get("source_page") is not None else 999999,
            str(n.get("block_id") or ""),
            str(n.get("note_id") or ""),
        )
    )
    return active


def _sanitize_note_field(text: str) -> str:
    """Clean stray unbalanced leading/trailing brackets, backticks, and flipped citation parens in notes."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("[") and s.count("[") > s.count("]"):
        s = s[1:].lstrip()
    if s.endswith("[") and s.count("[") > s.count("]"):
        s = s[:-1].rstrip()
    return sanitize_prose_backticks(normalize_citation_punctuation(s))


def _render_translation_notes_typst(
    notes: list[dict[str, Any]] | None,
    *,
    heading_level: int = 1,
    title: str = "ဘာသာပြန် မှတ်ချက်များ (Translation Notes)",
    inline_math_by_block: dict[str, list[dict[str, Any]]] | None = None,
    failed_math_keys: set[str] | None = None,
    asset_stager: Any | None = None,
) -> tuple[str, int]:
    """Render non-dismissed Burmese Translation Notes safely into Typst markup."""
    from qa.completeness import normalize_myanmar_unicode_canonical

    active = _filter_active_notes(notes)
    if not active:
        return "", 0

    fallback_imath_by_token: dict[str, dict[str, Any]] = {}
    for entries in (inline_math_by_block or {}).values():
        for entry in entries or []:
            if isinstance(entry, dict) and entry.get("token") and str(entry["token"]) not in fallback_imath_by_token:
                fallback_imath_by_token[str(entry["token"])] = entry
    fallback_imath_list = list(fallback_imath_by_token.values())

    h_eq = "=" * max(1, min(4, heading_level))
    lines: list[str] = [f"{h_eq} {escape_typst_content(title)}", ""]

    for note in active:
        cat = str(note.get("category") or "translation_note")
        cat_label = CATEGORY_LABELS_MY.get(cat, cat)
        origin = str(note.get("origin") or "")
        confirmed = bool(note.get("confirmed", False))
        pg = note.get("source_page")
        pg_label = f"စာမျက်နှာ {pg}" if pg is not None else "စာမျက်နှာ N/A"
        blk_id = str(note.get("block_id") or "")

        blk_imath = list((inline_math_by_block or {}).get(blk_id) or [])
        seen_toks = {str(e.get("token")) for e in blk_imath if isinstance(e, dict) and e.get("token")}
        for extra in fallback_imath_list:
            tok = str(extra.get("token") or "")
            if tok and tok not in seen_toks:
                blk_imath.append(extra)
                seen_toks.add(tok)

        header_text = cat_label
        if (
            origin == "model_suspected"
            and not confirmed
            and MODEL_SUSPECTED_DISCLAIMER_MY.strip("[]") not in cat_label
        ):
            header_text = f"{header_text} {MODEL_SUSPECTED_DISCLAIMER_MY}"
        header_text = f"{header_text} ({pg_label}, Block: {blk_id})"

        body_parts: list[str] = [f'#text(weight: "bold")[{escape_typst_content(header_text)}]']

        src_excerpt = _sanitize_note_field(str(note.get("source_excerpt") or "").strip())
        if src_excerpt:
            src_typ = _render_rich_text_typst(
                src_excerpt,
                inline_math=blk_imath,
                failed_math_keys=failed_math_keys,
                asset_stager=asset_stager,
            )
            if src_typ:
                body_parts.append(f"မူရင်းကိုးကား: {src_typ}")

        lit_render = _sanitize_note_field(
            normalize_myanmar_unicode_canonical(str(note.get("literal_rendering") or "").strip())
        )
        if lit_render:
            lit_typ = _render_rich_text_typst(
                lit_render,
                inline_math=blk_imath,
                failed_math_keys=failed_math_keys,
                asset_stager=asset_stager,
            )
            if lit_typ:
                body_parts.append(f"မူရင်းအတိုင်း ဘာသာပြန်ချက်: {lit_typ}")

        note_mm = _sanitize_note_field(
            normalize_myanmar_unicode_canonical(str(note.get("note_burmese") or "").strip())
        )
        if note_mm:
            note_typ = _render_rich_text_typst(
                note_mm,
                inline_math=blk_imath,
                failed_math_keys=failed_math_keys,
                asset_stager=asset_stager,
            )
            if note_typ:
                body_parts.append(f"မှတ်ချက်: {note_typ}")

        sug_term = _sanitize_note_field(
            normalize_myanmar_unicode_canonical(str(note.get("suggested_term") or "").strip())
        )
        if sug_term:
            sug_typ = _render_rich_text_typst(
                sug_term,
                inline_math=blk_imath,
                failed_math_keys=failed_math_keys,
                asset_stager=asset_stager,
            )
            if sug_typ:
                body_parts.append(f"အကြံပြုဝေါဟာရ: {sug_typ}")

        inner = "\n  #linebreak()\n  ".join(body_parts)
        lines.append(
            '#block(fill: rgb("#f8f9fa"), stroke: (left: 2pt + rgb("#4a6fa5")), '
            "inset: 8pt, radius: 3pt, width: 100%, breakable: true)[\n"
            "  #set par(first-line-indent: 0pt, justify: false)\n  "
            + inner
            + "\n]\n#v(4pt)\n"
        )

    return "\n".join(lines), len(active)


def escape_typst_string(text: str) -> str:
    """Escape a Python string for use inside Typst double-quoted string literals."""
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "\\n")
    )


def escape_typst_content(text: str) -> str:
    """Escape arbitrary text so it renders safely as literal Typst content."""
    if not text:
        return ""
    s = _bind_myanmar_punctuation(text.replace("\r\n", "\n").replace("\r", "\n"))
    # Escape backslash first, then Typst markup characters
    s = s.replace("\\", "\\\\")
    for ch in ("#", "*", "_", "`", "$", "<", ">", "@", "[", "]", "~"):
        s = s.replace(ch, f"\\{ch}")
    # Prevent accidental Typst line/block comments inside URLs or technical notation
    s = s.replace("//", "\\//").replace("/*", "\\/*")
    # Prevent leading '=', '+', '-', '/', or ordered-list markers ('1. ') from acting as Typst syntax
    lines = s.split("\n")
    safe_lines: list[str] = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith(("=", "+", "-", "/")):
            lead_len = len(ln) - len(stripped)
            ln = ln[:lead_len] + "\\" + stripped
        else:
            ln = re.sub(r"^(\s*\d+)\.(\s)", r"\1\\.\2", ln)
        safe_lines.append(_protect_myanmar_punct_typst(ln))
    return "\n".join(safe_lines)


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_ALLOWED_COLLISION_POLICIES = frozenset({"resume", "skip", "overwrite"})


def _validate_delivery_destination(
    dest_path: str | Path,
    source_path: str | Path | None = None,
    *,
    collision: str = "overwrite",
    forbid_typst_extension: bool = False,
) -> tuple[Path, str]:
    """Validate destination path, source-overwrite protection, and collision policy."""
    dst = Path(dest_path).expanduser().resolve()
    if source_path is not None:
        orig_real = os.path.realpath(str(Path(source_path).expanduser()))
        dst_real = os.path.realpath(str(dst))
        if orig_real == dst_real:
            raise ValueError(
                f"Refusing to overwrite source document: {dst} matches source {source_path}"
            )
    if forbid_typst_extension and dst.suffix.lower() == ".typ":
        raise ValueError(
            f"Refusing to write binary PDF bytes to Typst source path: {dst}"
        )
    policy = (collision or "overwrite").strip().lower()
    if policy not in _ALLOWED_COLLISION_POLICIES:
        raise ValueError(
            f"Unsupported collision policy {collision!r}; expected one of: resume, skip, overwrite"
        )
    return dst, policy


def deliver_pdf_atomically(
    temp_pdf: str | Path,
    dest_path: str | Path,
    source_path: str | Path | None = None,
    *,
    collision: str = "overwrite",
) -> tuple[Path, str]:
    """FUSE-safe atomic PDF delivery that NEVER overwrites the source document.

    Enforces `collision` (`resume`, `skip`, `overwrite`) BEFORE calling `os.replace`,
    and refuses writing binary PDF bytes to `.typ` paths.
    """
    src_temp = Path(temp_pdf).expanduser().resolve()
    dst, policy = _validate_delivery_destination(
        dest_path,
        source_path=source_path,
        collision=collision,
        forbid_typst_extension=True,
    )

    if not src_temp.exists() or not src_temp.is_file():
        raise FileNotFoundError(f"Compiled temp PDF does not exist: {src_temp}")
    expected_size = src_temp.stat().st_size
    if expected_size <= 0:
        raise ValueError(f"Compiled temp PDF is empty: {src_temp}")

    if policy == "skip" and dst.exists():
        logger.info("Collision policy 'skip': keeping existing PDF at %s", dst)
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


def deliver_typst_atomically(
    typ_content: str,
    dest_path: str | Path,
    source_path: str | Path | None = None,
    *,
    collision: str = "overwrite",
) -> tuple[Path, str]:
    """FUSE-safe atomic Typst `.typ` delivery respecting collision policy and source protection."""
    dst, policy = _validate_delivery_destination(
        dest_path,
        source_path=source_path,
        collision=collision,
        forbid_typst_extension=False,
    )
    if policy == "skip" and dst.exists():
        logger.info("Collision policy 'skip': keeping existing Typst source at %s", dst)
        return dst, _compute_sha256(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_sibling = dst.parent / f".{dst.name}.tmp"
    encoded = typ_content.encode("utf-8")
    expected_sha = hashlib.sha256(encoded).hexdigest()

    try:
        with open(tmp_sibling, "wb") as wf:
            wf.write(encoded)
            wf.flush()
            os.fsync(wf.fileno())

        actual_sha = _compute_sha256(tmp_sibling)
        if actual_sha != expected_sha:
            raise IOError(
                f"Atomic Typst delivery SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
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


def _parse_markdown_table(text: str) -> list[list[str]]:
    """Parse a Markdown pipe table into rows of cell strings."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    pipe_lines = [ln for ln in lines if "|" in ln]
    if len(pipe_lines) < 2:
        return []

    rows: list[list[str]] = []
    for ln in pipe_lines:
        if _MD_TABLE_SEP_RE.match(ln):
            continue
        inner = ln.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        # Split on unescaped pipe
        cells = [
            c.replace("\\|", "|").strip()
            for c in re.split(r"(?<!\\)\|", inner)
        ]
        if cells:
            rows.append(cells)

    if len(rows) < 2:
        return []
    col_count = max(len(r) for r in rows)
    if col_count < 2:
        return []
    return [r + [""] * (col_count - len(r)) for r in rows]


_TOC_HEADING_SOURCES = frozenset({"contents", "table of contents"})
_TOC_HEADING_TRANSLATIONS = frozenset({"မာတိကာ", "မာတိကာ (contents)"})


def _drop_printed_toc_blocks(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Drop printed source Contents/TOC blocks so Typst #outline acts as the single TOC."""
    kept: list[ContentBlock] = []
    in_toc = False
    current_chapter: str | None = None
    for blk in sorted(blocks, key=lambda b: (b.chapter_id, b.order_index)):
        if blk.chapter_id != current_chapter:
            current_chapter = blk.chapter_id
            in_toc = False
        btype = (blk.block_type or "").strip().lower()
        src_norm = re.sub(r"\s+", " ", blk.source_text or "").strip().lower()
        tr_norm = re.sub(r"\s+", " ", blk.translated_text or "").strip().lower()
        is_toc_heading = btype == "heading" and (
            src_norm in _TOC_HEADING_SOURCES or tr_norm in _TOC_HEADING_TRANSLATIONS
        )
        if is_toc_heading:
            in_toc = True
            continue
        if in_toc:
            if btype == "heading":
                in_toc = False
            else:
                continue
        kept.append(blk)
    kept.sort(key=lambda b: b.order_index)
    return kept


class TypstPDFExporter:
    """Builds Typst source from DocumentIR and compiles Myanmar Unicode PDFs."""

    def __init__(
        self,
        font_paths: tuple[str, ...] = DEFAULT_FONT_PATHS,
        body_font: str = "Noto Serif Myanmar",
        heading_font: str = "Noto Serif Myanmar",
        math_font: str = "DejaVu Math TeX Gyre",
        mono_font: str = "DejaVu Sans Mono",
        first_line_indent: str = "1.8em",
        override_registry: VerifiedOverrideRegistry | None = None,
    ) -> None:
        self.font_paths = font_paths
        self.body_font = body_font
        self.heading_font = heading_font
        self.math_font = math_font
        self.mono_font = mono_font
        self.first_line_indent = (first_line_indent or "1.8em").strip()
        self.override_registry = (
            override_registry
            if override_registry is not None
            else DEFAULT_VERIFIED_OVERRIDE_REGISTRY
        )

    def _stage_asset(self, asset_path: str, typ_dir: Path) -> str | None:
        """Return a Typst root-relative asset path (starting with '/') under `typ_dir`.

        Enforces image-extension and workspace/temp containment checks so untrusted IR
        paths cannot stage arbitrary local files into Typst `--root`.
        """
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

        typ_root = typ_dir.resolve()
        allowed_roots = (
            typ_root,
            (_REPO_ROOT / "workspace").resolve(),
            Path(tempfile.gettempdir()).resolve(),
        )
        if not any(src_resolved.is_relative_to(root) for root in allowed_roots):
            logger.warning("Rejected asset path outside allowed workspace/temp roots: %s", src_resolved)
            return None

        if src_resolved.is_relative_to(typ_root):
            rel = src_resolved.relative_to(typ_root)
            return "/" + rel.as_posix().lstrip("/")

        # Copy asset into typ_dir/assets so Typst `--root typ_dir` always succeeds
        staged_dir = typ_dir / "assets"
        staged_dir.mkdir(parents=True, exist_ok=True)
        dst = staged_dir / src_resolved.name
        if not dst.exists() or dst.stat().st_size != src_resolved.stat().st_size:
            shutil.copy2(src_resolved, dst)
        return f"/assets/{dst.name}"

    def _compute_image_width_expr(self, block: ContentBlock, is_equation: bool = False) -> str:
        """Compute an appropriate Typst width expression preserving visual proportions."""
        fmt = block.formatting or {}
        if is_equation:
            px_w = float(fmt.get("width", 0) or 0)
            dpi = float(fmt.get("dpi") or fmt.get("ocr_dpi") or 300)
            if px_w > 0:
                natural_pt = (px_w * 72.0) / dpi
                # Slight readability boost (1.05x) while staying strictly within content width
                clamped_pt = max(60.0, min(_MAX_CONTENT_WIDTH_PT, natural_pt * 1.05))
                return f"{clamped_pt:.1f}pt"
            bbox = fmt.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                bw = float(bbox[2]) - float(bbox[0])
                clamped_pt = max(60.0, min(_MAX_CONTENT_WIDTH_PT, bw * 1.05))
                return f"{clamped_pt:.1f}pt"
            return "85%"

        bbox = fmt.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            bw = float(bbox[2]) - float(bbox[0])
            if bw > 20.0:
                clamped_pt = max(90.0, min(_MAX_CONTENT_WIDTH_PT, bw))
                return f"{clamped_pt:.1f}pt"
        px_w = float(fmt.get("width", 0) or 0)
        ocr_dpi = float(fmt.get("ocr_dpi") or fmt.get("dpi") or 0)
        if px_w > 0 and ocr_dpi > 0:
            natural_pt = (px_w * 72.0) / ocr_dpi
            clamped_pt = max(90.0, min(_MAX_CONTENT_WIDTH_PT, natural_pt))
            return f"{clamped_pt:.1f}pt"
        return "88%"

    def _effective_text(self, block: ContentBlock) -> tuple[str, bool]:
        """Return (text_to_render, used_untranslated_fallback)."""
        from qa.completeness import normalize_myanmar_unicode_canonical

        if block.translated_text and block.translated_text.strip():
            txt = normalize_myanmar_unicode_canonical(
                block.translated_text.strip(),
                block_type=block.block_type,
            )
            if (block.block_type or "").lower() not in {"code", "equation"}:
                txt = sanitize_prose_backticks(normalize_citation_punctuation(txt))
            return txt, False
        if block.translation_status == "skipped":
            return (block.source_text or "").strip(), False
        raw = (block.source_text or "").strip()
        txt = normalize_myanmar_unicode_canonical(raw, block_type=block.block_type)
        return txt, bool(raw)

    def _derive_cover_title(
        self,
        ir: DocumentIR,
        blocks: list[ContentBlock],
        chapter_id: str | None = None,
    ) -> str:
        """Derive a clean cover/metadata title, avoiding raw filename stems when a heading/title block exists."""
        body_font_size = float((ir.metadata or {}).get("body_font_size", 10.5) or 10.5)

        def _preferred_block_text(blk: ContentBlock) -> str:
            if blk.translated_text and blk.translated_text.strip():
                return re.sub(r"\s+", " ", blk.translated_text).strip()
            return re.sub(r"\s+", " ", blk.source_text or "").strip()

        def _first_page_candidates() -> list[ContentBlock]:
            if not blocks:
                return []
            numbered_pages = [b.source_page for b in blocks if b.source_page is not None]
            if not numbered_pages:
                return [
                    b for b in blocks[:12]
                    if b.block_type not in ("header", "footer", "image", "figure", "equation", "code", "table")
                    and ((b.translated_text or "").strip() or (b.source_text or "").strip())
                ]
            first_page = min(numbered_pages)
            return [
                b for b in blocks
                if b.source_page == first_page
                and b.block_type not in ("header", "footer", "image", "figure", "equation", "code", "table")
                and ((b.translated_text or "").strip() or (b.source_text or "").strip())
            ]

        base_title = ""
        # 0. Prefer explicit translated document cover title block tagged during extraction
        for blk in blocks[:10]:
            if (blk.formatting or {}).get("is_document_title"):
                base_title = _preferred_block_text(blk)
                break

        if not base_title and ir.translated_title and not _is_filename_or_generic_title(ir.translated_title, ir.source_path):
            base_title = ir.translated_title.strip()
        elif not base_title and ir.title and not _is_filename_or_generic_title(ir.title, ir.source_path):
            base_title = ir.title.strip()
            # If the meaningful source title matches a translated opening heading/title block, prefer its translation
            norm_base = re.sub(r"\s+", " ", base_title).strip().lower()
            for blk in _first_page_candidates()[:8]:
                src_norm = re.sub(r"\s+", " ", blk.source_text or "").strip().lower()
                if src_norm == norm_base and blk.translated_text and blk.translated_text.strip():
                    base_title = re.sub(r"\s+", " ", blk.translated_text).strip()
                    break
        elif not base_title:
            candidates = _first_page_candidates()
            # 1. Prefer first meaningful heading block on the first page
            for blk in candidates:
                if blk.block_type == "heading":
                    src_clean = re.sub(r"\s+", " ", blk.source_text or "").strip()
                    if 3 <= len(src_clean) <= 220 and not src_clean.isdigit():
                        base_title = _preferred_block_text(blk)
                        break
            # 2. Otherwise prefer first prominent bold / larger-font / ALL-CAPS title block on the first page
            if not base_title:
                for blk in candidates[:8]:
                    if blk.block_type != "paragraph":
                        continue
                    src_clean = re.sub(r"\s+", " ", blk.source_text or "").strip()
                    if not (8 <= len(src_clean) <= 220) or src_clean.endswith("."):
                        continue
                    fmt = blk.formatting or {}
                    is_bold = bool(fmt.get("is_bold"))
                    fsize = float(fmt.get("font_size", body_font_size) or body_font_size)
                    letters = [ch for ch in src_clean if ch.isalpha()]
                    is_all_caps = bool(letters) and (
                        sum(1 for ch in letters if ch.isupper()) / len(letters)
                    ) >= 0.85
                    if is_bold or fsize >= body_font_size * 1.12 or is_all_caps:
                        base_title = _preferred_block_text(blk)
                        break

        if not base_title:
            stem = Path(ir.source_path).stem if ir.source_path else ""
            base_title = (ir.title or stem or ir.doc_id).strip()

        if chapter_id:
            for ch in ir.chapters:
                if ch.chapter_id == chapter_id:
                    ch_t = (ch.translated_title or ch.title or chapter_id).strip()
                    if ch_t and ch_t != base_title:
                        return f"{base_title} — {ch_t}"
                    break
        return base_title

    def _check_completeness(
        self,
        ir: DocumentIR,
        chapter_id: str | None = None,
    ) -> dict[str, Any]:
        """Inspect translation completeness for full-book or single-chapter export."""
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

    def _derive_cover_subtitle(self, blocks: list[ContentBlock]) -> str | None:
        """Return translated text of a tagged page-1 document subtitle block, if any."""
        for blk in blocks[:10]:
            if (blk.formatting or {}).get("is_document_subtitle"):
                txt = (blk.translated_text or blk.source_text or "").strip()
                if txt:
                    return re.sub(r"\s+", " ", txt).strip()
        return None

    def _chapter_display_title(
        self,
        chapter: ChapterInfo,
        chapter_blocks: list[ContentBlock],
    ) -> str:
        """Pick the best translated/display title for a chapter, prioritizing TOC-aligned headings."""
        norm_ch = re.sub(r"\s+", " ", chapter.title or "").strip().lower()
        if norm_ch:
            for blk in chapter_blocks:
                if blk.block_type != "heading" or (blk.formatting or {}).get("is_document_title"):
                    continue
                src_norm = re.sub(r"\s+", " ", blk.source_text or "").strip().lower()
                if src_norm and (src_norm == norm_ch or norm_ch in src_norm or src_norm in norm_ch):
                    txt = (blk.translated_text or blk.source_text or "").strip()
                    if txt:
                        return re.sub(r"\s+", " ", txt).strip()
        if chapter.translated_title and chapter.translated_title.strip():
            return re.sub(r"\s+", " ", chapter.translated_title).strip()
        for blk in chapter_blocks:
            if blk.block_type == "heading" and not (blk.formatting or {}).get("is_document_title"):
                txt = (blk.translated_text or blk.source_text or "").strip()
                if txt:
                    return re.sub(r"\s+", " ", txt).strip()
        return (chapter.title or chapter.chapter_id).strip()

    @staticmethod
    def _normalize_layout_mode(layout_mode: str | None) -> str:
        """Validate and normalize --layout-mode (defaults to 'a4-reflow')."""
        norm = (layout_mode or "a4-reflow").strip().lower()
        if norm not in VALID_LAYOUT_MODES:
            raise ValueError(
                f"Unsupported layout_mode {layout_mode!r}; expected one of: {', '.join(VALID_LAYOUT_MODES)}"
            )
        return norm

    @staticmethod
    def _parse_aspect_ratio_value(raw_ratio: Any, dom_sz: Any) -> tuple[float, str]:
        """Parse float aspect ratio + label from Stage 1 `slide_detection` or `dominant_size_pt`."""
        label = raw_ratio if isinstance(raw_ratio, str) and raw_ratio.strip() else "16:9"
        if isinstance(raw_ratio, (int, float)) and float(raw_ratio) > 0:
            return float(raw_ratio), label
        if isinstance(dom_sz, (list, tuple)) and len(dom_sz) == 2:
            try:
                dw, dh = float(dom_sz[0] or 0), float(dom_sz[1] or 0)
                if dw > 0 and dh > 0:
                    return round(dw / dh, 4), label
            except (TypeError, ValueError):
                pass
        if isinstance(raw_ratio, str) and ":" in raw_ratio:
            parts = raw_ratio.split(":", 1)
            try:
                rw, rh = float(parts[0].strip()), float(parts[1].strip())
                if rw > 0 and rh > 0:
                    return round(rw / rh, 4), raw_ratio.strip()
            except (TypeError, ValueError):
                pass
        return round(16.0 / 9.0, 4), label

    @classmethod
    def _detect_slide_geometry(cls, ir: DocumentIR) -> dict[str, Any]:
        """Resolve slide detection and dominant page geometry without mutating IR or DB."""
        meta = ir.metadata or {}
        slide_det = meta.get("slide_detection")
        if isinstance(slide_det, dict) and (
            "is_slide_deck" in slide_det or "dominant_size_pt" in slide_det
        ):
            dom_sz = slide_det.get("dominant_size_pt") or [1280.0, 720.0]
            raw_ratio = slide_det.get("dominant_aspect_ratio")
            ratio_f, ratio_lbl = cls._parse_aspect_ratio_value(raw_ratio, dom_sz)
            return {
                "is_slide_deck": bool(slide_det.get("is_slide_deck", False)),
                "dominant_size_pt": list(dom_sz),
                "dominant_aspect_ratio": ratio_f,
                "dominant_aspect_label": str(slide_det.get("dominant_aspect_label") or ratio_lbl),
            }

        src_path_raw = getattr(ir, "source_path", None)
        if src_path_raw and getattr(ir, "source_format", "") == "pdf":
            src_pdf = Path(str(src_path_raw)).expanduser()
            if src_pdf.is_file():
                try:
                    from parsers.pdf import inspect_pdf_visual_inventory

                    inv = inspect_pdf_visual_inventory(src_pdf)
                    dom_sz = inv.get("dominant_size_pt") or [1280.0, 720.0]
                    raw_ratio = inv.get("dominant_aspect_ratio")
                    ratio_f, ratio_lbl = cls._parse_aspect_ratio_value(raw_ratio, dom_sz)
                    return {
                        "is_slide_deck": bool(inv.get("is_slide_deck", False)),
                        "dominant_size_pt": list(dom_sz),
                        "dominant_aspect_ratio": ratio_f,
                        "dominant_aspect_label": str(inv.get("dominant_aspect_label") or ratio_lbl),
                    }
                except Exception as exc:
                    logger.debug("Read-only slide geometry probe failed for %s: %s", src_pdf, exc)

        return {
            "is_slide_deck": False,
            "dominant_size_pt": [1280.0, 720.0],
            "dominant_aspect_ratio": round(16.0 / 9.0, 4),
            "dominant_aspect_label": "16:9",
        }

    @staticmethod
    def _compute_slide_page_size_mm(slide_geom: dict[str, Any]) -> tuple[float, float, float, float]:
        """Compute (width_mm, height_mm, printable_width_pt, printable_height_pt) for landscape slides."""
        ratio = float(slide_geom.get("dominant_aspect_ratio") or 0.0)
        if ratio <= 0:
            dom_sz = slide_geom.get("dominant_size_pt") or [1280.0, 720.0]
            if isinstance(dom_sz, (list, tuple)) and len(dom_sz) == 2 and float(dom_sz[1] or 0) > 0:
                ratio = float(dom_sz[0]) / float(dom_sz[1])
            else:
                ratio = 16.0 / 9.0

        if ratio >= 1.55:
            width_mm = 297.0
            height_mm = round(width_mm / min(ratio, 2.1), 1)
        elif ratio >= 1.15:
            width_mm = 280.0
            height_mm = round(width_mm / ratio, 1)
        else:
            width_mm = 297.0
            height_mm = 167.1

        # Slide margins: top 0.95cm, bottom 1.05cm, left 1.35cm, right 1.35cm -> h_margin=27mm, v_margin=20mm
        printable_w_pt = max(200.0, (width_mm - 27.0) * 72.0 / 25.4)
        printable_h_pt = max(160.0, (height_mm - 20.0) * 72.0 / 25.4)
        return width_mm, height_mm, round(printable_w_pt, 1), round(printable_h_pt, 1)

    @staticmethod
    def _block_image_aspect_ratio(block: ContentBlock) -> float | None:
        """Infer visual width/height aspect ratio from pixels, formatting, or source bbox."""
        fmt = block.formatting or {}
        try:
            pw = float(fmt.get("width") or 0)
            ph = float(fmt.get("height") or 0)
            if pw > 0 and ph > 0:
                return pw / ph
        except (TypeError, ValueError):
            pass
        try:
            ar = float(fmt.get("aspect_ratio") or 0)
            if ar > 0:
                return ar
        except (TypeError, ValueError):
            pass
        bbox = fmt.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                bw = float(bbox[2]) - float(bbox[0])
                bh = float(bbox[3]) - float(bbox[1])
                if bw > 0 and bh > 0:
                    return bw / bh
            except (TypeError, ValueError):
                pass
        return None

    def _compute_bounded_image_dims(
        self,
        block: ContentBlock,
        *,
        max_width_pt: float,
        max_height_pt: float,
    ) -> tuple[str, str]:
        """Compute proportional `(width_expr, height_expr)` obeying strict width and height caps."""
        fmt = block.formatting or {}
        ar = self._block_image_aspect_ratio(block)
        natural_w = max_width_pt
        bbox = fmt.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                bw = float(bbox[2]) - float(bbox[0])
                if bw > 20.0:
                    natural_w = bw
            except (TypeError, ValueError):
                pass
        else:
            try:
                px_w = float(fmt.get("width", 0) or 0)
                dpi = float(fmt.get("ocr_dpi") or fmt.get("dpi") or 0)
                if px_w > 0 and dpi > 0:
                    natural_w = (px_w * 72.0) / dpi
            except (TypeError, ValueError):
                pass

        if ar and ar > 0:
            w = min(max_width_pt, max(60.0, natural_w))
            h = w / ar
            if h > max_height_pt:
                h = max_height_pt
                w = min(max_width_pt, h * ar)
            return f"{w:.1f}pt", f"{h:.1f}pt"
        return f"{max_width_pt:.1f}pt", f"{max_height_pt:.1f}pt"

    def _render_visuals_appendix_typst(
        self,
        deferred_figures: list[dict[str, Any]],
        *,
        heading_level: int = 1,
    ) -> str:
        """Render all deferred slide/document figures in a structured A4 Visuals Appendix."""
        if not deferred_figures:
            return ""
        h_eq = "=" * max(1, min(4, heading_level))
        lines: list[str] = [
            f"{h_eq} ပုံများ နောက်ဆက်တွဲ (Visuals Appendix)",
            "",
            "#set par(first-line-indent: 0pt, justify: false)",
            escape_typst_content(
                "စာသားစီးဆင်းမှု သန့်ရှင်းစေရန် ဤနောက်ဆက်တွဲအပိုင်းတွင် မူရင်းစာမျက်နှာအလိုက် ပုံများနှင့် ဇယားကွက်များကို စုစည်းဖော်ပြထားပါသည်။"
            ),
            "#v(0.5em)",
        ]
        for fig in deferred_figures:
            fig_num = int(fig["fig_num"])
            pg = fig.get("source_page")
            pg_label = f"စာမျက်နှာ {pg}" if pg is not None else "စာမျက်နှာ N/A"
            rel_asset = str(fig["rel_asset"])
            w_expr = str(fig["width_expr"])
            h_expr = str(fig["height_expr"])
            caption_rendered = str(fig.get("caption_rendered") or "").strip()
            cap_arg = ""
            if caption_rendered:
                cap_arg = (
                    ",\n  supplement: none,\n  numbering: none,"
                    f"\n  caption: figure.caption(separator: none)[#text(size: 9.2pt, fill: luma(75))[{caption_rendered}]]"
                )
            label_text = f"ပုံ {fig_num} — မူရင်း {pg_label} မှ ရုပ်ပုံအချက်အလက်"
            lines.append(
                "#block(width: 100%, breakable: false, above: 0.7em, below: 1.0em, "
                'stroke: (left: 2pt + luma(205)), inset: (left: 8pt, y: 4pt))[\n'
                "  #set par(first-line-indent: 0pt, justify: false)\n"
                f'  #text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), size: 9.8pt, weight: "bold")[{escape_typst_content(label_text)}]\n'
                "  #v(0.35em)\n"
                f'  #figure(\n    image("{escape_typst_string(rel_asset)}", width: {w_expr}, height: {h_expr}, fit: "contain"){cap_arg}\n  )\n'
                "]\n"
            )
        return "\n".join(lines)

    def _build_preamble_typst(
        self,
        doc_title: str,
        subtitle: str | None = None,
        include_toc: bool = False,
        *,
        layout_mode: str = "a4-reflow",
        slide_page_size_mm: tuple[float, float] | None = None,
    ) -> str:
        """Build Typst document metadata, Myanmar typography rules, banner, and optional TOC."""
        header_title = doc_title
        if len(header_title) > 85:
            cut = header_title[:85].rsplit(" ", 1)[0].strip()
            header_title = (cut if len(cut) >= 20 else header_title[:85]) + "…"

        if layout_mode == "preserve-slide":
            w_mm, h_mm = slide_page_size_mm or (297.0, 167.1)
            return "\n".join(
                [
                    "// Auto-generated by Agy Document Translator (Typst Myanmar Slide Exporter)",
                    f'#set document(title: "{escape_typst_string(doc_title)}", author: "Agy Document Translator")',
                    "#set page(",
                    f"  width: {w_mm:.1f}mm,",
                    f"  height: {h_mm:.1f}mm,",
                    "  margin: (top: 0.95cm, bottom: 1.05cm, left: 1.35cm, right: 1.35cm),",
                    "  header: align(right, text(size: 7.5pt, fill: luma(125))["
                    + escape_typst_content(header_title)
                    + "]),",
                    '  footer: align(center, context text(size: 7.5pt, fill: luma(125))[#counter(page).display("1 / 1", both: true)]),',
                    ")",
                    "#set text(",
                    f'  font: ("Pyidaungsu", "{self.body_font}", "Noto Sans Myanmar", "Noto Serif", "DejaVu Serif"),',
                    "  size: 9.2pt,",
                    '  lang: "my",',
                    ")",
                    '#set par(leading: 0.92em, spacing: 0.80em, first-line-indent: 0pt, justify: false, linebreaks: "optimized")',
                    "#show outline.entry: set text(size: 9pt)",
                    "#show outline.entry: set par(first-line-indent: 0pt, justify: false, leading: 0.85em)",
                    "#show heading: set par(first-line-indent: 0pt, justify: false, leading: 0.95em)",
                    "#show table: set par(first-line-indent: 0pt, justify: false)",
                    "#show raw: set par(first-line-indent: 0pt, justify: false)",
                    "#show list: set par(first-line-indent: 0pt, justify: false)",
                    "#show enum: set par(first-line-indent: 0pt, justify: false)",
                    f'#show heading: set text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), weight: "bold", fill: rgb("#1a202c"))',
                    "#show heading.where(level: 1): set text(size: 13.5pt)",
                    "#show heading.where(level: 2): set text(size: 11.5pt)",
                    "#show heading.where(level: 3): set text(size: 10.0pt)",
                    "#show heading.where(level: 4): set text(size: 9.5pt)",
                    "#show heading: set block(above: 0.85em, below: 0.72em, sticky: true)",
                    '#show math.equation: set text(font: ("New Computer Modern Math", "STIX Two Math", "DejaVu Math TeX Gyre"), fallback: true)',
                    f'#show raw: set text(font: ("{self.mono_font}", "DejaVu Sans Mono"), size: 8.4pt)',
                    "",
                ]
            )

        header_lines = [
            "// Auto-generated by Agy Document Translator (Typst Myanmar Exporter)",
            f'#set document(title: "{escape_typst_string(doc_title)}", author: "Agy Document Translator")',
            "#set page(",
            '  paper: "a4",',
            "  margin: (top: 2.2cm, bottom: 2.2cm, left: 2.2cm, right: 2.2cm),",
            "  header: align(right, text(size: 8.5pt, fill: luma(120))["
            + escape_typst_content(header_title)
            + "]),",
            '  footer: align(center, context text(size: 8.5pt, fill: luma(120))[#counter(page).display("1 / 1", both: true)]),',
            ")",
            "#set text(",
            f'  font: ("Pyidaungsu", "{self.body_font}", "Noto Sans Myanmar", "Noto Serif", "DejaVu Serif"),',
            "  size: 10.5pt,",
            '  lang: "my",',
            ")",
            "// Burmese stacked glyphs need generous line leading (~1.6x visual line height)",
            f"#set par(leading: 0.95em, spacing: 1.05em, first-line-indent: (amount: {self.first_line_indent}, all: true), justify: true, linebreaks: \"optimized\")",
            "#show outline.entry: set text(size: 9.6pt)",
            "#show outline.entry: set par(first-line-indent: 0pt, justify: false, leading: 0.85em)",
            "#show outline.entry: set block(spacing: 0.72em)",
            "#show heading: set par(first-line-indent: 0pt, justify: false)",
            "#show table: set par(first-line-indent: 0pt, justify: false)",
            "#show raw: set par(first-line-indent: 0pt, justify: false)",
            "#show list: set par(first-line-indent: 0pt, justify: false)",
            "#show enum: set par(first-line-indent: 0pt, justify: false)",
            f'#show heading: set text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), weight: "bold", fill: rgb("#1a202c"))',
            "#show heading.where(level: 1): set text(size: 16pt)",
            "#show heading.where(level: 2): set text(size: 13.5pt)",
            "#show heading.where(level: 3): set text(size: 11.5pt)",
            "#show heading.where(level: 4): set text(size: 10.5pt)",
            "#show heading: set block(above: 1.2em, below: 0.7em, sticky: true)",
            '#show math.equation: set text(font: ("New Computer Modern Math", "STIX Two Math", "DejaVu Math TeX Gyre"), fallback: true)',
            f'#show raw: set text(font: ("{self.mono_font}", "DejaVu Sans Mono"), size: 9pt)',
            "",
        ]

        # Cover title banner (with optional source-book provenance subtitle in Chapter Mode)
        banner_lines = [
            "#block(width: 100%, below: 1.2em, stroke: (bottom: 0.75pt + luma(190)), inset: (bottom: 8pt))[",
            "  #set par(first-line-indent: 0pt, justify: false)",
            f'  #text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), size: 17pt, weight: "bold")[{escape_typst_content(doc_title)}]',
        ]
        if subtitle and subtitle.strip():
            banner_lines.append("  #v(0.35em)")
            banner_lines.append(
                f'  #text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), size: 9.5pt, fill: luma(95))[{escape_typst_content(subtitle.strip())}]'
            )
        banner_lines.extend(["]", ""])
        header_lines.extend(banner_lines)

        if include_toc:
            header_lines.extend(
                [
                    '#outline(title: text(size: 13pt, weight: "bold")[မာတိကာ], depth: 2, indent: 12.6pt)',
                    "#v(0.8em)",
                    "#line(length: 100%, stroke: 0.4pt + luma(210))",
                    "#pagebreak(weak: true)",
                    "",
                ]
            )
        return "\n".join(header_lines)

    def _try_render_source_equation_crop(
        self,
        block: ContentBlock,
        typ_dir: Path,
        source_pdf_path: str | Path | None,
    ) -> str | None:
        """Attempt source-preserving 300-DPI crop staging for a failed/rejected equation block."""
        if block.asset_path:
            staged = self._stage_asset(block.asset_path, typ_dir)
            if staged:
                return staged

        if not source_pdf_path or block.source_page is None:
            return None
        fmt = block.formatting or {}
        bbox = fmt.get("bbox") or fmt.get("source_bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None
        try:
            coords = [float(c) for c in bbox]
            page_num = int(block.source_page)
        except (TypeError, ValueError):
            return None
        if page_num < 1 or coords[2] <= coords[0] or coords[3] <= coords[1]:
            return None

        src_pdf = Path(source_pdf_path)
        if not src_pdf.is_file():
            return None

        try:
            import pymupdf as fitz

            with fitz.open(str(src_pdf)) as doc:
                if page_num > len(doc):
                    return None
                crop_path, crop_w, crop_h = render_equation_crop(
                    doc[page_num - 1],
                    coords,
                    typ_dir / "assets",
                    f"fallback_{block.block_id}",
                    dpi=300,
                )
            staged = self._stage_asset(crop_path, typ_dir)
            if staged:
                if block.formatting is None:
                    block.formatting = {}
                if not block.asset_path:
                    block.asset_path = crop_path
                block.formatting["width"] = crop_w
                block.formatting["height"] = crop_h
                block.formatting.setdefault("dpi", 300)
                block.formatting.setdefault("source_page", page_num)
                block.formatting.setdefault("source_bbox", [round(c, 2) for c in coords])
                return staged
        except Exception as exc:
            logger.warning(
                "Source equation crop fallback failed for block %s (p.%s): %s",
                block.block_id,
                block.source_page,
                exc,
            )
        return None

    def _render_blocks_typst(
        self,
        blocks: list[ContentBlock],
        typ_dir: Path,
        skip_cover_blocks: bool = False,
        failed_math_keys: set[str] | None = None,
        doc_id: str | None = None,
        source_pdf_path: str | Path | None = None,
        fallback_events: list[dict[str, Any]] | None = None,
        source_sha256: str | None = None,
        all_block_ids: list[str] | None = None,
        override_decisions: list[dict[str, Any]] | None = None,
        *,
        layout_mode: str = "a4-reflow",
        is_slide_deck: bool = False,
        content_width_pt: float = _MAX_CONTENT_WIDTH_PT,
        content_height_pt: float = _A4_PRINTABLE_BODY_HEIGHT_PT,
        deferred_figures: list[dict[str, Any]] | None = None,
        allow_slide_split: bool = True,
    ) -> tuple[str, dict[str, int]]:
        """Render a list of ordered ContentBlocks into Typst body markup + stats."""
        body_parts: list[str] = []
        stats = {
            "blocks_rendered": 0,
            "images_embedded": 0,
            "equation_images_embedded": 0,
            "inline_math_images_embedded": 0,
            "untranslated_warnings": 0,
            "math_native_verified": 0,
            "math_native_unverified": 0,
            "math_source_preserved": 0,
            "math_raster_fallbacks": 0,
            "math_reconstruction_failed": 0,
        }

        resolved_overrides = self.override_registry.resolve_for_blocks(
            blocks,
            doc_id=doc_id,
            source_sha256=source_sha256,
            all_block_ids=all_block_ids,
        )
        for dec in resolved_overrides.decisions:
            if override_decisions is not None:
                override_decisions.append(dec.to_dict())
            if dec.status == "accepted":
                logger.info(
                    "Accepted verified override %s for block %s (%s)",
                    dec.override_id,
                    dec.block_id,
                    dec.reason,
                )
            elif dec.status == "rejected":
                logger.warning(
                    "Rejected verified override %s for block %s (%s)",
                    dec.override_id,
                    dec.block_id,
                    dec.reason,
                )
        v_imath_by_block = resolved_overrides.inline_math_by_block
        v_display = resolved_overrides.display_math
        v_tables = resolved_overrides.table_blocks
        v_markup = resolved_overrides.block_markup
        v_merged = resolved_overrides.merged_into_table

        def stager(p: str) -> str | None:
            rel = self._stage_asset(p, typ_dir)
            if rel:
                stats["inline_math_images_embedded"] += 1
            return rel

        text_pages_in_scope = {
            b.source_page
            for b in blocks
            if b.source_page is not None
            and b.block_type in ("heading", "paragraph", "list", "table", "footnote", "citation")
            and bool((b.translated_text or b.source_text or "").strip())
        }
        has_any_text_in_scope = any(
            b.block_type in ("heading", "paragraph", "list", "table", "footnote", "citation")
            and bool((b.translated_text or b.source_text or "").strip())
            for b in blocks
        )

        i = 0
        while i < len(blocks):
            block = blocks[i]
            btype = block.block_type
            blk_fmt = block.formatting or {}
            blk_imath = blk_fmt.get("inline_math") if isinstance(blk_fmt.get("inline_math"), list) else None
            v_imath = v_imath_by_block.get(block.block_id, {})

            # Exclude running source headers/footers (Typst handles page headers/footers)
            if btype in ("header", "footer"):
                i += 1
                continue

            # Cover title/subtitle blocks are already rendered in the cover banner
            if skip_cover_blocks and (blk_fmt.get("is_document_title") or blk_fmt.get("is_document_subtitle")):
                stats["blocks_rendered"] += 1
                i += 1
                continue

            if block.block_id in v_tables:
                body_parts.append(v_tables[block.block_id])
                stats["blocks_rendered"] += 1
                i += 1
                continue

            if block.block_id in v_markup:
                body_parts.append(v_markup[block.block_id])
                stats["blocks_rendered"] += 1
                i += 1
                continue

            if block.block_id in v_merged:
                stats["blocks_rendered"] += 1
                i += 1
                continue

            if (
                layout_mode == "preserve-slide"
                and allow_slide_split
                and btype in ("heading", "paragraph", "list")
                and not blk_fmt.get("is_card")
                and isinstance(blk_fmt.get("bbox"), (list, tuple))
                and len(blk_fmt["bbox"]) == 4
            ):
                # Pair left-column prose with a right-column vector diagram (+ legend) on the same slide
                cur_pg = block.source_page
                vc_idx: int | None = None
                for look_idx in range(i + 1, min(len(blocks), i + 10)):
                    lb = blocks[look_idx]
                    if lb.source_page is not None and cur_pg is not None and lb.source_page != cur_pg:
                        break
                    if lb.block_type in ("header", "footer"):
                        continue
                    lfmt = lb.formatting or {}
                    if (
                        lb.block_type in ("figure", "image")
                        and str(lfmt.get("source_type") or "") == "vector_crop"
                        and lb.asset_path
                    ):
                        lbb = lfmt.get("bbox")
                        if isinstance(lbb, (list, tuple)) and len(lbb) == 4 and float(lbb[0]) >= 450.0:
                            vc_idx = look_idx
                        break
                    if lb.block_type in ("figure", "image", "table", "equation", "code") or lfmt.get("is_card"):
                        break

                if vc_idx is not None:
                    vc_blk = blocks[vc_idx]
                    vc_x0 = float((vc_blk.formatting or {}).get("bbox", [0.0])[0])
                    vc_x1 = float((vc_blk.formatting or {}).get("bbox", [0, 0, 1280])[2])
                    left_cand = [
                        b
                        for b in blocks[i:vc_idx]
                        if b.block_type not in ("header", "footer")
                    ]
                    all_left_of_chart = bool(left_cand) and all(
                        isinstance((b.formatting or {}).get("bbox"), (list, tuple))
                        and len((b.formatting or {})["bbox"]) == 4
                        and float((b.formatting or {})["bbox"][2]) <= vc_x0 - 8.0
                        for b in left_cand
                    )
                    if all_left_of_chart:
                        right_end = vc_idx + 1
                        while right_end < len(blocks):
                            rb = blocks[right_end]
                            if rb.source_page is not None and cur_pg is not None and rb.source_page != cur_pg:
                                break
                            if rb.block_type in ("header", "footer"):
                                right_end += 1
                                continue
                            rbb = (rb.formatting or {}).get("bbox")
                            if (
                                rb.block_type in ("paragraph", "caption", "footnote", "citation")
                                and isinstance(rbb, (list, tuple))
                                and len(rbb) == 4
                                and float(rbb[0]) >= vc_x0 - 30.0
                                and (float(rbb[2]) - float(rbb[0])) <= (vc_x1 - vc_x0 + 80.0)
                            ):
                                right_end += 1
                                continue
                            break

                        left_body, left_stats = self._render_blocks_typst(
                            blocks[i:vc_idx],
                            typ_dir,
                            skip_cover_blocks=skip_cover_blocks,
                            failed_math_keys=failed_math_keys,
                            doc_id=doc_id,
                            source_pdf_path=source_pdf_path,
                            fallback_events=fallback_events,
                            source_sha256=source_sha256,
                            all_block_ids=all_block_ids,
                            override_decisions=override_decisions,
                            layout_mode=layout_mode,
                            is_slide_deck=is_slide_deck,
                            content_width_pt=round(content_width_pt * 0.56, 1),
                            content_height_pt=content_height_pt,
                            deferred_figures=deferred_figures,
                            allow_slide_split=False,
                        )
                        right_body, right_stats = self._render_blocks_typst(
                            blocks[vc_idx:right_end],
                            typ_dir,
                            skip_cover_blocks=skip_cover_blocks,
                            failed_math_keys=failed_math_keys,
                            doc_id=doc_id,
                            source_pdf_path=source_pdf_path,
                            fallback_events=fallback_events,
                            source_sha256=source_sha256,
                            all_block_ids=all_block_ids,
                            override_decisions=override_decisions,
                            layout_mode=layout_mode,
                            is_slide_deck=is_slide_deck,
                            content_width_pt=round(content_width_pt * 0.40, 1),
                            content_height_pt=content_height_pt * 0.86,
                            deferred_figures=deferred_figures,
                            allow_slide_split=False,
                        )
                        for sub_st in (left_stats, right_stats):
                            for sk, sv in sub_st.items():
                                stats[sk] = stats.get(sk, 0) + sv
                        body_parts.append(
                            "#block(width: 100%, above: 0.2em, below: 0.7em)[#grid(\n"
                            "  columns: (1fr, 40%),\n"
                            "  gutter: 14pt,\n"
                            "  align: top,\n"
                            f"  [\n{left_body.strip()}\n  ],\n"
                            f"  [\n{right_body.strip()}\n  ],\n"
                            ")]\n"
                        )
                        i = right_end
                        continue

            if btype == "heading":
                txt, is_fallback = self._effective_text(block)
                if is_fallback:
                    stats["untranslated_warnings"] += 1
                if txt:
                    level = int(blk_fmt.get("heading_level", 2) or 2)
                    level = max(1, min(4, level))
                    prefix = "=" * level
                    single_line = re.sub(r"\s+", " ", txt).strip()
                    # Prevent ugly mid-parenthetical wrapping inside headings and #outline entries
                    single_line = re.sub(
                        r"\(([^()\n]{2,34})\)",
                        lambda m: "(" + m.group(1).replace(" ", "\u00A0") + ")",
                        single_line,
                    )
                    body_parts.append(
                        f"{prefix} {_render_rich_text_typst(single_line, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page)}\n"
                    )
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype in ("figure", "image"):
                rel_asset = self._stage_asset(block.asset_path or "", typ_dir)
                if rel_asset:
                    caption_arg = ""
                    caption_rendered = ""
                    next_after_img = i + 1
                    if i + 1 < len(blocks) and blocks[i + 1].block_type == "caption":
                        cap_blk = blocks[i + 1]
                        cap_txt, cap_fb = self._effective_text(cap_blk)
                        if cap_fb:
                            stats["untranslated_warnings"] += 1
                        if cap_txt:
                            cap_imath = (cap_blk.formatting or {}).get("inline_math")
                            cap_v_imath = v_imath_by_block.get(cap_blk.block_id, {})
                            caption_rendered = _render_rich_text_typst(
                                cap_txt, inline_math=cap_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=cap_v_imath, fallback_events=fallback_events, block_id=cap_blk.block_id, source_page=cap_blk.source_page
                            )
                            caption_arg = (
                                ",\n  supplement: none,\n  numbering: none,"
                                f"\n  caption: figure.caption(separator: none)[#text(size: 9.2pt, fill: luma(75))[{caption_rendered}]]"
                            )
                            stats["blocks_rendered"] += 1
                            next_after_img = i + 2

                    is_paired_with_text = (
                        (block.source_page in text_pages_in_scope)
                        if block.source_page is not None
                        else has_any_text_in_scope
                    )

                    if layout_mode == "images-separate":
                        if deferred_figures is not None:
                            fig_num = len(deferred_figures) + 1
                            w_expr, h_expr = self._compute_bounded_image_dims(
                                block,
                                max_width_pt=450.0,
                                max_height_pt=280.0,
                            )
                            deferred_figures.append(
                                {
                                    "fig_num": fig_num,
                                    "source_page": block.source_page,
                                    "rel_asset": rel_asset,
                                    "width_expr": w_expr,
                                    "height_expr": h_expr,
                                    "caption_rendered": caption_rendered,
                                }
                            )
                        else:
                            fig_num = stats["images_embedded"] + 1
                        pg_suffix = f" — စာမျက်နှာ {block.source_page}" if block.source_page is not None else ""
                        marker_label = f"[ပုံ {fig_num}{pg_suffix}]"
                        marker_body = f'#text(weight: "bold", fill: rgb("#2d5be3"))[{escape_typst_content(marker_label)}]'
                        if caption_rendered:
                            marker_body += f" #text(size: 9.2pt, fill: luma(75))[— {caption_rendered}]"
                        body_parts.append(
                            '#block(width: 100%, above: 0.55em, below: 0.65em, '
                            'stroke: (left: 2pt + rgb("#4b6fd6")), fill: rgb("#f6f8fc"), '
                            "inset: (x: 8pt, y: 5pt), radius: 2pt)["
                            "#set par(first-line-indent: 0pt, justify: false)\n"
                            f"{marker_body}]\n"
                        )
                        stats["blocks_rendered"] += 1
                        stats["images_embedded"] += 1
                        i = next_after_img
                        continue

                    if layout_mode == "preserve-slide":
                        img_ar = self._block_image_aspect_ratio(block)
                        if allow_slide_split and is_paired_with_text and img_ar is not None and img_ar < 0.95:
                            side_blocks: list[ContentBlock] = []
                            k = next_after_img
                            while k < len(blocks):
                                nb = blocks[k]
                                if nb.source_page is not None and block.source_page is not None and nb.source_page != block.source_page:
                                    break
                                if nb.block_type in ("header", "footer"):
                                    k += 1
                                    continue
                                if nb.block_type in ("figure", "image") or (nb.formatting or {}).get("is_card"):
                                    break
                                side_blocks.append(nb)
                                k += 1
                            if side_blocks:
                                left_col_w = round(content_width_pt * 0.34, 1)
                                left_max_h = round(min(content_height_pt * 0.88, 365.0), 1)
                                lw_expr, lh_expr = self._compute_bounded_image_dims(
                                    block,
                                    max_width_pt=left_col_w,
                                    max_height_pt=left_max_h,
                                )
                                sub_body, sub_stats = self._render_blocks_typst(
                                    side_blocks,
                                    typ_dir,
                                    skip_cover_blocks=skip_cover_blocks,
                                    failed_math_keys=failed_math_keys,
                                    doc_id=doc_id,
                                    source_pdf_path=source_pdf_path,
                                    fallback_events=fallback_events,
                                    source_sha256=source_sha256,
                                    all_block_ids=all_block_ids,
                                    override_decisions=override_decisions,
                                    layout_mode=layout_mode,
                                    is_slide_deck=is_slide_deck,
                                    content_width_pt=round(content_width_pt * 0.62, 1),
                                    content_height_pt=content_height_pt,
                                    deferred_figures=deferred_figures,
                                    allow_slide_split=False,
                                )
                                for sk, sv in sub_stats.items():
                                    stats[sk] = stats.get(sk, 0) + sv
                                body_parts.append(
                                    "#grid(\n"
                                    "  columns: (34%, 1fr),\n"
                                    "  gutter: 14pt,\n"
                                    "  align: top,\n"
                                    f'  [#figure(\n    image("{escape_typst_string(rel_asset)}", width: {lw_expr}, height: {lh_expr}, fit: "contain"){caption_arg}\n  )],\n'
                                    f"  [\n{sub_body.strip()}\n  ],\n"
                                    ")\n"
                                )
                                stats["blocks_rendered"] += 1
                                stats["images_embedded"] += 1
                                i = k
                                continue

                        slide_img_max_h = content_height_pt * (0.50 if is_paired_with_text else 0.84)
                        slide_img_max_w = content_width_pt * 0.94
                        sw_expr, sh_expr = self._compute_bounded_image_dims(
                            block,
                            max_width_pt=slide_img_max_w,
                            max_height_pt=slide_img_max_h,
                        )
                        body_parts.append(
                            "#block(width: 100%, above: 0.3em, below: 0.55em)[#align(center)[#figure(\n"
                            f'  image("{escape_typst_string(rel_asset)}", width: {sw_expr}, height: {sh_expr}, fit: "contain"){caption_arg}\n'
                            ")]]\n"
                        )
                        stats["blocks_rendered"] += 1
                        stats["images_embedded"] += 1
                        i = next_after_img
                        continue

                    if is_slide_deck and is_paired_with_text:
                        paired_max_h = _A4_PRINTABLE_BODY_HEIGHT_PT * _A4_PAIRED_IMAGE_MAX_HEIGHT_RATIO
                        aw_expr, ah_expr = self._compute_bounded_image_dims(
                            block,
                            max_width_pt=_MAX_CONTENT_WIDTH_PT,
                            max_height_pt=paired_max_h,
                        )
                        fig_markup = (
                            '#align(center)[#figure(\n'
                            f'  image("{escape_typst_string(rel_asset)}", width: {aw_expr}, height: {ah_expr}, fit: "contain"){caption_arg}\n'
                            ")]"
                        )
                        pair_slice: list[ContentBlock] = []
                        pair_chars = 0
                        has_heading_in_pair = False
                        k = next_after_img
                        while k < len(blocks) and len(pair_slice) < 3:
                            nb = blocks[k]
                            if nb.source_page is not None and block.source_page is not None and nb.source_page != block.source_page:
                                break
                            if nb.block_type in ("header", "footer"):
                                k += 1
                                continue
                            if nb.block_type not in ("heading", "paragraph", "list", "footnote", "citation") or (nb.formatting or {}).get("is_card"):
                                break
                            if nb.block_id in v_tables or nb.block_id in v_markup or nb.block_id in v_merged:
                                break
                            ntxt = (nb.translated_text or nb.source_text or "").strip()
                            if pair_slice and pair_chars + len(ntxt) > 550:
                                break
                            pair_slice.append(nb)
                            pair_chars += len(ntxt)
                            if nb.block_type == "heading":
                                has_heading_in_pair = True
                            k += 1
                            if len(pair_slice) >= 2 and has_heading_in_pair:
                                break
                            if not has_heading_in_pair and len(pair_slice) >= 1 and pair_chars >= 220:
                                break

                        if pair_slice:
                            sub_body, sub_stats = self._render_blocks_typst(
                                pair_slice,
                                typ_dir,
                                skip_cover_blocks=skip_cover_blocks,
                                failed_math_keys=failed_math_keys,
                                doc_id=doc_id,
                                source_pdf_path=source_pdf_path,
                                fallback_events=fallback_events,
                                source_sha256=source_sha256,
                                all_block_ids=all_block_ids,
                                override_decisions=override_decisions,
                                layout_mode=layout_mode,
                                is_slide_deck=is_slide_deck,
                                content_width_pt=content_width_pt,
                                content_height_pt=content_height_pt,
                                deferred_figures=deferred_figures,
                                allow_slide_split=False,
                            )
                            for sk, sv in sub_stats.items():
                                stats[sk] = stats.get(sk, 0) + sv
                            body_parts.append(
                                "#block(width: 100%, breakable: false, above: 0.65em, below: 0.85em)[\n"
                                f"{fig_markup}\n"
                                "#v(0.55em)\n"
                                f"{sub_body.strip()}\n"
                                "]\n"
                            )
                            stats["blocks_rendered"] += 1
                            stats["images_embedded"] += 1
                            i = k
                            continue

                        body_parts.append(
                            f"#block(width: 100%, above: 0.65em, below: 0.85em)[{fig_markup}]\n"
                        )
                        stats["blocks_rendered"] += 1
                        stats["images_embedded"] += 1
                        i = next_after_img
                        continue

                    width_expr = self._compute_image_width_expr(block, is_equation=False)
                    body_parts.append(
                        f'#block(width: 100%, above: 1.0em, below: 1.25em)[#figure(\n  image("{escape_typst_string(rel_asset)}", width: {width_expr}){caption_arg}\n)]\n'
                    )
                    stats["blocks_rendered"] += 1
                    stats["images_embedded"] += 1
                    i = next_after_img
                    continue
                i += 1
                continue

            if btype == "equation":
                verified_math = v_display.get(block.block_id)
                disp_key = f"display:{block.block_id}"
                if verified_math and (not failed_math_keys or disp_key not in failed_math_keys):
                    body_parts.append(
                        f"#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ {verified_math} $]]\n"
                    )
                    stats["blocks_rendered"] += 1
                    stats["math_native_verified"] += 1
                    i += 1
                    continue

                math_mode = str(blk_fmt.get("math_mode", "display"))
                if math_mode == "image_fallback" and block.asset_path:
                    rel_asset = self._stage_asset(block.asset_path, typ_dir)
                    if rel_asset:
                        width_expr = self._compute_image_width_expr(block, is_equation=True)
                        body_parts.append(
                            "#align(center)[#block(breakable: false, inset: (y: 4pt))["
                            f'#image("{escape_typst_string(rel_asset)}", width: {width_expr})'
                            "]]\n"
                        )
                        stats["blocks_rendered"] += 1
                        stats["equation_images_embedded"] += 1
                        if blk_fmt.get("math_status") == MathStatus.RASTER_FALLBACK.value:
                            stats["math_raster_fallbacks"] += 1
                            if fallback_events is not None:
                                fallback_events.append(
                                    {
                                        "block_id": block.block_id,
                                        "source_page": block.source_page,
                                        "scope": "display",
                                        "math_status": MathStatus.RASTER_FALLBACK.value,
                                        "math_fallback_reason": str(
                                            blk_fmt.get("math_fallback_reason") or "native_typst_reconstruction_empty"
                                        ),
                                        "math_requires_verification": True,
                                    }
                                )
                        else:
                            stats["math_source_preserved"] += 1
                        i += 1
                        continue

                math_typst = str(blk_fmt.get("math_typst") or "").strip()
                if (
                    math_mode == "typst"
                    and math_typst
                    and (not failed_math_keys or disp_key not in failed_math_keys)
                ):
                    body_parts.append(
                        f"#block(width: 100%, breakable: false, above: 0.9em, below: 0.9em)[#align(center)[$ {wrap_burmese_in_typst_math(math_typst)} $]]\n"
                    )
                    stats["blocks_rendered"] += 1
                    if blk_fmt.get("math_status") == MathStatus.NATIVE_VERIFIED.value:
                        stats["math_native_verified"] += 1
                    else:
                        stats["math_native_unverified"] += 1
                    i += 1
                    continue

                if block.formatting is None:
                    block.formatting = {}
                blk_fmt = block.formatting
                rejected_probe = bool(failed_math_keys and disp_key in failed_math_keys)
                reason = (
                    "typst_compile_rejected"
                    if rejected_probe
                    else str(blk_fmt.get("math_fallback_reason") or "native_typst_reconstruction_unavailable")
                )
                rel_crop = self._try_render_source_equation_crop(block, typ_dir, source_pdf_path)
                if rel_crop:
                    blk_fmt["math_mode"] = "image_fallback"
                    set_math_status(
                        blk_fmt,
                        MathStatus.RASTER_FALLBACK,
                        reason=reason,
                        requires_verification=True,
                    )
                    if block.source_page is not None:
                        blk_fmt.setdefault("source_page", block.source_page)
                    width_expr = self._compute_image_width_expr(block, is_equation=True)
                    body_parts.append(
                        "#align(center)[#block(breakable: false, inset: (y: 4pt))["
                        f'#image("{escape_typst_string(rel_crop)}", width: {width_expr})'
                        "]]\n"
                    )
                    stats["blocks_rendered"] += 1
                    stats["equation_images_embedded"] += 1
                    stats["math_raster_fallbacks"] += 1
                    if fallback_events is not None:
                        fallback_events.append(
                            {
                                "block_id": block.block_id,
                                "source_page": block.source_page,
                                "scope": "display",
                                "math_status": MathStatus.RASTER_FALLBACK.value,
                                "math_fallback_reason": reason,
                                "math_requires_verification": True,
                            }
                        )
                    logger.warning(
                        "Equation block %s (p.%s) fell back to source crop (%s)",
                        block.block_id,
                        block.source_page,
                        reason,
                    )
                    i += 1
                    continue

                fail_reason = reason if ("unavailable" in reason or "crop" in reason) else f"{reason}; source_crop_unavailable"
                set_math_status(
                    blk_fmt,
                    MathStatus.RECONSTRUCTION_FAILED,
                    reason=fail_reason,
                    requires_verification=True,
                )
                eq_text = (block.source_text or str(blk_fmt.get("math_latex") or "")).strip()
                display_source = eq_text if eq_text else "[Source equation text unavailable]"
                body_parts.append(
                    '#block(width: 100%, breakable: false, fill: rgb("#fffbeb"), stroke: (left: 2.5pt + rgb("#b45309")), '
                    "inset: (x: 10pt, y: 7pt), radius: 2pt, above: 0.85em, below: 0.85em)["
                    "#set par(first-line-indent: 0pt, justify: false)\n"
                    '#text(size: 7.8pt, weight: "bold", fill: rgb("#92400e"))[Math reconstruction failed — source preserved (verification required)]\n'
                    "#v(2pt)\n"
                    f'#text(font: ("{self.math_font}", "{self.mono_font}", "{self.body_font}"), size: 10pt)'
                    f"[{escape_typst_content(display_source)}]"
                    "]\n"
                )
                stats["blocks_rendered"] += 1
                stats["math_reconstruction_failed"] += 1
                if fallback_events is not None:
                    fallback_events.append(
                        {
                            "block_id": block.block_id,
                            "source_page": block.source_page,
                            "scope": "display",
                            "math_status": MathStatus.RECONSTRUCTION_FAILED.value,
                            "math_fallback_reason": fail_reason,
                            "math_requires_verification": True,
                        }
                    )
                logger.warning(
                    "Equation block %s (p.%s) marked reconstruction_failed (%s)",
                    block.block_id,
                    block.source_page,
                    fail_reason,
                )
                i += 1
                continue

            if btype == "code":
                code_text = block.source_text or ""
                if code_text.strip():
                    escaped_str = escape_typst_string(code_text)
                    body_parts.append(
                        "#block(width: 100%, fill: rgb(\"#f6f8fa\"), stroke: 0.6pt + rgb(\"#d0d7de\"), "
                        "inset: 10pt, radius: 4pt, above: 0.85em, below: 0.85em, breakable: true)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        f'#raw("{escaped_str}", block: true)'
                        "]\n"
                    )
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "table":
                txt, is_fallback = self._effective_text(block)
                if is_fallback:
                    stats["untranslated_warnings"] += 1
                rows = _parse_markdown_table(txt)
                if not rows:
                    raw_rows = blk_fmt.get("table_cells") or blk_fmt.get("table_rows")
                    if isinstance(raw_rows, list) and len(raw_rows) >= 1:
                        max_c = max((len(r) for r in raw_rows), default=0)
                        if max_c >= 2:
                            rows = [[str(c) for c in r] + [""] * (max_c - len(r)) for r in raw_rows]

                if rows and len(rows[0]) >= 2:
                    row_count = len(rows)
                    col_count = len(rows[0])
                    has_header_row = bool(blk_fmt.get("has_header_row", True))
                    math_cell_typst = blk_fmt.get("math_cell_typst") or {}
                    math_cells = blk_fmt.get("math_cell_assets") or {}
                    max_cell_pt = max(60.0, (content_width_pt / col_count) - 12.0)

                    # Proportional column weights so narrow columns (Op, f(x)) don't waste space
                    col_scores = [4.0] * col_count
                    for r_i, row in enumerate(rows):
                        for c_i in range(col_count):
                            cell_s = row[c_i] if c_i < len(row) else ""
                            ck = f"{r_i},{c_i}"
                            if isinstance(math_cell_typst.get(ck), dict) and math_cell_typst[ck].get("typst"):
                                # Fractions stack vertically, while inline polynomial RHS needs realistic room
                                score = min(28.0, max(6.0, len(re.sub(r"\s+", " ", cell_s)) * 0.72))
                            else:
                                # Myanmar glyphs are slightly wider per codepoint on average
                                my_cnt = len(re.findall(r"[\u1000-\u109F]", cell_s))
                                asc_cnt = max(0, len(cell_s) - my_cnt)
                                score = min(60.0, my_cnt * 1.15 + asc_cnt * 0.95)
                            if score > col_scores[c_i]:
                                col_scores[c_i] = score
                    mean_score = max(1.0, sum(col_scores) / col_count)
                    col_weights = [max(0.50, min(2.10, sc / mean_score)) for sc in col_scores]
                    col_spec = ", ".join(f"{w:.2f}fr" for w in col_weights)

                    # Build merged-cell span map and covered-cell set (clamped to table bounds)
                    span_map: dict[tuple[int, int], tuple[int, int]] = {}
                    covered: set[tuple[int, int]] = set()
                    for sp in blk_fmt.get("table_spans") or []:
                        if not isinstance(sp, dict):
                            continue
                        sr = int(sp.get("row", -1))
                        sc = int(sp.get("col", -1))
                        cs = max(1, int(sp.get("colspan", 1)))
                        rs = max(1, int(sp.get("rowspan", 1)))
                        if not (0 <= sr < row_count and 0 <= sc < col_count):
                            continue
                        cs = min(cs, col_count - sc)
                        rs = min(rs, row_count - sr)
                        if cs > 1 or rs > 1:
                            span_map[(sr, sc)] = (cs, rs)
                            for dr in range(rs):
                                for dc in range(cs):
                                    if dr == 0 and dc == 0:
                                        continue
                                    covered.add((sr + dr, sc + dc))

                    cell_lines: list[str] = []
                    for r_idx, row in enumerate(rows):
                        for c_idx, cell in enumerate(row):
                            if (r_idx, c_idx) in covered:
                                continue
                            cell_key = f"{r_idx},{c_idx}"
                            cell_typ = math_cell_typst.get(cell_key)
                            cell_meta = math_cells.get(cell_key)
                            t_expr = (
                                str(cell_typ.get("typst") or "").strip()
                                if isinstance(cell_typ, dict)
                                else ""
                            )
                            staged_cell = (
                                self._stage_asset(str(cell_meta.get("asset_path", "")), typ_dir)
                                if isinstance(cell_meta, dict)
                                else None
                            )
                            if t_expr and f"cell:{block.block_id}:{cell_key}" not in (failed_math_keys or ()):
                                inner_expr = f"[#box($ {wrap_burmese_in_typst_math(t_expr)} $)]"
                                stats["typst_equations_rendered"] = stats.get("typst_equations_rendered", 0) + 1
                            elif staged_cell:
                                px_w = float(cell_meta.get("width", 0) or 0)
                                dpi = float(cell_meta.get("dpi", 300) or 300)
                                nat_pt = (px_w * 72.0 / dpi) * 1.05 if px_w > 0 else max_cell_pt * 0.65
                                w_pt = max(14.0, min(max_cell_pt, nat_pt))
                                inner_expr = f'align(left + horizon)[#image("{escape_typst_string(staged_cell)}", width: {w_pt:.1f}pt)]'
                                stats["equation_images_embedded"] += 1
                            else:
                                cell_s = (cell or "").strip()
                                _short_math_ok = (
                                    not (has_header_row and r_idx == 0)
                                    and 1 <= len(cell_s) <= 16
                                    and not re.search(r"[\u1000-\u109F`\[\]]", cell_s)
                                    and "IMATH_" not in cell_s
                                    and "MATH_" not in cell_s
                                    and bool(re.fullmatch(r"[A-Za-z0-9\s+\-\u2212*/=(),.^_]+", cell_s))
                                    and not re.search(r"[A-Za-z]{3,}", cell_s)
                                    and cell_s.lower() not in {"or", "of", "in", "on", "to", "by", "as", "is", "no", "vs", "na", "ok", "op", "id"}
                                    and not cell_s.startswith(("=", "/", "*", "."))
                                    and not cell_s.endswith(("+", "-", "\u2212", "=", "/", "*", "."))
                                    and cell_s.count("(") == cell_s.count(")")
                                )
                                if _short_math_ok:
                                    cm_expr = cell_s.replace("\u2212", "-")
                                    inner_expr = f"[#box($ {cm_expr} $)]"
                                else:
                                    cell_rendered = _render_rich_text_typst(
                                        cell, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page
                                    )
                                    if has_header_row and r_idx == 0:
                                        hdr_rendered = re.sub(r"(?<![\[\\$#])([\u1000-\u109F]+)(?![\]])", r"#box[\1]", cell_rendered)
                                        inner_expr = f'text(weight: "bold")[{hdr_rendered}]'
                                    else:
                                        inner_expr = f"[{cell_rendered}]"

                            span_info = span_map.get((r_idx, c_idx))
                            if span_info is not None:
                                cs, rs = span_info
                                args_s = ["align: left + horizon"]
                                if cs > 1:
                                    args_s.append(f"colspan: {cs}")
                                if rs > 1:
                                    args_s.append(f"rowspan: {rs}")
                                body_bracket = inner_expr if inner_expr.startswith("[") else f"[#{inner_expr}]"
                                cell_lines.append(f"  table.cell({', '.join(args_s)}){body_bracket},")
                            elif inner_expr.startswith("["):
                                cell_lines.append(f"  table.cell(align: left + horizon){inner_expr},")
                            else:
                                cell_lines.append(f"  {inner_expr},")

                    fill_line = "  fill: (_, y) => if y == 0 { luma(238) },\n" if has_header_row else ""
                    breakable_arg = "breakable: false, " if (row_count <= 10 and layout_mode != "preserve-slide") else ""
                    tbl_font_pt = "8.2pt" if layout_mode == "preserve-slide" else "9pt"
                    tbl_inset_pt = "3.5pt" if layout_mode == "preserve-slide" else "5pt"
                    tbl_above_em = "0.5em" if layout_mode == "preserve-slide" else "1.35em"
                    tbl_below_em = "0.55em" if layout_mode == "preserve-slide" else "1.2em"
                    body_parts.append(
                        f'#block({breakable_arg}width: 100%, above: {tbl_above_em}, below: {tbl_below_em})[#set par(first-line-indent: 0pt, justify: false)\n#show math.equation.where(block: true): set align(left)\n#text(font: ("Pyidaungsu", "{self.heading_font}", "Noto Sans Myanmar", "DejaVu Sans"), size: {tbl_font_pt})[\n'
                        f"#table(\n  columns: ({col_spec}),\n  align: left + horizon,\n  stroke: 0.5pt + luma(185),\n  inset: {tbl_inset_pt},\n"
                        + fill_line
                        + "\n".join(cell_lines)
                        + "\n)]]\n"
                    )
                    stats["blocks_rendered"] += 1
                elif txt:
                    body_parts.append(
                        "#block(width: 100%, above: 1.35em, below: 1.2em, stroke: 0.5pt + luma(190), inset: 6pt)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        + _render_rich_text_typst(txt, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page)
                        + "]\n"
                    )
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "caption":
                txt, is_fallback = self._effective_text(block)
                if is_fallback:
                    stats["untranslated_warnings"] += 1
                if txt:
                    cap_rendered = _render_rich_text_typst(
                        txt, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page
                    )
                    body_parts.append(
                        "#block(width: 100%, above: 1.5em, below: 1.0em)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        f"#text(size: 9.2pt, fill: luma(75))[{cap_rendered}]"
                        "]\n"
                    )
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype == "list":
                txt, is_fallback = self._effective_text(block)
                if is_fallback:
                    stats["untranslated_warnings"] += 1
                if not txt:
                    i += 1
                    continue

                runs = _parse_list_block_runs(txt)
                if len(runs) == 1 and runs[0]["kind"] == "ordered":
                    numbering = runs[0]["numbering"]
                    combined_items: list[tuple[int, str]] = list(runs[0]["items"])
                    combined_imath: list[dict[str, Any]] = list(blk_imath or [])
                    combined_v_imath: dict[str, str] = dict(v_imath)
                    stats["blocks_rendered"] += 1
                    j = i + 1
                    while j < len(blocks):
                        nxt = blocks[j]
                        if nxt.block_type in ("header", "footer"):
                            j += 1
                            continue
                        if nxt.block_type != "list":
                            break
                        nxt_txt, nxt_fb = self._effective_text(nxt)
                        if not nxt_txt:
                            j += 1
                            continue
                        nxt_runs = _parse_list_block_runs(nxt_txt)
                        if (
                            len(nxt_runs) == 1
                            and nxt_runs[0]["kind"] == "ordered"
                            and nxt_runs[0]["numbering"] == numbering
                        ):
                            if nxt_fb:
                                stats["untranslated_warnings"] += 1
                            combined_items.extend(nxt_runs[0]["items"])
                            nxt_im = (nxt.formatting or {}).get("inline_math")
                            if isinstance(nxt_im, list):
                                combined_imath.extend(nxt_im)
                            combined_v_imath.update(v_imath_by_block.get(nxt.block_id, {}))
                            stats["blocks_rendered"] += 1
                            j += 1
                        else:
                            break
                    body_parts.append(
                        _render_enum_typst(
                            numbering,
                            combined_items,
                            inline_math=combined_imath,
                            failed_math_keys=failed_math_keys,
                            asset_stager=stager, verified_imath=combined_v_imath,
                            fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page,
                        )
                    )
                    i = j
                    continue

                # Coalesce consecutive checkbox list blocks (e.g., Launch checklist items) into a unified #list
                if (
                    len(runs) == 1
                    and runs[0]["kind"] == "unordered"
                    and runs[0].get("marker") in ("☐", "☑", "✓")
                ):
                    cb_marker = str(runs[0]["marker"])
                    combined_cb: list[str] = list(runs[0]["items"])
                    combined_imath: list[dict[str, Any]] = list(blk_imath or [])
                    combined_v_imath: dict[str, str] = dict(v_imath)
                    stats["blocks_rendered"] += 1
                    j = i + 1
                    while j < len(blocks):
                        nxt = blocks[j]
                        if nxt.block_type in ("header", "footer"):
                            j += 1
                            continue
                        if nxt.block_type != "list":
                            break
                        nxt_txt, nxt_fb = self._effective_text(nxt)
                        if not nxt_txt:
                            j += 1
                            continue
                        nxt_runs = _parse_list_block_runs(nxt_txt)
                        if (
                            len(nxt_runs) == 1
                            and nxt_runs[0]["kind"] == "unordered"
                            and nxt_runs[0].get("marker") == cb_marker
                        ):
                            if nxt_fb:
                                stats["untranslated_warnings"] += 1
                            combined_cb.extend(nxt_runs[0]["items"])
                            nxt_im = (nxt.formatting or {}).get("inline_math")
                            if isinstance(nxt_im, list):
                                combined_imath.extend(nxt_im)
                            combined_v_imath.update(v_imath_by_block.get(nxt.block_id, {}))
                            stats["blocks_rendered"] += 1
                            j += 1
                        else:
                            break
                    cb_items_typ = "\n".join(
                        f"  [{_render_rich_text_typst(item, inline_math=combined_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=combined_v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page)}],"
                        for item in combined_cb
                    )
                    body_parts.append(
                        f'#list(marker: [{cb_marker}], tight: false, spacing: 0.7em,\n{cb_items_typ}\n)\n'
                    )
                    i = j
                    continue

                rendered_chunks: list[str] = []
                for run in runs:
                    if run["kind"] == "ordered":
                        rendered_chunks.append(
                            _render_enum_typst(
                                run["numbering"],
                                run["items"],
                                inline_math=blk_imath,
                                failed_math_keys=failed_math_keys,
                                asset_stager=stager, verified_imath=v_imath,
                                fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page,
                            )
                        )
                    elif run.get("marker") in ("☐", "☑", "✓"):
                        rm = str(run["marker"])
                        cb_items_typ = "\n".join(
                            f"  [{_render_rich_text_typst(item, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page)}],"
                            for item in run["items"]
                        )
                        rendered_chunks.append(
                            f'#list(marker: [{rm}], tight: false, spacing: 0.7em,\n{cb_items_typ}\n)\n'
                        )
                    else:
                        bullet_lines = [
                            f"- {_render_rich_text_typst(item, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page)}"
                            for item in run["items"]
                        ]
                        rendered_chunks.append("\n".join(bullet_lines) + "\n")
                if rendered_chunks:
                    body_parts.append("\n".join(rendered_chunks))
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if btype in ("footnote", "citation"):
                txt, is_fallback = self._effective_text(block)
                if is_fallback:
                    stats["untranslated_warnings"] += 1
                if txt:
                    fn_rendered = _render_rich_text_typst(
                        txt, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page
                    )
                    body_parts.append(
                        "#block(width: 100%, stroke: (left: 1.5pt + luma(200)), inset: (left: 8pt, y: 2pt), above: 0.85em, below: 0.75em)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        f"#text(size: 9pt, fill: luma(85))[{fn_rendered}]"
                        "]\n"
                    )
                    stats["blocks_rendered"] += 1
                i += 1
                continue

            if blk_fmt.get("is_card"):
                card_run: list[ContentBlock] = [block]
                j = i + 1
                while j < len(blocks):
                    nxt_c = blocks[j]
                    if nxt_c.block_type in ("header", "footer"):
                        j += 1
                        continue
                    if (nxt_c.formatting or {}).get("is_card"):
                        card_run.append(nxt_c)
                        j += 1
                        continue
                    break

                grid_cols = int(blk_fmt.get("card_grid_cols", 1) or 1)
                use_grid = len(card_run) >= 2 and grid_cols in (2, 3)

                card_head_sz = "10.2pt" if layout_mode == "preserve-slide" else "13.5pt"
                card_body_sz = "8.4pt" if layout_mode == "preserve-slide" else "9.5pt"
                card_inset_pt = "6.5pt" if layout_mode == "preserve-slide" else "10pt"
                card_gutter_pt = "7pt" if layout_mode == "preserve-slide" else "10pt"

                def _render_single_card(cb: ContentBlock, *, in_grid: bool = False) -> str:
                    ctxt, cfb = self._effective_text(cb)
                    if cfb:
                        stats["untranslated_warnings"] += 1
                    stats["blocks_rendered"] += 1
                    c_imath = (cb.formatting or {}).get("inline_math")
                    c_v_imath = v_imath_by_block.get(cb.block_id, {})
                    if "\n" in ctxt:
                        head_part, body_part = ctxt.split("\n", 1)
                        head_typ = _render_rich_text_typst(
                            head_part.strip(), inline_math=c_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=c_v_imath, fallback_events=fallback_events, block_id=cb.block_id, source_page=cb.source_page
                        )
                        body_lines = [ln.strip() for ln in body_part.strip().splitlines() if ln.strip()]
                        raw_line_icons = (cb.formatting or {}).get("line_icons") or []
                        icon_by_line: dict[int, str] = {}
                        for li in raw_line_icons:
                            if not isinstance(li, dict) or not li.get("asset_path"):
                                continue
                            staged_ico = self._stage_asset(str(li["asset_path"]), typ_dir)
                            if staged_ico:
                                try:
                                    icon_by_line[int(li["line_index"])] = staged_ico
                                except (TypeError, ValueError):
                                    pass
                        rendered_body_items: list[str] = []
                        has_inline_icons = False
                        for l_idx, ln in enumerate(body_lines):
                            r_ln = _render_rich_text_typst(
                                ln, inline_math=c_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=c_v_imath, fallback_events=fallback_events, block_id=cb.block_id, source_page=cb.source_page
                            )
                            if not r_ln:
                                continue
                            staged_ico = icon_by_line.get(l_idx)
                            if staged_ico:
                                has_inline_icons = True
                                stats["images_embedded"] += 1
                                rendered_body_items.append(
                                    "#grid(columns: (13pt, 1fr), gutter: 5pt, align: horizon, "
                                    f'image("{escape_typst_string(staged_ico)}", width: 11pt, height: 11pt, fit: "contain"), '
                                    f"[{r_ln}])"
                                )
                            else:
                                rendered_body_items.append(r_ln)
                        if has_inline_icons:
                            body_typ = "\n#v(3pt)\n".join(
                                (it if it.startswith("#grid(") else f"#block(width: 100%, above: 0.1em, below: 0.1em)[{it}]")
                                for it in rendered_body_items
                            )
                        else:
                            body_typ = "\n#linebreak()\n".join(rendered_body_items)
                        inner_c = (
                            f'#text(font: ("{self.heading_font}", "DejaVu Sans"), size: {card_head_sz}, weight: "bold", fill: rgb("#2d5be3"))[{head_typ}]'
                            f"\n#v(2.5pt)\n"
                            f"#text(size: {card_body_sz})[{body_typ}]"
                        )
                    else:
                        inner_c = _render_rich_text_typst(
                            ctxt, inline_math=c_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=c_v_imath, fallback_events=fallback_events, block_id=cb.block_id, source_page=cb.source_page
                        )
                    prefix = "" if in_grid else "#"
                    spacing_arg = "" if in_grid else (
                        ", above: 0.45em, below: 0.50em"
                        if layout_mode == "preserve-slide"
                        else ", above: 0.6em, below: 0.65em"
                    )
                    return (
                        f'{prefix}block(width: 100%, height: auto, stroke: 0.6pt + rgb("#d8dee9"), '
                        f'fill: rgb("#fafbfd"), inset: {card_inset_pt}, radius: 4pt, breakable: false{spacing_arg})['
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        + inner_c
                        + "\n]"
                    )

                rendered_cards = [_render_single_card(cb, in_grid=use_grid) for cb in card_run]
                if use_grid:
                    cols_spec = ", ".join(["1fr"] * grid_cols)
                    card_wrap_above = "0.4em" if layout_mode == "preserve-slide" else "0.8em"
                    card_wrap_below = "0.45em" if layout_mode == "preserve-slide" else "0.9em"
                    body_parts.append(
                        f"#block(width: 100%, above: {card_wrap_above}, below: {card_wrap_below})[#grid(\n  columns: ({cols_spec}),\n  gutter: {card_gutter_pt},\n"
                        + ",\n".join(f"  {rc}" for rc in rendered_cards)
                        + "\n)]\n"
                    )
                else:
                    for rc in rendered_cards:
                        body_parts.append(rc + "\n")
                i = j
                continue

            # Default: paragraph (including inline math, hyperlinks, callouts, and blockquotes)
            txt, is_fallback = self._effective_text(block)
            if is_fallback:
                stats["untranslated_warnings"] += 1
            if txt:
                p_rendered = _render_rich_text_typst(
                    txt, inline_math=blk_imath, failed_math_keys=failed_math_keys, asset_stager=stager, verified_imath=v_imath, fallback_events=fallback_events, block_id=block.block_id, source_page=block.source_page
                )
                staged_lead_ico = (
                    self._stage_asset(str(blk_fmt["leading_icon_asset"]), typ_dir)
                    if blk_fmt.get("leading_icon_asset")
                    else None
                )
                if staged_lead_ico and not blk_fmt.get("is_callout") and not blk_fmt.get("is_blockquote"):
                    stats["images_embedded"] += 1
                    body_parts.append(
                        "#block(width: 100%, above: 0.35em, below: 0.45em)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        "#grid(columns: (14pt, 1fr), gutter: 6pt, align: horizon, "
                        f'image("{escape_typst_string(staged_lead_ico)}", width: 12pt, height: 12pt, fit: "contain"), '
                        f"[{p_rendered}])]\n"
                    )
                elif blk_fmt.get("is_callout"):
                    body_parts.append(
                        '#block(width: 100%, stroke: (left: 2.5pt + rgb("#4b6fd6")), fill: rgb("#f3f6fb"), '
                        "inset: 9pt, radius: 3pt, above: 0.85em, below: 0.9em, breakable: true)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        f"{p_rendered}]\n"
                    )
                elif blk_fmt.get("is_blockquote"):
                    body_parts.append(
                        "#block(width: 100%, stroke: (left: 2.5pt + luma(165)), fill: luma(250), "
                        "inset: (left: 10pt, right: 8pt, y: 6pt), above: 0.95em, below: 0.95em)["
                        "#set par(first-line-indent: 0pt, justify: false)\n"
                        f"{p_rendered}]\n"
                    )
                else:
                    body_parts.append(p_rendered + "\n")
                stats["blocks_rendered"] += 1
            i += 1

        return "\n".join(body_parts) + "\n", stats

    def _chapter_provenance_subtitle(
        self,
        ir: DocumentIR,
        all_blocks: list[ContentBlock],
        chapter: ChapterInfo,
    ) -> str:
        """Build a clean source-book provenance subtitle for standalone Chapter Mode PDFs."""
        book_title = self._derive_cover_title(ir, all_blocks, chapter_id=None)
        if ir.source_format in ("epub", "docx"):
            sec_num = chapter.start_page if chapter.start_page is not None else (chapter.order_index + 1)
            return f"{book_title} · {ir.source_format.upper()} #{sec_num} ({chapter.chapter_id})"
        sp = chapter.start_page
        ep = chapter.end_page
        if sp is not None and ep is not None:
            page_str = f"စာမျက်နှာ {sp}–{ep} (pp. {sp}–{ep})" if sp != ep else f"စာမျက်နှာ {sp} (p. {sp})"
        else:
            page_str = chapter.chapter_id
        return f"{book_title} · {page_str}"

    def _probe_invalid_typst_math(
        self,
        blocks: list[ContentBlock],
        temp_doc_dir: Path,
    ) -> set[str]:
        """Probe Typst display/inline math expressions via batch + bisection (`O(k log N)`)."""
        candidates: list[tuple[str, str, bool]] = []
        for blk in blocks:
            fmt = blk.formatting or {}
            if blk.block_type == "equation" and str(fmt.get("math_mode", "")) == "typst":
                expr = str(fmt.get("math_typst") or "").strip()
                if expr:
                    candidates.append((f"display:{blk.block_id}", expr, True))
            for im in fmt.get("inline_math") or []:
                if isinstance(im, dict) and im.get("token") and im.get("typst") and not im.get("use_image"):
                    candidates.append((f"inline:{im['token']}", str(im["typst"]).strip(), False))
            if blk.block_type == "table":
                for cell_key, cm in (fmt.get("math_cell_typst") or {}).items():
                    if isinstance(cm, dict) and str(cm.get("typst") or "").strip():
                        candidates.append((f"cell:{blk.block_id}:{cell_key}", str(cm["typst"]).strip(), False))

        failed: set[str] = set()
        if not candidates:
            return failed

        probe_typ = temp_doc_dir / "_math_probe.typ"
        probe_pdf = temp_doc_dir / "_math_probe.pdf"

        def _compile_batch(items: list[tuple[str, str, bool]]) -> bool:
            lines = [
                '#show math.equation: set text(font: ("New Computer Modern Math", "STIX Two Math", "DejaVu Math TeX Gyre"), fallback: true)'
            ]
            for _, expr, is_display in items:
                wrapped = wrap_burmese_in_typst_math(expr)
                lines.append(f"$ {wrapped} $" if is_display else f"A ${wrapped}$ B")
            probe_typ.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
            try:
                self.compile_typst(probe_typ, probe_pdf, temp_doc_dir)
                return True
            except TypstCompileError:
                return False

        def _bisect(items: list[tuple[str, str, bool]]) -> None:
            if not items:
                return
            if _compile_batch(items):
                return
            if len(items) == 1:
                failed.add(items[0][0])
                return
            mid = len(items) // 2
            _bisect(items[:mid])
            _bisect(items[mid:])

        try:
            _bisect(candidates)
        finally:
            probe_typ.unlink(missing_ok=True)
            probe_pdf.unlink(missing_ok=True)
        return failed

    def render_typst_source(
        self,
        ir: DocumentIR,
        typ_dir: Path,
        chapter_id: str | None = None,
        failed_math_keys: set[str] | None = None,
        *,
        translation_notes: list[Any] | None = None,
        notes_mode: str = "appendix",
        fallback_events: list[dict[str, Any]] | None = None,
        override_decisions: list[dict[str, Any]] | None = None,
        layout_mode: str | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Generate complete standalone Typst source document from DocumentIR."""
        mode_norm = (notes_mode or "appendix").strip().lower()
        if mode_norm not in {"none", "appendix", "chapter-end"}:
            raise ValueError(f"Unsupported notes_mode: {notes_mode!r}")

        eff_layout_mode = self._normalize_layout_mode(layout_mode)
        slide_geom = self._detect_slide_geometry(ir)
        is_slide_deck = bool(slide_geom.get("is_slide_deck", False))
        if eff_layout_mode == "preserve-slide":
            w_mm, h_mm, content_w_pt, content_h_pt = self._compute_slide_page_size_mm(slide_geom)
            slide_size_mm: tuple[float, float] | None = (w_mm, h_mm)
        else:
            slide_size_mm = None
            content_w_pt = _MAX_CONTENT_WIDTH_PT
            content_h_pt = _A4_PRINTABLE_BODY_HEIGHT_PT

        all_blocks = sorted(ir.blocks, key=lambda b: b.order_index)
        blocks = [b for b in all_blocks if chapter_id is None or b.chapter_id == chapter_id]

        subtitle: str | None = None
        if chapter_id:
            ch_obj = next((c for c in ir.chapters if c.chapter_id == chapter_id), None)
            if ch_obj is not None:
                doc_title = self._chapter_display_title(ch_obj, blocks)
                subtitle = self._chapter_provenance_subtitle(ir, all_blocks, ch_obj)
            else:
                doc_title = self._derive_cover_title(ir, blocks, chapter_id=chapter_id)
        else:
            doc_title = self._derive_cover_title(ir, blocks, chapter_id=None)

        raw_heading_count = sum(
            1
            for b in blocks
            if b.block_type == "heading"
            and not (b.formatting or {}).get("is_document_title")
            and not (b.formatting or {}).get("is_document_subtitle")
        )
        filtered_blocks = _drop_printed_toc_blocks(blocks)
        heading_count = sum(
            1
            for b in filtered_blocks
            if b.block_type == "heading"
            and not (b.formatting or {}).get("is_document_title")
            and not (b.formatting or {}).get("is_document_subtitle")
        )
        notes_typ = ""
        notes_cnt = 0
        if mode_norm != "none" and translation_notes:
            scoped_notes = _filter_active_notes(translation_notes, chapter_id=chapter_id)
            if scoped_notes:
                inline_math_by_block = {
                    b.block_id: list((b.formatting or {}).get("inline_math") or [])
                    for b in filtered_blocks
                    if isinstance((b.formatting or {}).get("inline_math"), list)
                    and (b.formatting or {}).get("inline_math")
                }
                notes_typ, notes_cnt = _render_translation_notes_typst(
                    scoped_notes,
                    heading_level=(1 if mode_norm == "appendix" else 2),
                    inline_math_by_block=inline_math_by_block,
                    failed_math_keys=failed_math_keys,
                    asset_stager=lambda p: self._stage_asset(p, typ_dir),
                )
                if notes_cnt:
                    heading_count += 1
                    raw_heading_count += 1

        include_toc = (heading_count >= 2) and (eff_layout_mode != "preserve-slide")
        render_blocks = filtered_blocks if include_toc else blocks
        eff_heading_count = heading_count if include_toc else raw_heading_count

        preamble = self._build_preamble_typst(
            doc_title=doc_title,
            subtitle=subtitle or (self._derive_cover_subtitle(render_blocks) if chapter_id is None else None),
            include_toc=(eff_heading_count >= 2 and eff_layout_mode != "preserve-slide"),
            layout_mode=eff_layout_mode,
            slide_page_size_mm=slide_size_mm,
        )
        deferred_figures: list[dict[str, Any]] | None = [] if eff_layout_mode == "images-separate" else None
        is_slide_cover_orphaned = (
            eff_layout_mode == "a4-reflow"
            and is_slide_deck
            and any(b.block_type in ("figure", "image") and b.asset_path for b in render_blocks if (b.source_page or 1) == 1)
            and sum(
                len(re.sub(r"\s+", "", (b.translated_text or b.source_text or "")))
                for b in render_blocks
                if (b.source_page or 1) == 1
                and b.block_type not in ("header", "footer", "figure", "image")
                and not (b.formatting or {}).get("is_document_title")
                and not (b.formatting or {}).get("is_document_subtitle")
            ) < 30
        )
        body_typ, stats = self._render_blocks_typst(
            render_blocks,
            typ_dir,
            skip_cover_blocks=(eff_layout_mode != "preserve-slide" and not is_slide_cover_orphaned),
            failed_math_keys=failed_math_keys,
            doc_id=ir.doc_id,
            source_pdf_path=ir.source_path,
            fallback_events=fallback_events,
            source_sha256=ir.source_sha256,
            all_block_ids=[b.block_id for b in all_blocks],
            override_decisions=override_decisions,
            layout_mode=eff_layout_mode,
            is_slide_deck=is_slide_deck,
            content_width_pt=content_w_pt,
            content_height_pt=content_h_pt,
            deferred_figures=deferred_figures,
        )
        stats["translation_notes_rendered"] = notes_cnt
        if deferred_figures:
            visuals_typ = self._render_visuals_appendix_typst(deferred_figures, heading_level=1)
            if visuals_typ:
                body_typ = body_typ + "\n#pagebreak(weak: true)\n\n" + visuals_typ
        if notes_typ:
            sep = "\n#pagebreak(weak: true)\n\n" if mode_norm == "appendix" else "\n#v(10pt)\n\n"
            body_typ = body_typ + sep + notes_typ
        return preamble + body_typ, stats

    def compile_typst(self, typ_path: Path, pdf_path: Path, root_dir: Path) -> None:
        """Invoke `typst compile` with configured Myanmar & math font paths."""
        cmd = ["typst", "compile", "--root", str(root_dir)]
        for fp in self.font_paths:
            if Path(fp).exists():
                cmd.extend(["--font-path", str(fp)])
        cmd.extend([str(typ_path), str(pdf_path)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise TypstCompileError(
                f"Typst compilation failed (exit={proc.returncode}) for {typ_path}:\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDERR:\n{proc.stderr.strip()}\nSTDOUT:\n{proc.stdout.strip()}"
            )

    @staticmethod
    def _status_counts(st: dict[str, int]) -> dict[str, int]:
        """Build math status counts dict from internal block rendering statistics."""
        return {
            "native_verified": int(st.get("math_native_verified", 0)),
            "native_unverified": int(st.get("math_native_unverified", 0)),
            "source_preserved": int(st.get("math_source_preserved", 0)),
            "raster_fallback": int(st.get("math_raster_fallbacks", 0)),
            "reconstruction_failed": int(st.get("math_reconstruction_failed", 0)),
        }

    def export_typst(
        self,
        ir: DocumentIR,
        output_path: str | Path,
        workspace_dir: str | Path,
        chapter_id: str | None = None,
        allow_partial: bool = False,
        translation_notes: list[Any] | None = None,
        notes_mode: str = "appendix",
        collision: str = "overwrite",
        layout_mode: str | None = None,
    ) -> ExportResult:
        """Render Typst `.typ` source without compiling binary PDF and deliver atomically."""
        mode_norm = (notes_mode or "appendix").strip().lower()
        if mode_norm not in {"none", "appendix", "chapter-end"}:
            raise ValueError(f"Unsupported notes_mode: {notes_mode!r}")
        eff_layout_mode = self._normalize_layout_mode(layout_mode)

        completeness = self._check_completeness(ir, chapter_id=chapter_id)
        if not completeness["is_complete"] and not allow_partial:
            raise IncompleteTranslationError(
                f"Refusing to export {'chapter ' + chapter_id if chapter_id else 'full-book'} Typst source: "
                f"{completeness['incomplete_blocks']} translatable block(s) remain unfinished "
                f"across {completeness['incomplete_chapters']}. Pass --allow-partial to override.",
                incomplete_summary=completeness,
            )

        workspace = Path(workspace_dir).expanduser().resolve()
        temp_doc_dir = workspace / "temp" / ir.doc_id
        temp_doc_dir.mkdir(parents=True, exist_ok=True)
        fallback_events: list[dict[str, Any]] = []
        override_decisions: list[dict[str, Any]] = []

        typ_source, stats = self.render_typst_source(
            ir,
            temp_doc_dir,
            chapter_id=chapter_id,
            translation_notes=translation_notes,
            notes_mode=mode_norm,
            fallback_events=fallback_events,
            override_decisions=override_decisions,
            layout_mode=eff_layout_mode,
        )
        dst_resolved = Path(output_path).expanduser().resolve()
        existed_before = dst_resolved.exists()
        delivered_path, sha256 = deliver_typst_atomically(
            typ_content=typ_source,
            dest_path=output_path,
            source_path=ir.source_path,
            collision=collision,
        )
        action = "skipped" if (collision == "skip" and existed_before) else "written"
        return ExportResult(
            typ_path=delivered_path,
            temp_pdf_path=delivered_path,
            output_pdf_path=delivered_path,
            sha256=sha256,
            blocks_rendered=stats["blocks_rendered"],
            images_embedded=stats["images_embedded"],
            equation_images_embedded=stats["equation_images_embedded"],
            untranslated_warnings=stats["untranslated_warnings"],
            mode=("chapter" if chapter_id is not None else "full-book"),
            chapter_pdfs=[],
            translation_notes_rendered=int(stats.get("translation_notes_rendered", 0)),
            math_fallback_events=fallback_events,
            math_status_counts=self._status_counts(stats),
            override_decisions=override_decisions,
            delivery_action=action,
            layout_mode=eff_layout_mode,
        )

    def export_pdf(
        self,
        ir: DocumentIR,
        output_path: str | Path,
        workspace_dir: str | Path,
        chapter_id: str | None = None,
        keep_typ: bool = True,
        allow_partial: bool = False,
        emit_chapters: bool = False,
        translation_notes: list[Any] | None = None,
        notes_mode: str = "appendix",
        collision: str = "overwrite",
        layout_mode: str | None = None,
    ) -> ExportResult:
        """Generate Typst source (Chapter or streaming Full-Book), compile, and deliver atomically."""
        mode_norm = (notes_mode or "appendix").strip().lower()
        if mode_norm not in {"none", "appendix", "chapter-end"}:
            raise ValueError(f"Unsupported notes_mode: {notes_mode!r}")
        eff_layout_mode = self._normalize_layout_mode(layout_mode)
        slide_geom = self._detect_slide_geometry(ir)
        is_slide_deck = bool(slide_geom.get("is_slide_deck", False))
        if eff_layout_mode == "preserve-slide":
            w_mm, h_mm, content_w_pt, content_h_pt = self._compute_slide_page_size_mm(slide_geom)
            slide_size_mm: tuple[float, float] | None = (w_mm, h_mm)
        else:
            slide_size_mm = None
            content_w_pt = _MAX_CONTENT_WIDTH_PT
            content_h_pt = _A4_PRINTABLE_BODY_HEIGHT_PT

        completeness = self._check_completeness(ir, chapter_id=chapter_id)
        if not completeness["is_complete"] and not allow_partial:
            raise IncompleteTranslationError(
                f"Refusing to build {'chapter ' + chapter_id if chapter_id else 'full-book'} PDF: "
                f"{completeness['incomplete_blocks']} translatable block(s) remain unfinished "
                f"across {completeness['incomplete_chapters']}. Pass --allow-partial to override.",
                incomplete_summary=completeness,
            )

        workspace = Path(workspace_dir).expanduser().resolve()
        temp_doc_dir = workspace / "temp" / ir.doc_id
        temp_doc_dir.mkdir(parents=True, exist_ok=True)

        # --- Chapter Mode ---
        if chapter_id is not None:
            stem = f"{ir.doc_id}_{chapter_id}"
            typ_path = temp_doc_dir / f"{stem}.typ"
            temp_pdf_path = temp_doc_dir / f"{stem}.pdf"
            ch_fallback_events: list[dict[str, Any]] = []
            ch_override_decisions: list[dict[str, Any]] = []

            typ_source, stats = self.render_typst_source(
                ir,
                temp_doc_dir,
                chapter_id=chapter_id,
                translation_notes=translation_notes,
                notes_mode=mode_norm,
                fallback_events=ch_fallback_events,
                override_decisions=ch_override_decisions,
                layout_mode=eff_layout_mode,
            )
            typ_path.write_text(typ_source, encoding="utf-8")

            try:
                self.compile_typst(typ_path=typ_path, pdf_path=temp_pdf_path, root_dir=temp_doc_dir)
            except TypstCompileError:
                scoped_blocks = [b for b in ir.blocks if b.chapter_id == chapter_id]
                bad_keys = self._probe_invalid_typst_math(scoped_blocks, temp_doc_dir)
                if not bad_keys:
                    raise
                ch_fallback_events = []
                ch_override_decisions = []
                typ_source, stats = self.render_typst_source(
                    ir,
                    temp_doc_dir,
                    chapter_id=chapter_id,
                    failed_math_keys=bad_keys,
                    translation_notes=translation_notes,
                    notes_mode=mode_norm,
                    fallback_events=ch_fallback_events,
                    override_decisions=ch_override_decisions,
                    layout_mode=eff_layout_mode,
                )
                typ_path.write_text(typ_source, encoding="utf-8")
                self.compile_typst(typ_path=typ_path, pdf_path=temp_pdf_path, root_dir=temp_doc_dir)

            existed_before = Path(output_path).expanduser().resolve().exists()
            delivered_path, sha256 = deliver_pdf_atomically(
                temp_pdf=temp_pdf_path,
                dest_path=output_path,
                source_path=ir.source_path,
                collision=collision,
            )
            if not keep_typ:
                typ_path.unlink(missing_ok=True)

            return ExportResult(
                typ_path=typ_path,
                temp_pdf_path=temp_pdf_path,
                output_pdf_path=delivered_path,
                sha256=sha256,
                blocks_rendered=stats["blocks_rendered"],
                images_embedded=stats["images_embedded"],
                equation_images_embedded=stats["equation_images_embedded"],
                untranslated_warnings=stats["untranslated_warnings"],
                mode="chapter",
                chapter_pdfs=[],
                translation_notes_rendered=int(stats.get("translation_notes_rendered", 0)),
                math_fallback_events=ch_fallback_events,
                math_status_counts=self._status_counts(stats),
                override_decisions=ch_override_decisions,
                delivery_action=("skipped" if (collision == "skip" and existed_before) else "written"),
                layout_mode=eff_layout_mode,
            )

        # --- Full-Book Mode (streaming per-chapter Typst partials via #include) ---
        raw_all_blocks = sorted(ir.blocks, key=lambda b: b.order_index)
        filtered_all_blocks = _drop_printed_toc_blocks(raw_all_blocks)
        non_toc_heading_cnt = sum(
            1
            for b in filtered_all_blocks
            if b.block_type == "heading"
            and not (b.formatting or {}).get("is_document_title")
            and not (b.formatting or {}).get("is_document_subtitle")
        )
        active_notes = _filter_active_notes(translation_notes) if mode_norm != "none" else []
        ordered_chapters = sorted(ir.chapters, key=lambda c: (c.order_index, c.chapter_id))
        use_single_outline_filter = (
            non_toc_heading_cnt + len([c for c in ordered_chapters if c.chapter_id != "ch_000"]) + (1 if active_notes else 0)
        ) >= 2
        all_blocks = filtered_all_blocks if use_single_outline_filter else raw_all_blocks
        chapters_dir = temp_doc_dir / "chapters"
        chapters_dir.mkdir(parents=True, exist_ok=True)
        inline_math_by_block = {
            b.block_id: list((b.formatting or {}).get("inline_math") or [])
            for b in all_blocks
            if isinstance((b.formatting or {}).get("inline_math"), list)
            and (b.formatting or {}).get("inline_math")
        }
        note_asset_stager = lambda p: self._stage_asset(p, temp_doc_dir)

        blocks_by_ch: dict[str, list[ContentBlock]] = {}
        known_ch_ids = {c.chapter_id for c in ordered_chapters}
        orphan_blocks: list[ContentBlock] = []
        for blk in all_blocks:
            if blk.chapter_id in known_ch_ids:
                blocks_by_ch.setdefault(blk.chapter_id, []).append(blk)
            else:
                orphan_blocks.append(blk)

        def _build_full_book_pass(
            failed_math_keys: set[str] | None,
        ) -> tuple[Path, Path, dict[str, int], list[Path], list[dict[str, Any]], int, list[dict[str, Any]], list[dict[str, Any]]]:
            total_stats = {
                "blocks_rendered": 0,
                "images_embedded": 0,
                "equation_images_embedded": 0,
                "inline_math_images_embedded": 0,
                "untranslated_warnings": 0,
                "math_native_verified": 0,
                "math_native_unverified": 0,
                "math_source_preserved": 0,
                "math_raster_fallbacks": 0,
                "math_reconstruction_failed": 0,
            }
            include_lines: list[str] = []
            partial_typ_paths: list[Path] = []
            chapter_pdfs: list[dict[str, Any]] = []
            fallback_events: list[dict[str, Any]] = []
            override_decisions: list[dict[str, Any]] = []
            raw_block_ids = [b.block_id for b in raw_all_blocks]
            notes_rendered_total = 0
            rendered_note_ids: set[str] = set()
            deferred_figures: list[dict[str, Any]] | None = [] if eff_layout_mode == "images-separate" else None

            def _is_body_heading(blk: ContentBlock) -> bool:
                if blk.block_type != "heading":
                    return False
                if eff_layout_mode == "preserve-slide":
                    return True
                fmt = blk.formatting or {}
                return not fmt.get("is_document_title") and not fmt.get("is_document_subtitle")

            total_headings = sum(1 for b in all_blocks if _is_body_heading(b))
            multi_chapter = len(ordered_chapters) >= 2

            for ch in ordered_chapters:
                ch_blocks = blocks_by_ch.get(ch.chapter_id, [])
                if not ch_blocks:
                    continue
                ch_slide_cover_orphaned = (
                    eff_layout_mode == "a4-reflow"
                    and is_slide_deck
                    and any(b.block_type in ("figure", "image") and b.asset_path for b in ch_blocks if (b.source_page or 1) == 1)
                    and sum(
                        len(re.sub(r"\s+", "", (b.translated_text or b.source_text or "")))
                        for b in ch_blocks
                        if (b.source_page or 1) == 1
                        and b.block_type not in ("header", "footer", "figure", "image")
                        and not (b.formatting or {}).get("is_document_title")
                        and not (b.formatting or {}).get("is_document_subtitle")
                    ) < 30
                )
                partial_body, ch_stats = self._render_blocks_typst(
                    ch_blocks,
                    temp_doc_dir,
                    skip_cover_blocks=(eff_layout_mode != "preserve-slide" and not ch_slide_cover_orphaned),
                    failed_math_keys=failed_math_keys,
                    doc_id=ir.doc_id,
                    source_pdf_path=ir.source_path,
                    fallback_events=fallback_events,
                    source_sha256=ir.source_sha256,
                    all_block_ids=raw_block_ids,
                    override_decisions=override_decisions,
                    layout_mode=eff_layout_mode,
                    is_slide_deck=is_slide_deck,
                    content_width_pt=content_w_pt,
                    content_height_pt=content_h_pt,
                    deferred_figures=deferred_figures,
                )
                for k in total_stats:
                    total_stats[k] += ch_stats.get(k, 0)

                is_cover_only_fm = (
                    (ch.chapter_id == "ch_000" or bool((ch.metadata or {}).get("is_frontmatter")))
                    and not partial_body.strip()
                )
                if is_cover_only_fm:
                    continue

                has_heading = any(_is_body_heading(b) for b in ch_blocks)
                if multi_chapter and not has_heading and ch.chapter_id != "ch_000":
                    ch_title = self._chapter_display_title(ch, ch_blocks)
                    partial_body = f"= {escape_typst_content(ch_title)}\n\n" + partial_body
                    total_headings += 1

                if mode_norm == "chapter-end" and active_notes:
                    ch_notes = [n for n in active_notes if n.get("chapter_id") == ch.chapter_id]
                    if ch_notes:
                        ch_notes_typ, ch_n_cnt = _render_translation_notes_typst(
                            ch_notes,
                            heading_level=2,
                            title="အခန်းမှတ်ချက်များ (Chapter Translation Notes)",
                            inline_math_by_block=inline_math_by_block,
                            failed_math_keys=failed_math_keys,
                            asset_stager=note_asset_stager,
                        )
                        if ch_notes_typ:
                            partial_body = partial_body + "\n#v(10pt)\n\n" + ch_notes_typ
                            notes_rendered_total += ch_n_cnt
                            rendered_note_ids.update(str(n.get("note_id") or "") for n in ch_notes)
                            total_headings += 1

                partial_path = chapters_dir / f"{ch.chapter_id}.typ"
                partial_path.write_text(partial_body, encoding="utf-8")
                partial_typ_paths.append(partial_path)

                if include_lines and multi_chapter:
                    include_lines.append("#pagebreak(weak: true)")
                include_lines.append(f'#include "chapters/{ch.chapter_id}.typ"')

                if emit_chapters:
                    ch_title = self._chapter_display_title(ch, ch_blocks)
                    ch_subtitle = self._chapter_provenance_subtitle(ir, all_blocks, ch)
                    ch_headings = sum(1 for b in ch_blocks if _is_body_heading(b))
                    ch_standalone_typ = chapters_dir / f"{ch.chapter_id}_standalone.typ"
                    ch_standalone_pdf = chapters_dir / f"{ch.chapter_id}.pdf"
                    ch_preamble = self._build_preamble_typst(
                        doc_title=ch_title,
                        subtitle=ch_subtitle,
                        include_toc=(ch_headings >= 2 and eff_layout_mode != "preserve-slide"),
                        layout_mode=eff_layout_mode,
                        slide_page_size_mm=slide_size_mm,
                    )
                    ch_standalone_typ.write_text(
                        ch_preamble + f'#include "{ch.chapter_id}.typ"\n',
                        encoding="utf-8",
                    )
                    self.compile_typst(
                        typ_path=ch_standalone_typ,
                        pdf_path=ch_standalone_pdf,
                        root_dir=temp_doc_dir,
                    )
                    ch_sha = _compute_sha256(ch_standalone_pdf)
                    chapter_pdfs.append(
                        {
                            "chapter_id": ch.chapter_id,
                            "title": ch_title,
                            "pdf_path": str(ch_standalone_pdf),
                            "sha256": ch_sha,
                            "blocks_rendered": ch_stats["blocks_rendered"],
                        }
                    )
                    if not keep_typ:
                        ch_standalone_typ.unlink(missing_ok=True)

            if orphan_blocks:
                orphan_body, orphan_stats = self._render_blocks_typst(
                    orphan_blocks,
                    temp_doc_dir,
                    skip_cover_blocks=(eff_layout_mode != "preserve-slide"),
                    failed_math_keys=failed_math_keys,
                    doc_id=ir.doc_id,
                    source_pdf_path=ir.source_path,
                    fallback_events=fallback_events,
                    source_sha256=ir.source_sha256,
                    all_block_ids=raw_block_ids,
                    override_decisions=override_decisions,
                    layout_mode=eff_layout_mode,
                    is_slide_deck=is_slide_deck,
                    content_width_pt=content_w_pt,
                    content_height_pt=content_h_pt,
                    deferred_figures=deferred_figures,
                )
                for k in total_stats:
                    total_stats[k] += orphan_stats.get(k, 0)
                orphan_path = chapters_dir / "ch_orphan.typ"
                orphan_path.write_text(orphan_body, encoding="utf-8")
                partial_typ_paths.append(orphan_path)
                include_lines.append('#include "chapters/ch_orphan.typ"')

            if deferred_figures:
                vis_typ = self._render_visuals_appendix_typst(deferred_figures, heading_level=1)
                if vis_typ:
                    vis_path = chapters_dir / "appendix_visuals.typ"
                    vis_path.write_text(vis_typ, encoding="utf-8")
                    partial_typ_paths.append(vis_path)
                    if include_lines:
                        include_lines.append("#pagebreak(weak: true)")
                    include_lines.append('#include "chapters/appendix_visuals.typ"')
                    total_headings += 1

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
                app_typ, app_cnt = _render_translation_notes_typst(
                    appendix_notes,
                    heading_level=1,
                    title="ဘာသာပြန် မှတ်ချက်များ (Translation Notes)",
                    inline_math_by_block=inline_math_by_block,
                    failed_math_keys=failed_math_keys,
                    asset_stager=note_asset_stager,
                )
                if app_typ:
                    app_path = chapters_dir / "appendix_notes.typ"
                    app_path.write_text(app_typ, encoding="utf-8")
                    partial_typ_paths.append(app_path)
                    if include_lines:
                        include_lines.append("#pagebreak(weak: true)")
                    include_lines.append('#include "chapters/appendix_notes.typ"')
                    total_headings += 1
                    notes_rendered_total += app_cnt

            doc_title = self._derive_cover_title(ir, all_blocks, chapter_id=None)
            doc_subtitle = self._derive_cover_subtitle(all_blocks)
            book_preamble = self._build_preamble_typst(
                doc_title=doc_title,
                subtitle=doc_subtitle,
                include_toc=(total_headings >= 2 and eff_layout_mode != "preserve-slide"),
                layout_mode=eff_layout_mode,
                slide_page_size_mm=slide_size_mm,
            )
            t_path = temp_doc_dir / f"{ir.doc_id}.typ"
            p_path = temp_doc_dir / f"{ir.doc_id}.pdf"
            t_path.write_text(book_preamble + "\n".join(include_lines) + "\n", encoding="utf-8")
            self.compile_typst(typ_path=t_path, pdf_path=p_path, root_dir=temp_doc_dir)
            return t_path, p_path, total_stats, partial_typ_paths, chapter_pdfs, notes_rendered_total, fallback_events, override_decisions

        try:
            typ_path, temp_pdf_path, total_stats, partial_typ_paths, chapter_pdfs, notes_rendered_total, book_fallback_events, book_override_decisions = _build_full_book_pass(None)
        except TypstCompileError:
            bad_keys = self._probe_invalid_typst_math(all_blocks, temp_doc_dir)
            if not bad_keys:
                raise
            typ_path, temp_pdf_path, total_stats, partial_typ_paths, chapter_pdfs, notes_rendered_total, book_fallback_events, book_override_decisions = _build_full_book_pass(bad_keys)

        existed_before = Path(output_path).expanduser().resolve().exists()
        delivered_path, sha256 = deliver_pdf_atomically(
            temp_pdf=temp_pdf_path,
            dest_path=output_path,
            source_path=ir.source_path,
            collision=collision,
        )

        if not keep_typ:
            typ_path.unlink(missing_ok=True)
            for pp in partial_typ_paths:
                pp.unlink(missing_ok=True)

        return ExportResult(
            typ_path=typ_path,
            temp_pdf_path=temp_pdf_path,
            output_pdf_path=delivered_path,
            sha256=sha256,
            blocks_rendered=total_stats["blocks_rendered"],
            images_embedded=total_stats["images_embedded"],
            equation_images_embedded=total_stats["equation_images_embedded"],
            untranslated_warnings=total_stats["untranslated_warnings"],
            mode="full-book",
            chapter_pdfs=chapter_pdfs,
            translation_notes_rendered=notes_rendered_total,
            math_fallback_events=book_fallback_events,
            math_status_counts=self._status_counts(total_stats),
            override_decisions=book_override_decisions,
            delivery_action=("skipped" if (collision == "skip" and existed_before) else "written"),
            layout_mode=eff_layout_mode,
        )

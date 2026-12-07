"""Pure-Python lxml converter for Office Math Markup Language (OMML).

Converts OOXML `<m:oMathPara>` and `<m:oMath>` trees into BOTH:
- `math_typst`: valid Typst math markup (without outer `$...$`)
- `math_latex`: canonical LaTeX math markup
- `fallback_text`: readable plain Unicode math representation

Tracks any unrecognized OMML elements honestly in `unsupported_tags` and
populates `fallback_reason` without silently discarding descendant content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from lxml import etree

OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

M_PREFIX = f"{{{OMML_NS}}}"
W_PREFIX = f"{{{WORD_NS}}}"

# Known Typst built-in math function/operator identifiers (safe to emit bare)
_TYPST_KNOWN_FUNCS: frozenset[str] = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc",
        "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "coth",
        "log", "ln", "lg", "exp", "lim", "limsup", "liminf",
        "max", "min", "sup", "inf", "arg", "det", "dim", "gcd", "lcm",
        "ker", "deg", "hom", "mod", "Pr", "dif", "tr", "rank",
    }
)

_LATEX_KNOWN_FUNCS: frozenset[str] = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc",
        "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "coth",
        "log", "ln", "lg", "exp", "lim", "limsup", "liminf",
        "max", "min", "sup", "inf", "arg", "det", "dim", "gcd",
        "ker", "deg", "hom", "Pr",
    }
)

# Unicode character -> (typst_token, latex_token)
_UNICODE_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    # Lowercase Greek
    "α": ("alpha", r"\alpha"),
    "β": ("beta", r"\beta"),
    "γ": ("gamma", r"\gamma"),
    "δ": ("delta", r"\delta"),
    "ε": ("epsilon", r"\epsilon"),
    "ϵ": ("epsilon.alt", r"\varepsilon"),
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
    "ϖ": ("pi.alt", r"\varpi"),
    "ρ": ("rho", r"\rho"),
    "ϱ": ("rho.alt", r"\varrho"),
    "σ": ("sigma", r"\sigma"),
    "ς": ("sigma.alt", r"\varsigma"),
    "τ": ("tau", r"\tau"),
    "υ": ("upsilon", r"\upsilon"),
    "φ": ("phi", r"\phi"),
    "ϕ": ("phi.alt", r"\varphi"),
    "χ": ("chi", r"\chi"),
    "ψ": ("psi", r"\psi"),
    "ω": ("omega", r"\omega"),
    # Uppercase Greek
    "Γ": ("Gamma", r"\Gamma"),
    "Δ": ("Delta", r"\Delta"),
    "Θ": ("Theta", r"\Theta"),
    "Λ": ("Lambda", r"\Lambda"),
    "Ξ": ("Xi", r"\Xi"),
    "Π": ("Pi", r"\Pi"),
    "Σ": ("Sigma", r"\Sigma"),
    "Υ": ("Upsilon", r"\Upsilon"),
    "Φ": ("Phi", r"\Phi"),
    "Ψ": ("Psi", r"\Psi"),
    "Ω": ("Omega", r"\Omega"),
    # N-ary & Calculus
    "∫": ("integral", r"\int"),
    "∬": ("integral.double", r"\iint"),
    "∭": ("integral.triple", r"\iiint"),
    "∮": ("integral.cont", r"\oint"),
    "∑": ("sum", r"\sum"),
    "∏": ("product", r"\prod"),
    "∐": ("product.co", r"\coprod"),
    "⋃": ("union.big", r"\bigcup"),
    "⋂": ("inter.big", r"\bigcap"),
    "∞": ("oo", r"\infty"),
    "∂": ("partial", r"\partial"),
    "∇": ("nabla", r"\nabla"),
    # Binary & Relational Operators
    "±": ("plus.minus", r"\pm"),
    "∓": ("minus.plus", r"\mp"),
    "×": ("times", r"\times"),
    "÷": ("div", r"\div"),
    "·": ("dot.op", r"\cdot"),
    "⋅": ("dot.op", r"\cdot"),
    "∘": ("circle.tiny", r"\circ"),
    "∗": ("ast.op", r"\ast"),
    "⊗": ("times.o", r"\otimes"),
    "⊕": ("plus.o", r"\oplus"),
    "−": ("-", "-"),
    "–": ("-", "-"),
    "≤": ("<=", r"\leq"),
    "≥": (">=", r"\geq"),
    "≠": ("!=", r"\neq"),
    "≈": ("approx", r"\approx"),
    "≡": ("equiv", r"\equiv"),
    "∼": ("tilde.op", r"\sim"),
    "≃": ("tilde.eq", r"\simeq"),
    "≅": ("tilde.equiv", r"\cong"),
    "∝": ("prop", r"\propto"),
    "≪": ("lt.double", r"\ll"),
    "≫": ("gt.double", r"\gg"),
    "∈": ("in", r"\in"),
    "∉": ("in.not", r"\notin"),
    "∋": ("in.rev", r"\ni"),
    "⊂": ("subset", r"\subset"),
    "⊃": ("supset", r"\supset"),
    "⊆": ("subset.eq", r"\subseteq"),
    "⊇": ("supset.eq", r"\supseteq"),
    "∪": ("union", r"\cup"),
    "∩": ("inter", r"\cap"),
    "∅": ("emptyset", r"\emptyset"),
    # Logic & Arrows
    "∀": ("forall", r"\forall"),
    "∃": ("exists", r"\exists"),
    "¬": ("not", r"\neg"),
    "∧": ("and", r"\land"),
    "∨": ("or", r"\lor"),
    "→": ("arrow.r", r"\rightarrow"),
    "←": ("arrow.l", r"\leftarrow"),
    "↔": ("arrow.l.r", r"\leftrightarrow"),
    "⇒": ("arrow.r.double", r"\Rightarrow"),
    "⇐": ("arrow.l.double", r"\Leftarrow"),
    "⇔": ("arrow.l.r.double", r"\Leftrightarrow"),
    "↦": ("arrow.r.bar", r"\mapsto"),
    "⟶": ("arrow.r.long", r"\longrightarrow"),
    # Sets & Misc
    "ℝ": ("RR", r"\mathbb{R}"),
    "ℕ": ("NN", r"\mathbb{N}"),
    "ℤ": ("ZZ", r"\mathbb{Z}"),
    "ℚ": ("QQ", r"\mathbb{Q}"),
    "ℂ": ("CC", r"\mathbb{C}"),
    "ℓ": ("ell", r"\ell"),
    "ℏ": ("planck", r"\hbar"),
    "′": ("'", "'"),
    "″": ("''", "''"),
    "…": ("dots.h", r"\dots"),
    "⋯": ("dots.c", r"\cdots"),
    "⋮": ("dots.v", r"\vdots"),
    "⋱": ("dots.down", r"\ddots"),
    "⊥": ("perp", r"\perp"),
    "∥": ("parallel", r"\parallel"),
    "‖": ("||", r"\|"),
    "⟨": ("chevron.l", r"\langle"),
    "⟩": ("chevron.r", r"\rangle"),
    "⌊": ("floor.l", r"\lfloor"),
    "⌋": ("floor.r", r"\rfloor"),
    "⌈": ("ceil.l", r"\lceil"),
    "⌉": ("ceil.r", r"\rceil"),
    "°": ("degree", r"^\circ"),
}

# Accent character -> (typst_func, latex_cmd)
_ACCENT_MAP: dict[str, tuple[str, str]] = {
    "\u0302": ("hat", r"\hat"),
    "^": ("hat", r"\hat"),
    "ˆ": ("hat", r"\hat"),
    "\u20D7": ("arrow", r"\vec"),
    "→": ("arrow", r"\vec"),
    "\u0304": ("overline", r"\bar"),
    "¯": ("overline", r"\bar"),
    "\u0305": ("overline", r"\overline"),
    "\u0303": ("tilde", r"\tilde"),
    "~": ("tilde", r"\tilde"),
    "˜": ("tilde", r"\tilde"),
    "\u0307": ("dot", r"\dot"),
    "˙": ("dot", r"\dot"),
    "\u0308": ("dot.double", r"\ddot"),
    "¨": ("dot.double", r"\ddot"),
    "\u0301": ("acute", r"\acute"),
    "\u0300": ("grave", r"\grave"),
    "\u0306": ("breve", r"\breve"),
    "\u030C": ("caron", r"\check"),
}

_NARY_MAP: dict[str, tuple[str, str]] = {
    "∫": ("integral", r"\int"),
    "∬": ("integral.double", r"\iint"),
    "∭": ("integral.triple", r"\iiint"),
    "∮": ("integral.cont", r"\oint"),
    "∑": ("sum", r"\sum"),
    "∏": ("product", r"\prod"),
    "∐": ("product.co", r"\coprod"),
    "⋃": ("union.big", r"\bigcup"),
    "⋂": ("inter.big", r"\bigcap"),
    "⋁": ("or.big", r"\bigvee"),
    "⋀": ("and.big", r"\bigwedge"),
    "⨁": ("plus.o.big", r"\bigoplus"),
    "⨂": ("times.o.big", r"\bigotimes"),
}

_SCRIPT_TYPST_WRAP: dict[str, str] = {
    "double-struck": "bb",
    "script": "cal",
    "fraktur": "frak",
    "sans-serif": "sans",
    "monospace": "mono",
}

_SCRIPT_LATEX_WRAP: dict[str, str] = {
    "double-struck": r"\mathbb",
    "script": r"\mathcal",
    "fraktur": r"\mathfrak",
    "sans-serif": r"\mathsf",
    "monospace": r"\mathtt",
}

_TOKEN_SPLIT_RE = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+|\s+|.")


@dataclass
class OMMLConversionResult:
    """Result of converting an OMML XML subtree into Typst, LaTeX, and plain fallback."""

    math_typst: str
    math_latex: str
    fallback_text: str
    unsupported_tags: list[str] = field(default_factory=list)
    fallback_reason: Optional[str] = None

    @property
    def has_unsupported(self) -> bool:
        return bool(self.unsupported_tags)


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _get_val(elem: Optional[etree._Element], default: str = "") -> str:
    if elem is None:
        return default
    val = elem.get(f"{M_PREFIX}val")
    if val is None:
        val = elem.get("val")
    if val is None:
        val = elem.get(f"{W_PREFIX}val")
    return val if val is not None else default


def _child(parent: etree._Element, name: str) -> Optional[etree._Element]:
    return parent.find(f"{M_PREFIX}{name}")


def _children(parent: etree._Element, name: str) -> list[etree._Element]:
    return parent.findall(f"{M_PREFIX}{name}")


def _escape_typst_quote(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _escape_latex_text(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("&", r"\&")
    )


def _wrap_typst_group(expr: str) -> str:
    s = expr.strip()
    if not s:
        return ""
    if len(s) == 1 or re.fullmatch(r"[A-Za-z0-9]+", s):
        return s
    if s.startswith("(") and s.endswith(")") and _balanced_parens(s[1:-1]):
        return s
    return f"({s})"


def _balanced_parens(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _join_tokens(tokens: list[str]) -> str:
    cleaned = [t.strip() for t in tokens if t and t.strip()]
    if not cleaned:
        return ""
    return re.sub(r"\s{2,}", " ", " ".join(cleaned)).strip()


class _OMMLConverter:
    """Recursive descent converter for OMML XML trees."""

    def __init__(self) -> None:
        self.unsupported_tags: list[str] = []

    def convert(self, root: etree._Element) -> OMMLConversionResult:
        t_out, l_out, f_out = self._visit(root)
        typst_str = re.sub(r"\s{2,}", " ", t_out).strip()
        latex_str = re.sub(r"\s{2,}", " ", l_out).strip()
        fallback_str = re.sub(r"\s{2,}", " ", f_out).strip()

        unique_unsupported = sorted(set(self.unsupported_tags))
        fallback_reason = (
            f"Unsupported OMML element(s): {', '.join(unique_unsupported)}"
            if unique_unsupported
            else None
        )
        return OMMLConversionResult(
            math_typst=typst_str,
            math_latex=latex_str,
            fallback_text=fallback_str or latex_str or typst_str,
            unsupported_tags=unique_unsupported,
            fallback_reason=fallback_reason,
        )

    def _visit_children(self, elem: etree._Element) -> tuple[str, str, str]:
        t_parts: list[str] = []
        l_parts: list[str] = []
        f_parts: list[str] = []
        for ch in elem:
            if not isinstance(ch.tag, str):
                continue
            lname = _local_name(ch.tag)
            # Skip property/metadata containers
            if lname.endswith("Pr") or lname in {"ctrlPr", "argPr", "rPr", "pPr", "proofErr", "bookmarkStart", "bookmarkEnd"}:
                continue
            t, l, f = self._visit(ch)
            if t:
                t_parts.append(t)
            if l:
                l_parts.append(l)
            if f:
                f_parts.append(f)
        return _join_tokens(t_parts), _join_tokens(l_parts), _join_tokens(f_parts)

    def _visit(self, elem: etree._Element) -> tuple[str, str, str]:
        if not isinstance(elem.tag, str):
            return "", "", ""
        lname = _local_name(elem.tag)

        if lname == "oMathPara":
            maths = _children(elem, "oMath")
            if not maths:
                return self._visit_children(elem)
            if len(maths) == 1:
                return self._visit(maths[0])
            t_lines, l_lines, f_lines = [], [], []
            for m in maths:
                t, l, f = self._visit(m)
                if t:
                    t_lines.append(t)
                if l:
                    l_lines.append(l)
                if f:
                    f_lines.append(f)
            return r" \ ".join(t_lines), r" \\ ".join(l_lines), "\n".join(f_lines)

        if lname in {"oMath", "e", "num", "den", "sub", "sup", "deg", "fName", "lim", "box", "borderBox", "phant"}:
            return self._visit_children(elem)

        if lname == "r":
            return self._visit_run(elem)
        if lname == "t":
            return self._format_text(elem.text or "", is_normal=False)
        if lname == "f":
            return self._visit_fraction(elem)
        if lname == "sSup":
            return self._visit_sup(elem)
        if lname == "sSub":
            return self._visit_sub(elem)
        if lname == "sSubSup":
            return self._visit_sub_sup(elem)
        if lname == "sPre":
            return self._visit_pre(elem)
        if lname == "rad":
            return self._visit_rad(elem)
        if lname == "nary":
            return self._visit_nary(elem)
        if lname == "m":
            return self._visit_matrix(elem, delim=None)
        if lname == "d":
            return self._visit_delim(elem)
        if lname == "func":
            return self._visit_func(elem)
        if lname == "limLow":
            return self._visit_lim(elem, upper=False)
        if lname == "limUpp":
            return self._visit_lim(elem, upper=True)
        if lname == "acc":
            return self._visit_acc(elem)
        if lname == "bar":
            return self._visit_bar(elem)
        if lname == "eqArr":
            return self._visit_eq_arr(elem)
        if lname == "groupChr":
            return self._visit_group_chr(elem)

        # Unrecognized OMML tag: record honestly and preserve descendant content
        if elem.tag.startswith(M_PREFIX):
            self.unsupported_tags.append(f"m:{lname}")
        return self._visit_children(elem)

    def _visit_run(self, elem: etree._Element) -> tuple[str, str, str]:
        rpr = _child(elem, "rPr")
        is_normal = False
        sty = ""
        scr = ""
        if rpr is not None:
            nor_el = _child(rpr, "nor")
            if nor_el is not None and _get_val(nor_el, "1") not in {"0", "false"}:
                is_normal = True
            sty = _get_val(_child(rpr, "sty"), "")
            scr = _get_val(_child(rpr, "scr"), "")

        texts: list[str] = []
        for ch in elem:
            if not isinstance(ch.tag, str):
                continue
            lname = _local_name(ch.tag)
            if lname == "t" and ch.text:
                texts.append(ch.text)
        raw = "".join(texts)
        if not raw:
            return "", "", ""

        t_str, l_str, f_str = self._format_text(raw, is_normal=is_normal)

        # Apply script / style wrappers (double-struck, bold, cal, frak)
        if scr in _SCRIPT_TYPST_WRAP and t_str:
            tw = _SCRIPT_TYPST_WRAP[scr]
            lw = _SCRIPT_LATEX_WRAP[scr]
            t_str = f"{tw}({t_str})"
            l_str = f"{lw}{{{l_str}}}"
        elif sty in {"b", "bi"} and t_str:
            t_str = f"bold({t_str})"
            l_str = rf"\mathbf{{{l_str}}}"

        return t_str, l_str, f_str

    def _format_text(self, raw: str, *, is_normal: bool) -> tuple[str, str, str]:
        stripped = raw.strip()
        if not stripped:
            return "", "", ""

        if is_normal:
            return (
                f'"{_escape_typst_quote(stripped)}"',
                rf"\text{{{_escape_latex_text(stripped)}}}",
                stripped,
            )

        # Pure known math function name (e.g. sin, cos, lim, log)
        if stripped in _TYPST_KNOWN_FUNCS:
            l_tok = f"\\{stripped}" if stripped in _LATEX_KNOWN_FUNCS else rf"\operatorname{{{stripped}}}"
            return stripped, l_tok, stripped

        t_tokens: list[str] = []
        l_tokens: list[str] = []

        for tok in _TOKEN_SPLIT_RE.findall(raw):
            if not tok or tok.isspace():
                continue

            if tok in _UNICODE_SYMBOL_MAP:
                ts, ls = _UNICODE_SYMBOL_MAP[tok]
                t_tokens.append(ts)
                l_tokens.append(ls)
                continue

            # Pure number
            if tok[0].isdigit():
                t_tokens.append(tok)
                l_tokens.append(tok)
                continue

            # ASCII alphabetic run
            if tok.isalpha() and tok.isascii():
                if len(tok) == 1:
                    t_tokens.append(tok)
                    l_tokens.append(tok)
                elif tok in _TYPST_KNOWN_FUNCS:
                    t_tokens.append(tok)
                    l_tokens.append(
                        f"\\{tok}" if tok in _LATEX_KNOWN_FUNCS else rf"\operatorname{{{tok}}}"
                    )
                elif len(tok) == 2 and tok[0] == "d" and tok[1].islower():
                    # Differentials like dx, dy, dt, du
                    t_tokens.append(f"dif {tok[1]}")
                    l_tokens.append(rf"\,d{tok[1]}")
                elif len(tok) <= 2 and tok.islower():
                    # Two-letter product like xy -> space-separated in Typst so Typst doesn't reject unknown variable `xy`
                    t_tokens.append(" ".join(tok))
                    l_tokens.append(tok)
                else:
                    # Multi-letter identifier/word (e.g. MSE, Loss, Var, if) -> quote in Typst
                    t_tokens.append(f'"{_escape_typst_quote(tok)}"')
                    l_tokens.append(rf"\mathrm{{{tok}}}")
                continue

            # Single punctuation / ASCII operator
            if tok in {"+", "-", "=", "<", ">", ",", ";", ":", "!", "/", "|", "(", ")", "[", "]", "'", "."}:
                t_tokens.append(tok)
                l_tokens.append(tok)
            elif tok == "*":
                t_tokens.append("ast.op")
                l_tokens.append("*")
            elif tok == "{":
                t_tokens.append("{")
                l_tokens.append(r"\{")
            elif tok == "}":
                t_tokens.append("}")
                l_tokens.append(r"\}")
            elif tok == "%":
                t_tokens.append('"%"')
                l_tokens.append(r"\%")
            elif tok == "#":
                t_tokens.append('"#"')
                l_tokens.append(r"\#")
            elif tok == "$":
                t_tokens.append('"$"')
                l_tokens.append(r"\$")
            elif tok == "\\":
                t_tokens.append("backslash")
                l_tokens.append(r"\backslash")
            else:
                # Unknown non-ASCII character: keep safely quoted in Typst
                t_tokens.append(f'"{_escape_typst_quote(tok)}"')
                l_tokens.append(tok)

        return _join_tokens(t_tokens), _join_tokens(l_tokens), stripped

    def _visit_fraction(self, elem: etree._Element) -> tuple[str, str, str]:
        fpr = _child(elem, "fPr")
        ftype = _get_val(_child(fpr, "type"), "bar") if fpr is not None else "bar"
        num_t, num_l, num_f = self._visit(_child(elem, "num")) if _child(elem, "num") is not None else ("", "", "")
        den_t, den_l, den_f = self._visit(_child(elem, "den")) if _child(elem, "den") is not None else ("", "", "")

        if ftype == "noBar":
            return (
                f"binom({num_t}, {den_t})",
                rf"\binom{{{num_l}}}{{{den_l}}}",
                f"binom({num_f}, {den_f})",
            )
        if ftype in {"lin", "skw"}:
            return (
                f"{_wrap_typst_group(num_t)} / {_wrap_typst_group(den_t)}",
                rf"{num_l} / {den_l}",
                f"({num_f})/({den_f})",
            )
        return (
            f"frac({num_t}, {den_t})",
            rf"\frac{{{num_l}}}{{{den_l}}}",
            f"({num_f})/({den_f})",
        )

    def _visit_sup(self, elem: etree._Element) -> tuple[str, str, str]:
        e_t, e_l, e_f = self._visit(_child(elem, "e")) if _child(elem, "e") is not None else ("", "", "")
        s_t, s_l, s_f = self._visit(_child(elem, "sup")) if _child(elem, "sup") is not None else ("", "", "")
        return (
            f"{_wrap_typst_group(e_t)}^{_wrap_typst_group(s_t)}",
            f"{{{e_l}}}^{{{s_l}}}",
            f"{e_f}^{s_f}",
        )

    def _visit_sub(self, elem: etree._Element) -> tuple[str, str, str]:
        e_t, e_l, e_f = self._visit(_child(elem, "e")) if _child(elem, "e") is not None else ("", "", "")
        s_t, s_l, s_f = self._visit(_child(elem, "sub")) if _child(elem, "sub") is not None else ("", "", "")
        return (
            f"{_wrap_typst_group(e_t)}_{_wrap_typst_group(s_t)}",
            f"{{{e_l}}}_{{{s_l}}}",
            f"{e_f}_{s_f}",
        )

    def _visit_sub_sup(self, elem: etree._Element) -> tuple[str, str, str]:
        e_t, e_l, e_f = self._visit(_child(elem, "e")) if _child(elem, "e") is not None else ("", "", "")
        sub_t, sub_l, sub_f = self._visit(_child(elem, "sub")) if _child(elem, "sub") is not None else ("", "", "")
        sup_t, sup_l, sup_f = self._visit(_child(elem, "sup")) if _child(elem, "sup") is not None else ("", "", "")
        return (
            f"{_wrap_typst_group(e_t)}_{_wrap_typst_group(sub_t)}^{_wrap_typst_group(sup_t)}",
            f"{{{e_l}}}_{{{sub_l}}}^{{{sup_l}}}",
            f"{e_f}_{sub_f}^{sup_f}",
        )

    def _visit_pre(self, elem: etree._Element) -> tuple[str, str, str]:
        e_t, e_l, e_f = self._visit(_child(elem, "e")) if _child(elem, "e") is not None else ("", "", "")
        sub_t, sub_l, sub_f = self._visit(_child(elem, "sub")) if _child(elem, "sub") is not None else ("", "", "")
        sup_t, sup_l, sup_f = self._visit(_child(elem, "sup")) if _child(elem, "sup") is not None else ("", "", "")
        args = [e_t]
        if sub_t:
            args.append(f"bl: {sub_t}")
        if sup_t:
            args.append(f"tl: {sup_t}")
        return (
            f"attach({', '.join(args)})",
            f"{{}}_{{{sub_l}}}^{{{sup_l}}}{{{e_l}}}",
            f"_{sub_f}^{sup_f}{e_f}",
        )

    def _visit_rad(self, elem: etree._Element) -> tuple[str, str, str]:
        radpr = _child(elem, "radPr")
        deg_hide = _get_val(_child(radpr, "degHide"), "0") if radpr is not None else "0"
        deg_el = _child(elem, "deg")
        e_el = _child(elem, "e")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        deg_t, deg_l, deg_f = self._visit(deg_el) if (deg_el is not None and deg_hide not in {"1", "true"}) else ("", "", "")
        if deg_t:
            return (
                f"root({deg_t}, {e_t})",
                rf"\sqrt[{deg_l}]{{{e_l}}}",
                f"root({deg_f}, {e_f})",
            )
        return (
            f"sqrt({e_t})",
            rf"\sqrt{{{e_l}}}",
            f"√({e_f})",
        )

    def _visit_nary(self, elem: etree._Element) -> tuple[str, str, str]:
        npr = _child(elem, "naryPr")
        chr_val = _get_val(_child(npr, "chr"), "∫") if npr is not None else "∫"
        sub_hide = _get_val(_child(npr, "subHide"), "0") if npr is not None else "0"
        sup_hide = _get_val(_child(npr, "supHide"), "0") if npr is not None else "0"

        op_t, op_l = _NARY_MAP.get(chr_val, _UNICODE_SYMBOL_MAP.get(chr_val, ("integral", r"\int")))

        sub_el = _child(elem, "sub")
        sup_el = _child(elem, "sup")
        e_el = _child(elem, "e")

        sub_t, sub_l, sub_f = self._visit(sub_el) if (sub_el is not None and sub_hide not in {"1", "true"}) else ("", "", "")
        sup_t, sup_l, sup_f = self._visit(sup_el) if (sup_el is not None and sup_hide not in {"1", "true"}) else ("", "", "")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")

        t_expr = op_t
        l_expr = op_l
        f_expr = chr_val
        if sub_t:
            t_expr += f"_{_wrap_typst_group(sub_t)}"
            l_expr += f"_{{{sub_l}}}"
            f_expr += f"_{sub_f}"
        if sup_t:
            t_expr += f"^{_wrap_typst_group(sup_t)}"
            l_expr += f"^{{{sup_l}}}"
            f_expr += f"^{sup_f}"

        if e_t:
            t_expr = f"{t_expr} {e_t}"
            l_expr = f"{l_expr} {e_l}"
            f_expr = f"{f_expr} {e_f}"
        return t_expr, l_expr, f_expr

    def _visit_matrix(self, elem: etree._Element, delim: Optional[str]) -> tuple[str, str, str]:
        rows_t: list[str] = []
        rows_l: list[str] = []
        rows_f: list[str] = []

        for mr in _children(elem, "mr"):
            cells_t: list[str] = []
            cells_l: list[str] = []
            cells_f: list[str] = []
            for cell in _children(mr, "e"):
                ct, cl, cf = self._visit(cell)
                cells_t.append(ct or '""')
                cells_l.append(cl)
                cells_f.append(cf)
            rows_t.append(", ".join(cells_t))
            rows_l.append(" & ".join(cells_l))
            rows_f.append("[" + ", ".join(cells_f) + "]")

        delim_map_typst = {"(": '"("', "[": '"["', "{": '"{"', "|": '"|"', "‖": '"||"', "": "#none"}
        delim_map_latex = {"(": "pmatrix", "[": "bmatrix", "{": "Bmatrix", "|": "vmatrix", "‖": "Vmatrix"}

        if delim is not None and delim in delim_map_typst:
            t_mat = f"mat(delim: {delim_map_typst[delim]}, {'; '.join(rows_t)})"
        else:
            t_mat = f"mat(delim: #none, {'; '.join(rows_t)})"

        env = delim_map_latex.get(delim or "", "matrix")
        l_mat = rf"\begin{{{env}}} " + r" \\ ".join(rows_l) + rf" \end{{{env}}}"
        f_mat = "[" + "; ".join(rows_f) + "]"
        return t_mat, l_mat, f_mat

    def _visit_delim(self, elem: etree._Element) -> tuple[str, str, str]:
        dpr = _child(elem, "dPr")
        beg = "("
        end = ")"
        sep = "|"
        if dpr is not None:
            beg_el = _child(dpr, "begChr")
            end_el = _child(dpr, "endChr")
            sep_el = _child(dpr, "sepChr")
            if beg_el is not None:
                beg = _get_val(beg_el, "")
            if end_el is not None:
                end = _get_val(end_el, "")
            if sep_el is not None:
                sep = _get_val(sep_el, "|")

        es = _children(elem, "e")

        # Special crisp handling when delimiter wraps a single matrix <m:m>
        if len(es) == 1:
            mat_children = [c for c in es[0] if isinstance(c.tag, str) and not _local_name(c.tag).endswith("Pr")]
            if len(mat_children) == 1 and _local_name(mat_children[0].tag) == "m":
                pair_ok = (beg, end) in {("(", ")"), ("[", "]"), ("{", "}"), ("|", "|"), ("‖", "‖"), ("", "")}
                if pair_ok:
                    return self._visit_matrix(mat_children[0], delim=beg)

        parts_t, parts_l, parts_f = [], [], []
        for e in es:
            et, el, ef = self._visit(e)
            parts_t.append(et)
            parts_l.append(el)
            parts_f.append(ef)

        sep_t = _UNICODE_SYMBOL_MAP.get(sep, (sep, sep))[0] if sep else ","
        sep_l = _UNICODE_SYMBOL_MAP.get(sep, (sep, sep))[1] if sep else ","
        inner_t = f" {sep_t} ".join(parts_t) if len(parts_t) > 1 else (parts_t[0] if parts_t else "")
        inner_l = f" {sep_l} ".join(parts_l) if len(parts_l) > 1 else (parts_l[0] if parts_l else "")
        inner_f = f" {sep} ".join(parts_f) if len(parts_f) > 1 else (parts_f[0] if parts_f else "")

        # Typst lr(...) mapping
        t_delim_map = {
            "(": "(", ")": ")", "[": "[", "]": "]", "{": "{", "}": "}",
            "|": "|", "‖": "||", "⟨": "chevron.l", "⟩": "chevron.r",
            "⌊": "floor.l", "⌋": "floor.r", "⌈": "ceil.l", "⌉": "ceil.r",
            "": "",
        }
        l_delim_map = {
            "(": "(", ")": ")", "[": "[", "]": "]", "{": r"\{", "}": r"\}",
            "|": "|", "‖": r"\|", "⟨": r"\langle", "⟩": r"\rangle",
            "⌊": r"\lfloor", "⌋": r"\rfloor", "⌈": r"\lceil", "⌉": r"\rceil",
            "": ".",
        }

        tb = t_delim_map.get(beg, beg)
        te = t_delim_map.get(end, end)
        lb = l_delim_map.get(beg, beg or ".")
        le = l_delim_map.get(end, end or ".")

        if tb and te:
            t_out = f"lr({tb} {inner_t} {te})"
        else:
            t_out = f"{tb} {inner_t} {te}".strip()

        l_out = rf"\left{lb} {inner_l} \right{le}"
        f_out = f"{beg}{inner_f}{end}"
        return t_out, l_out, f_out

    def _visit_func(self, elem: etree._Element) -> tuple[str, str, str]:
        fn_el = _child(elem, "fName")
        e_el = _child(elem, "e")
        fn_t, fn_l, fn_f = self._visit(fn_el) if fn_el is not None else ("", "", "")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        return (
            _join_tokens([fn_t, e_t]),
            _join_tokens([fn_l, e_l]),
            _join_tokens([fn_f, e_f]),
        )

    def _visit_lim(self, elem: etree._Element, *, upper: bool) -> tuple[str, str, str]:
        e_el = _child(elem, "e")
        lim_el = _child(elem, "lim")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        lim_t, lim_l, lim_f = self._visit(lim_el) if lim_el is not None else ("", "", "")

        if not upper:
            if e_t.strip() in {"lim", "max", "min", "sup", "inf"}:
                return (
                    f"{e_t.strip()}_{_wrap_typst_group(lim_t)}",
                    rf"\{e_t.strip()}_{{{lim_l}}}",
                    f"{e_f}_{{{lim_f}}}",
                )
            return (
                f"limits({e_t})_{_wrap_typst_group(lim_t)}",
                rf"\underset{{{lim_l}}}{{{e_l}}}",
                f"{e_f}_{{{lim_f}}}",
            )
        return (
            f"limits({e_t})^{_wrap_typst_group(lim_t)}",
            rf"\overset{{{lim_l}}}{{{e_l}}}",
            f"{e_f}^{{{lim_f}}}",
        )

    def _visit_acc(self, elem: etree._Element) -> tuple[str, str, str]:
        accpr = _child(elem, "accPr")
        chr_val = _get_val(_child(accpr, "chr"), "\u0302") if accpr is not None else "\u0302"
        e_el = _child(elem, "e")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        t_fn, l_cmd = _ACCENT_MAP.get(chr_val, ("hat", r"\hat"))
        return f"{t_fn}({e_t})", rf"{l_cmd}{{{e_l}}}", e_f

    def _visit_bar(self, elem: etree._Element) -> tuple[str, str, str]:
        barpr = _child(elem, "barPr")
        pos = _get_val(_child(barpr, "pos"), "top") if barpr is not None else "top"
        e_el = _child(elem, "e")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        if pos == "bot":
            return f"underline({e_t})", rf"\underline{{{e_l}}}", e_f
        return f"overline({e_t})", rf"\overline{{{e_l}}}", e_f

    def _visit_eq_arr(self, elem: etree._Element) -> tuple[str, str, str]:
        t_rows, l_rows, f_rows = [], [], []
        for e in _children(elem, "e"):
            et, el, ef = self._visit(e)
            if et:
                t_rows.append(et)
            if el:
                l_rows.append(el)
            if ef:
                f_rows.append(ef)
        return (
            r" \ ".join(t_rows),
            r"\begin{aligned} " + r" \\ ".join(l_rows) + r" \end{aligned}",
            "\n".join(f_rows),
        )

    def _visit_group_chr(self, elem: etree._Element) -> tuple[str, str, str]:
        gpr = _child(elem, "groupChrPr")
        chr_val = _get_val(_child(gpr, "chr"), "⏟") if gpr is not None else "⏟"
        pos = _get_val(_child(gpr, "pos"), "bot") if gpr is not None else "bot"
        e_el = _child(elem, "e")
        e_t, e_l, e_f = self._visit(e_el) if e_el is not None else ("", "", "")
        if pos == "top" or chr_val == "⏞":
            return f"overbrace({e_t})", rf"\overbrace{{{e_l}}}", e_f
        return f"underbrace({e_t})", rf"\underbrace{{{e_l}}}", e_f


def convert_omml_element(elem: etree._Element) -> OMMLConversionResult:
    """Convert an `lxml` OMML `<m:oMathPara>` or `<m:oMath>` element."""
    return _OMMLConverter().convert(elem)


def convert_omml_xml(xml_str: str) -> OMMLConversionResult:
    """Convert an OMML XML string into Typst, LaTeX, and fallback text."""
    root = etree.fromstring(xml_str.encode("utf-8"))
    return convert_omml_element(root)

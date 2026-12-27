"""Explicit static Unicode compatibility superscript/subscript decoding (no blanket NFKC)."""

from __future__ import annotations

import unicodedata


UNICODE_SUPERSCRIPT_MAP: dict[str, str] = {
    "\u2070": "0",  # ⁰
    "\u00b9": "1",  # ¹
    "\u00b2": "2",  # ²
    "\u00b3": "3",  # ³
    "\u2074": "4",  # ⁴
    "\u2075": "5",  # ⁵
    "\u2076": "6",  # ⁶
    "\u2077": "7",  # ⁷
    "\u2078": "8",  # ⁸
    "\u2079": "9",  # ⁹
    "\u207a": "+",  # ⁺
    "\u207b": "-",  # ⁻
    "\u207c": "=",  # ⁼
    "\u207d": "(",  # ⁽
    "\u207e": ")",  # ⁾
    "\u2071": "i",  # ⁱ
    "\u207f": "n",  # ⁿ
    "\u1d43": "a",  # ᵃ
    "\u1d47": "b",  # ᵇ
    "\u1d9c": "c",  # ᶜ
    "\u1d48": "d",  # ᵈ
    "\u1d49": "e",  # ᵉ
    "\u1da0": "f",  # ᶠ
    "\u1d4d": "g",  # ᵍ
    "\u02b0": "h",  # ʰ
    "\u02b2": "j",  # ʲ
    "\u1d4f": "k",  # ᵏ
    "\u02e1": "l",  # ˡ
    "\u1d50": "m",  # ᵐ
    "\u1d52": "o",  # ᵒ
    "\u1d56": "p",  # ᵖ
    "\u02b3": "r",  # ʳ
    "\u02e2": "s",  # ˢ
    "\u1d57": "t",  # ᵗ
    "\u1d58": "u",  # ᵘ
    "\u1d5b": "v",  # ᵛ
    "\u02b7": "w",  # ʷ
    "\u02e3": "x",  # ˣ
    "\u02b8": "y",  # ʸ
    "\u1dbb": "z",  # ᶻ
}

UNICODE_SUBSCRIPT_MAP: dict[str, str] = {
    "\u2080": "0",  # ₀
    "\u2081": "1",  # ₁
    "\u2082": "2",  # ₂
    "\u2083": "3",  # ₃
    "\u2084": "4",  # ₄
    "\u2085": "5",  # ₅
    "\u2086": "6",  # ₆
    "\u2087": "7",  # ₇
    "\u2088": "8",  # ₈
    "\u2089": "9",  # ₉
    "\u208a": "+",  # ₊
    "\u208b": "-",  # ₋
    "\u208c": "=",  # ₌
    "\u208d": "(",  # ₍
    "\u208e": ")",  # ₎
    "\u2090": "a",  # ₐ
    "\u2091": "e",  # ₑ
    "\u2092": "o",  # ₒ
    "\u2093": "x",  # ₓ
    "\u2095": "h",  # ₕ
    "\u2096": "k",  # ₖ
    "\u2097": "l",  # ₗ
    "\u2098": "m",  # ₘ
    "\u2099": "n",  # ₙ
    "\u209a": "p",  # ₚ
    "\u209b": "s",  # ₛ
    "\u209c": "t",  # ₜ
    "\u1d62": "i",  # ᵢ
    "\u1d63": "r",  # ᵣ
    "\u1d64": "u",  # ᵤ
    "\u1d65": "v",  # ᵥ
    "\u2c7c": "j",  # ⱼ
}

_EXPLICIT_UNMAPPED_COMPAT = frozenset(
    {
        "\u00aa",  # ª
        "\u00ba",  # º
        "\u00bc",  # ¼
        "\u00bd",  # ½
        "\u00be",  # ¾
        "\u2103",  # ℃
        "\u2109",  # ℉
        "\u2116",  # №
        "\u2120",  # ℠
        "\u2121",  # ℡
        "\u2122",  # ™
    }
)


def decode_unicode_script_char(ch: str) -> tuple[str, str] | None:
    """Decode one explicit Unicode compat script char into ('superscript'|'subscript', ascii_char)."""
    if len(ch) != 1:
        return None
    if ch in UNICODE_SUPERSCRIPT_MAP:
        return ("superscript", UNICODE_SUPERSCRIPT_MAP[ch])
    if ch in UNICODE_SUBSCRIPT_MAP:
        return ("subscript", UNICODE_SUBSCRIPT_MAP[ch])
    return None


def is_supported_unicode_script_char(ch: str) -> bool:
    """Return True iff ch is in the explicit supported super/subscript mapping."""
    return len(ch) == 1 and (ch in UNICODE_SUPERSCRIPT_MAP or ch in UNICODE_SUBSCRIPT_MAP)


def is_unmapped_unicode_compat_char(ch: str) -> bool:
    """Return True for unmapped compatibility chars (½, ™, ℃, №, unmapped super/subs)."""
    if len(ch) != 1:
        return False
    if is_supported_unicode_script_char(ch):
        return False
    if ch in _EXPLICIT_UNMAPPED_COMPAT:
        return True
    decomp = unicodedata.decomposition(ch)
    if decomp and any(tag in decomp for tag in ("<super>", "<sub>", "<fraction>", "<compat>")):
        return True
    return False

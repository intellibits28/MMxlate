"""Evidence-based font and glyph capability registry for Stage 11 PDF math extraction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from processors.math_ir import SymbolStyle


class CapabilityStatus(str, Enum):
    """Explicit verification states for font families and glyph mappings."""

    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class GlyphMappingRecord:
    """Single evidence-backed font/codepoint-to-MathIR-symbol mapping."""

    source_pdf: str
    font_name: str
    codepoint: str
    raw_char: str
    expected_symbol: str
    expected_style: str
    evidence_method: str
    verification_status: str
    test_case_id: str
    notes: str = ""


@dataclass(frozen=True)
class FontCapabilityEntry:
    """Normalized font family capability classification with explicit provenance."""

    normalized_family: str
    aliases: tuple[str, ...]
    classification: str  # "dedicated_math" | "prose_or_mixed_inline" | "extension_delimiter" | "unsupported_publisher_symbol"
    capability_status: str
    glyph_mappings: tuple[GlyphMappingRecord, ...] = ()
    unsupported_codepoints: tuple[str, ...] = ()
    known_limitations: str = ""


_SUPPORTED_OPENTYPE_MATH_ENTRIES: tuple[FontCapabilityEntry, ...] = (
    FontCapabilityEntry(
        normalized_family="newcmmath",
        aliases=("newcmmath",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Modern Unicode math font; radicals/big-ops remain blocked by Stage 7 MathIR v1.0 scope.",
    ),
    FontCapabilityEntry(
        normalized_family="cambriamath",
        aliases=("cambriamath",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Observed in 15-AI-Algorithms.pdf p.5 & p.14; combining marks and big-ops remain unsupported.",
    ),
    FontCapabilityEntry(
        normalized_family="xchartermath",
        aliases=("xchartermath",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Observed in 2502.02533v2.pdf p.5 & p.6.",
    ),
    FontCapabilityEntry(
        normalized_family="stix_math",
        aliases=("stixtwomath", "stixgeneral", "stixmath", "stixintegrals", "stixsize"),
        classification="dedicated_math",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        known_limitations="STIX math variants supported for standard Unicode math; text variants excluded from dedicated_math.",
    ),
    FontCapabilityEntry(
        normalized_family="texgyre_math",
        aliases=("texgyretermesmath", "texgyrepagellamath", "texgyrebonummath", "texgyrescholamath"),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Requires explicit 'math' in TeXGyre name so TeXGyreTermesX prose is never misclassified.",
    ),
    FontCapabilityEntry(
        normalized_family="latinmodern_math",
        aliases=("latinmodernmath", "lmmath"),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Requires explicit 'math' so LatinModernRoman stays prose.",
    ),
    FontCapabilityEntry(
        normalized_family="asana_math",
        aliases=("asanamath",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.VERIFIED.value,
    ),
)

_PARTIALLY_VERIFIED_TEX_MATH_ENTRIES: tuple[FontCapabilityEntry, ...] = (
    FontCapabilityEntry(
        normalized_family="cmex",
        aliases=("cmex",),
        classification="extension_delimiter",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        glyph_mappings=(
            GlyphMappingRecord(
                source_pdf="doc_mc_2018 (1802.01528v3) p.8, p.10",
                font_name="CMEX10",
                codepoint="U+F8EE..U+F8FB",
                raw_char="\uf8ee",
                expected_symbol="[ / ] / ( / ) vertical stack piece",
                expected_style=SymbolStyle.UPRIGHT.value,
                evidence_method="pdf_geometry_and_visual_crop",
                verification_status=CapabilityStatus.VERIFIED.value,
                test_case_id="phase4_cmex_test_01",
                notes="Must form complete top->extender*->bottom vertical stack assembled by cmex.py.",
            ),
            GlyphMappingRecord(
                source_pdf="doc_mc_2018 (1802.01528v3) p.10",
                font_name="CMEX10",
                codepoint="U+0010..U+0017",
                raw_char="\x12",
                expected_symbol="( / ) / [ / ] tall paired delimiter",
                expected_style=SymbolStyle.UPRIGHT.value,
                evidence_method="pdf_geometry_and_visual_crop",
                verification_status=CapabilityStatus.VERIFIED.value,
                test_case_id="phase4_cmex_test_07",
                notes="Must match valid CMEX open/close pair before pre-gate.",
            ),
        ),
        unsupported_codepoints=("U+0050..U+005F", "unpaired PUA/control"),
        known_limitations="Big-operator glyphs in CMEX10 (sum/union/product) remain unsupported.",
    ),
    FontCapabilityEntry(
        normalized_family="cmmi",
        aliases=("cmmi",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        known_limitations="Computer Modern Math Italic observed in Matrix Calculus, Calculus_for, and p196.",
    ),
    FontCapabilityEntry(
        normalized_family="cmsy",
        aliases=("cmsy",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        known_limitations="Computer Modern Math Symbols; standard binary/relation Unicode verified, custom PUA blocked.",
    ),
    FontCapabilityEntry(
        normalized_family="rpxmi",
        aliases=("rpxmi",),
        classification="dedicated_math",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        glyph_mappings=(
            GlyphMappingRecord(
                source_pdf="sensors-20-04799.pdf p.8",
                font_name="Rpxmi",
                codepoint="U+00B5",
                raw_char="\u00b5",
                expected_symbol="mu",
                expected_style=SymbolStyle.ITALIC.value,
                evidence_method="tounicode_and_visual_crop_N_mu_sigma",
                verification_status=CapabilityStatus.VERIFIED.value,
                test_case_id="phase3_registry_test_rpxmi_mu",
                notes="Rpxmi encodes Greek mu using U+00B5 MICRO SIGN in N(mu, sigma).",
            ),
            GlyphMappingRecord(
                source_pdf="sensors-20-04799.pdf p.8, p.11",
                font_name="Rpxmi",
                codepoint="U+03C3",
                raw_char="\u03c3",
                expected_symbol="sigma",
                expected_style=SymbolStyle.ITALIC.value,
                evidence_method="tounicode_and_visual_crop",
                verification_status=CapabilityStatus.VERIFIED.value,
                test_case_id="phase1_mixed_font_test_04",
            ),
            GlyphMappingRecord(
                source_pdf="sensors-20-04799.pdf p.11",
                font_name="Rpxmi",
                codepoint="U+03C4",
                raw_char="\u03c4",
                expected_symbol="tau",
                expected_style=SymbolStyle.ITALIC.value,
                evidence_method="tounicode_and_visual_crop",
                verification_status=CapabilityStatus.VERIFIED.value,
                test_case_id="phase1_mixed_font_test_01",
            ),
        ),
        known_limitations="Only U+00B5, standard Greek, and verified ASCII mappings accepted.",
    ),
    FontCapabilityEntry(
        normalized_family="newtx_and_tx_px",
        aliases=("newtxmi", "txmia", "txsys", "pxsy", "pazomath", "msbm", "msam"),
        classification="dedicated_math",
        capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
        known_limitations="Observed in arXiv 2602 and Sensors 2020; control/corrupted '_' slots remain rejected.",
    ),
)

_PROSE_OR_MIXED_TEXT_ENTRIES: tuple[FontCapabilityEntry, ...] = (
    FontCapabilityEntry(
        normalized_family="cm_roman_text",
        aliases=("cmr", "cmbx", "cmti", "sfrm", "sfti"),
        classification="prose_or_mixed_inline",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Renders both prose and inline operators/digits ('=', '0', '('); never marks full band as dedicated_math.",
    ),
    FontCapabilityEntry(
        normalized_family="texgyre_text",
        aliases=("texgyretermesx", "texgyrepagella", "texgyreheros"),
        classification="prose_or_mixed_inline",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Ordinary text family from arXiv 2602; kept out of dedicated_math to prevent prose clustering blowup.",
    ),
    FontCapabilityEntry(
        normalized_family="publisher_and_system_prose",
        aliases=(
            "timesnewromanpsmt", "times-roman", "xcharter-roman", "xcharter-italic",
            "urwpalladiol", "arialmt", "notosansmyanmar", "minionpro", "libertinusserif",
            "helvetica", "nimbusromno9l",
        ),
        classification="prose_or_mixed_inline",
        capability_status=CapabilityStatus.VERIFIED.value,
        known_limitations="Ordinary prose fonts eligible only for conservative mixed-font inline expansion of verified operators/digits.",
    ),
)

_UNSUPPORTED_PUBLISHER_SYMBOL_ENTRIES: tuple[FontCapabilityEntry, ...] = (
    FontCapabilityEntry(
        normalized_family="pxex_mtex",
        aliases=("pxex", "mtex"),
        classification="unsupported_publisher_symbol",
        capability_status=CapabilityStatus.UNSUPPORTED.value,
        unsupported_codepoints=("all_slots",),
        known_limitations="Custom extension encodings emit shifted ASCII such as 'qPN' for radicals/sums (sensors p.11).",
    ),
    FontCapabilityEntry(
        normalized_family="springer_advtt_advot",
        aliases=("advtt", "advot"),
        classification="unsupported_publisher_symbol",
        capability_status=CapabilityStatus.UNSUPPORTED.value,
        unsupported_codepoints=("_", "U+00BC", "U+00F0", "U+00DE", "U+00FE", "U+FB00..U+FB04", "<0x20"),
        known_limitations="Springer custom text/symbol encodings shift delimiters and hbar into '_', 'ð', '¼', 'Þ', 'ﬃ' (s42005 p.3, p.6).",
    ),
    FontCapabilityEntry(
        normalized_family="springer_advp_symbol",
        aliases=("advp", "advmacmth", "advels"),
        classification="unsupported_publisher_symbol",
        capability_status=CapabilityStatus.UNSUPPORTED.value,
        unsupported_codepoints=("all_slots",),
        known_limitations="Springer custom math symbol/extension fonts (e.g. AdvP4C4E46, AdvP4C4E51, AdvMacMthSyN, AdvEls-ent8) remap ASCII slots such as 'Z' (integral), ';', ':' to math symbols (s42005 p.3, p.6).",
    ),
    FontCapabilityEntry(
        normalized_family="plos_arbortext_pi",
        aliases=("arbortext", "pi_chars"),
        classification="unsupported_publisher_symbol",
        capability_status=CapabilityStatus.UNSUPPORTED.value,
        unsupported_codepoints=("U+0000..U+001F", "U+00F0", "U+00BC", "U+00FE"),
        known_limitations="PLOS Arbortext custom PI font shifts symbols into control bytes and Latin Extended mojibake (pcbi p.5, p.6).",
    ),
)

FONT_CAPABILITY_REGISTRY: tuple[FontCapabilityEntry, ...] = (
    _SUPPORTED_OPENTYPE_MATH_ENTRIES
    + _PARTIALLY_VERIFIED_TEX_MATH_ENTRIES
    + _PROSE_OR_MIXED_TEXT_ENTRIES
    + _UNSUPPORTED_PUBLISHER_SYMBOL_ENTRIES
)


def normalize_font_name(font_name: str) -> str:
    """Strip PDF subset prefixes (`ABCDEF+`) and lowercase for deterministic registry matching."""
    if not font_name:
        return ""
    return font_name.strip().split("+", 1)[-1].lower()


def lookup_font_capability(font_name: str) -> FontCapabilityEntry | None:
    """Return the registered FontCapabilityEntry matching font_name, or None if unknown."""
    base = normalize_font_name(font_name)
    if not base:
        return None
    for entry in FONT_CAPABILITY_REGISTRY:
        for alias in entry.aliases:
            if alias in base:
                # Special STIX guard: STIXTwoText / STIXGeneral-Text must not match dedicated math
                if entry.normalized_family == "stix_math" and "text" in base:
                    continue
                if entry.normalized_family == "texgyre_text" and "math" in base:
                    continue
                if entry.normalized_family == "cm_roman_text" and (
                    "cmmi" in base or "cmsy" in base or "cmex" in base
                ):
                    continue
                return entry
    # Generic substring fallback strictly for explicit "...Math..." OpenType fonts not listed above
    if "math" in base and "text" not in base:
        return FontCapabilityEntry(
            normalized_family=base,
            aliases=(base,),
            classification="dedicated_math",
            capability_status=CapabilityStatus.PARTIALLY_VERIFIED.value,
            known_limitations="Unregistered font carrying explicit Math family marker; standard Unicode allowlist enforced.",
        )
    return None


def is_dedicated_math_font(font_name: str) -> bool:
    """Return True iff the registry classifies font_name as dedicated_math or extension_delimiter."""
    entry = lookup_font_capability(font_name)
    if entry is None:
        return False
    return entry.classification in ("dedicated_math", "extension_delimiter")


def is_unsupported_symbol_font(font_name: str, raw_text: str = "") -> bool:
    """Return True if font_name uses unverified custom encodings for the given token."""
    entry = lookup_font_capability(font_name)
    if entry is None or entry.capability_status != CapabilityStatus.UNSUPPORTED.value:
        return False
    if entry.normalized_family in ("pxex_mtex", "plos_arbortext_pi", "springer_advp_symbol"):
        return True
    if entry.normalized_family == "springer_advtt_advot":
        # Allow clean ASCII alnum if encountered in AdvTT prose, but block '_' and custom slots
        if raw_text == "_" or any(ord(ch) < 0x20 or ord(ch) >= 0x80 for ch in raw_text):
            return True
    return False


def lookup_verified_glyph_mapping(font_name: str, raw_char: str) -> GlyphMappingRecord | None:
    """Return a VERIFIED GlyphMappingRecord ONLY when exact font + raw_char evidence exists."""
    entry = lookup_font_capability(font_name)
    if entry is None:
        return None
    for rec in entry.glyph_mappings:
        if rec.raw_char == raw_char and rec.verification_status == CapabilityStatus.VERIFIED.value:
            return rec
    return None


def export_registry_dict() -> dict[str, Any]:
    """Serialize the complete font capability registry cleanly for JSON reports."""
    return {
        "registry_version": "1.0",
        "entry_count": len(FONT_CAPABILITY_REGISTRY),
        "entries": [
            {
                "normalized_family": e.normalized_family,
                "aliases": list(e.aliases),
                "classification": e.classification,
                "capability_status": e.capability_status,
                "unsupported_codepoints": list(e.unsupported_codepoints),
                "known_limitations": e.known_limitations,
                "glyph_mappings": [
                    {
                        "source_pdf": m.source_pdf,
                        "font_name": m.font_name,
                        "codepoint": m.codepoint,
                        "expected_symbol": m.expected_symbol,
                        "expected_style": m.expected_style,
                        "evidence_method": m.evidence_method,
                        "verification_status": m.verification_status,
                        "test_case_id": m.test_case_id,
                        "notes": m.notes,
                    }
                    for m in e.glyph_mappings
                ],
            }
            for e in FONT_CAPABILITY_REGISTRY
        ],
    }

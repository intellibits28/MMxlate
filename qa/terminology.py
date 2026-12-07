"""Glossary adherence, cross-chapter terminology consistency, and language drift QA."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from engine.glossary import GlossaryEntry, GlossaryManager
from engine.ir import DocumentIR

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY_PATH = REPO_ROOT / "config" / "glossary.json"

_NON_PROSE_TYPES: frozenset[str] = frozenset({"image", "figure", "code", "equation", "header", "footer"})
_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+")
_BACKTICK_CODE_RE = re.compile(r"`[^`\n]+`")
_IMATH_TOKEN_RE = re.compile(r"\[\[IMATH_\d{3,}\]\]")

# Unintended foreign scripts that should never appear in Burmese translations unless present in source
_FOREIGN_SCRIPT_RES: dict[str, re.Pattern[str]] = {
    "cjk": re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF]"),
    "hangul": re.compile(r"[\uAC00-\uD7AF]"),
    "thai": re.compile(r"[\u0E00-\u0E7F]"),
    "devanagari": re.compile(r"[\u0900-\u097F]"),
    "cyrillic": re.compile(r"[\u0400-\u04FF]"),
    "arabic": re.compile(r"[\u0600-\u06FF]"),
    "hebrew": re.compile(r"[\u0590-\u05FF]"),
}

# Standard short English abbreviations commonly kept for structural terms
_EXTRA_ALLOWED_ABBREVS: dict[str, tuple[str, ...]] = {
    "figure": ("fig.", "fig"),
    "table": ("tab.", "tab"),
    "equation": ("eq.", "eqs.", "eq"),
}


def _strip_protected_source_spans(text: str) -> str:
    """Remove URLs, inline code, and IMATH tokens before matching prose glossary terms."""
    cleaned = _URL_RE.sub(" ", text or "")
    cleaned = _BACKTICK_CODE_RE.sub(" ", cleaned)
    cleaned = _IMATH_TOKEN_RE.sub(" ", cleaned)
    return cleaned


def _extract_acceptable_forms(entry: GlossaryEntry) -> dict[str, list[str]]:
    """Derive acceptable Burmese stems, English forms, and paired forms for a glossary entry.

    Follows STYLE.md §3 & §11 and config/glossary.json conventions:
    - Full target_term (e.g. `ဒယ်ရီဗေးတစ် (derivative)`)
    - Core Burmese stem before parenthetical (e.g. `ဒယ်ရီဗေးတစ်`), plus singular stem without trailing `များ`
    - Parenthetical English term (e.g. `derivative`) or `source_term` when pairing/keeping English is allowed
    - Slash-separated alternatives (e.g. `A / B`)
    """
    target = (entry.target_term or "").strip()
    source = (entry.source_term or "").strip()

    burmese_forms: list[str] = []
    english_forms: list[str] = []

    # Extract parenthetical hints like "(derivative)" or "(Algorithm)"
    paren_matches = re.findall(r"\(([^()]+)\)", target)
    outside_paren = re.sub(r"\([^()]*\)", "", target).strip()

    def _add_unique(bucket: list[str], val: str) -> None:
        v = val.strip()
        if v and v not in bucket:
            bucket.append(v)

    for candidate in re.split(r"[/|;]", outside_paren):
        cand = candidate.strip()
        if not cand:
            continue
        if any("\u1000" <= ch <= "\u109F" for ch in cand):
            _add_unique(burmese_forms, cand)
            # Also accept singular Burmese stem without plural suffix `များ`
            if cand.endswith("များ") and len(cand) > 4:
                _add_unique(burmese_forms, cand[:-4])
        else:
            _add_unique(english_forms, cand)

    for pm in paren_matches:
        for sub in re.split(r"[/|;,]", pm):
            sub_c = sub.strip()
            if not sub_c:
                continue
            if any("\u1000" <= ch <= "\u109F" for ch in sub_c):
                _add_unique(burmese_forms, sub_c)
            else:
                _add_unique(english_forms, sub_c)

    if entry.keep_english or target.lower() == source.lower():
        _add_unique(english_forms, source)

    # Entries whose target includes a parenthetical English form (e.g. "ဖန်ရှင် (function)")
    # or structural references (Figure/Table/Equation) permit either the Burmese stem or English form
    if paren_matches or source.lower() in _EXTRA_ALLOWED_ABBREVS:
        _add_unique(english_forms, source)
        for abbr in _EXTRA_ALLOWED_ABBREVS.get(source.lower(), ()):
            _add_unique(english_forms, abbr)

    return {
        "full": [target] if target else [],
        "burmese": burmese_forms,
        "english": english_forms,
    }


def _contains_english_term(text: str, term: str, case_sensitive: bool) -> bool:
    if not term:
        return False
    escaped = re.escape(term)
    starts_word = term[0].isalnum() or term[0] == "_"
    ends_word = term[-1].isalnum() or term[-1] == "_"
    prefix = r"(?<![A-Za-z0-9_])" if starts_word else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_word else ""
    flags = 0 if case_sensitive else re.IGNORECASE
    return bool(re.search(f"{prefix}{escaped}{suffix}", text, flags))


def _classify_term_usage(
    translated_text: str,
    entry: GlossaryEntry,
    forms: dict[str, list[str]],
) -> tuple[bool, str]:
    """Check if `translated_text` satisfies `entry` and return `(matched, form_kind)`.

    `form_kind` is one of `"paired"`, `"burmese"`, `"english"`, or `"missing"`.
    """
    has_burmese = any(bf in translated_text for bf in forms["burmese"])
    has_english = any(
        _contains_english_term(translated_text, ef, entry.case_sensitive)
        for ef in forms["english"]
    )

    if has_burmese and has_english:
        return True, "paired"
    if has_burmese:
        return True, "burmese"
    if has_english:
        return True, "english"
    if any(ft in translated_text for ft in forms["full"]):
        return True, "paired"
    return False, "missing"


def _load_unresolved_terms(path: Optional[str | Path]) -> list[dict[str, Any]]:
    if path is None:
        return []
    resolved = Path(path)
    if not resolved.exists() or not resolved.is_file():
        return []
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict) and isinstance(data.get("unresolved_terms"), list):
        return list(data["unresolved_terms"])
    if isinstance(data, list):
        return list(data)
    return []


def _detect_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not text:
        return counts
    for script_name, pattern in _FOREIGN_SCRIPT_RES.items():
        hits = pattern.findall(text)
        if hits:
            counts[script_name] = len(hits)
    return counts


_MYANMAR_SYL_RE = re.compile(
    r"((?:[\u1000-\u1021\u104E]\u1039[\u1000-\u1021]|[\u1000-\u1021])"
    r"[\u103B-\u103E\u102B-\u1038]*(?:[\u1000-\u1021]\u103A[\u1037\u1038]?)?)"
    r"\1+"
)
_MYANMAR_SYL_TRI_RE = re.compile(
    r"((?:[\u1000-\u1021\u104E]\u1039[\u1000-\u1021]|[\u1000-\u1021])"
    r"[\u103B-\u103E\u102B-\u1038]*(?:[\u1000-\u1021]\u103A[\u1037\u1038]?)?)"
    r"\1{2,}"
)
_ALLOWED_BURMESE_REDUPLICATIONS = frozenset({
    "တဖြည်းဖြည်း", "အသေးစိတ်", "ကောင်းကောင်း", "သေသေချာချာ", "အမျိုးမျိုး",
    "တစ်ခုခု", "များများ", "ပိုပို", "နည်းနည်း", "အထပ်ထပ်", "အဆင့်ဆင့်",
    "အပြန်အလှန်", "အချင်းချင်း", "အလိုအလျောက်", "အမှန်တကယ်", "စနစ်တကျ",
    "တစ်စိတ်တစ်ပိုင်း", "အတိအကျ", "သီးသီးသန့်သန့်", "ကိုယ်စီကိုယ်စီ",
    "ကြီးကြီးမားမား", "ကွဲကွဲပြားပြား", "တိတိကျကျ", "စဉ်စဉ်ဆက်ဆက်",
    "တိုက်တိုက်ရိုက်ရိုက်", "မှန်မှန်ကန်ကန်", "ရှင်းရှင်းလင်းလင်း",
    "ညီညီမျှမျှ", "တစ်ပုံစံတည်း", "အားလုံး", "တစ်ခုတည်း",
    "စုစုပေါင်း",
})


def _find_repeated_syllables(text: str, allowed_terms: set[str]) -> list[str]:
    """Return corrupted repeated/tripled Myanmar syllable artifacts in headings/titles."""
    if not text:
        return []
    hits: list[str] = []
    # Normalize contiguous Myanmar word tokens
    for tok in re.findall(r"[\u1000-\u109F]+", text):
        if tok in _ALLOWED_BURMESE_REDUPLICATIONS or tok in allowed_terms:
            continue
        if len(tok) >= 4 and any(aw.startswith(tok) for aw in _ALLOWED_BURMESE_REDUPLICATIONS):
            continue
        if any(tok in at or at in tok for at in allowed_terms if len(at) >= 4):
            # Still reject 3x stutters even inside longer strings unless exact match
            pass
        m3 = _MYANMAR_SYL_TRI_RE.search(tok)
        if m3 and len(m3.group(1)) >= 1:
            hits.append(tok)
            continue
        for m2 in _MYANMAR_SYL_RE.finditer(tok):
            # 2x repeat inside a word followed by a trailing Myanmar stem (e.g. ကဲကဲကုလပ်, ချဲ့ချဲ့ထွင်ခြင်း)
            if len(m2.group(1)) < 2:
                continue
            trailing = tok[m2.end():]
            if not trailing:
                continue
            # Allow AABB adverbs where the trailing part is itself a clean 2x reduplication
            if re.fullmatch(r"(.+)\1", trailing):
                continue
            if not any(at in tok for at in allowed_terms if len(at) >= 4):
                hits.append(tok)
                break
    return hits


def check_terminology(
    ir: DocumentIR,
    *,
    glossary_path: str | Path | None = DEFAULT_GLOSSARY_PATH,
    override_glossary_path: str | Path | None = None,
    unresolved_terms_path: str | Path | None = None,
    chapter_id: str | None = None,
    output_pdf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run glossary adherence, cross-chapter consistency, and script-drift QA checks.

    Returns
    -------
    dict with keys:
      status, glossary_version, terms_checked, glossary_matches,
      glossary_violations, consistency_warnings, language_drift_issues,
      unresolved_terms, issues
    """
    base_p = Path(glossary_path) if glossary_path is not None else None
    override_p = Path(override_glossary_path) if override_glossary_path is not None else None
    glossary = GlossaryManager.load(base_path=base_p, override_path=override_p)
    unresolved_terms = _load_unresolved_terms(unresolved_terms_path)

    scoped_blocks = [
        b
        for b in ir.blocks
        if (chapter_id is None or b.chapter_id == chapter_id)
        and (b.block_type or "").lower() not in _NON_PROSE_TYPES
        and (b.translation_status or "").lower() == "translated"
        and bool((b.translated_text or "").strip())
    ]

    forms_cache: dict[str, dict[str, list[str]]] = {
        e.source_term: _extract_acceptable_forms(e) for e in glossary.entries
    }

    terms_checked = 0
    glossary_matches = 0
    glossary_violations: list[dict[str, Any]] = []
    language_drift_issues: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    # Track per-term, per-chapter usage kinds for cross-chapter consistency checks
    # term -> chapter_id -> set of {"paired", "burmese", "english"}
    term_chapter_forms: dict[str, dict[str, set[str]]] = {}

    for blk in scoped_blocks:
        src_clean = _strip_protected_source_spans(blk.source_text or "")
        tr_text = (blk.translated_text or "").strip()

        # 1. Glossary term matching & adherence check (context-aware: heading_only + exclude_patterns)
        matched_entries = glossary.match_text(src_clean, block_type=blk.block_type)
        for entry in matched_entries:
            terms_checked += 1
            forms = forms_cache[entry.source_term]
            ok, form_kind = _classify_term_usage(tr_text, entry, forms)
            if ok:
                glossary_matches += 1
                # Track consistency for entries with Burmese stems (both paired and Burmese-only)
                if forms["burmese"]:
                    term_chapter_forms.setdefault(entry.source_term, {}).setdefault(
                        blk.chapter_id, set()
                    ).add(form_kind)
            else:
                if forms["burmese"]:
                    term_chapter_forms.setdefault(entry.source_term, {}).setdefault(
                        blk.chapter_id, set()
                    ).add("unapproved_variant")
                excerpt = tr_text[:140] + ("..." if len(tr_text) > 140 else "")
                glossary_violations.append(
                    {
                        "block_id": blk.block_id,
                        "source_page": blk.source_page,
                        "source_term": entry.source_term,
                        "expected": entry.target_term,
                        "excerpt": excerpt,
                    }
                )
                issues.append(
                    {
                        "severity": "warning",
                        "code": "glossary_term_mismatch",
                        "block_id": blk.block_id,
                        "message": (
                            f"Glossary term {entry.source_term!r} (expected {entry.target_term!r}) "
                            f"not matched in translated block {blk.block_id}"
                        ),
                    }
                )

        # 2. Language / unintended script drift check
        src_scripts = _detect_scripts(blk.source_text or "")
        tr_scripts = _detect_scripts(tr_text)
        drifted: dict[str, int] = {
            sc: cnt for sc, cnt in tr_scripts.items() if sc not in src_scripts
        }
        if drifted:
            total_drift_chars = sum(drifted.values())
            scripts_found = sorted(drifted.keys())
            excerpt = tr_text[:140] + ("..." if len(tr_text) > 140 else "")
            severity = "error" if total_drift_chars >= 3 else "warning"
            language_drift_issues.append(
                {
                    "block_id": blk.block_id,
                    "source_page": blk.source_page,
                    "scripts_found": scripts_found,
                    "char_count": total_drift_chars,
                    "excerpt": excerpt,
                }
            )
            issues.append(
                {
                    "severity": severity,
                    "code": "unexpected_script_drift",
                    "block_id": blk.block_id,
                    "message": (
                        f"Unintended foreign script(s) {scripts_found} ({total_drift_chars} chars) "
                        f"detected in translated block {blk.block_id}"
                    ),
                }
            )

        # 2b. Duplicated Burmese prose word/stutter check (e.g. 'အမှန်တကယ်ပင် အမှန်တကယ်', 'ခွဲခြင် ခွဲခြမ်း')
        m_dup = re.search(
            r"(?:^|[\s(\[\"'“‘။၊])([\u1000-\u109F]{5,})(?:ပင်|သာ)?\s+\1(?=(?:ပင်|သာ)?(?:[\s.,;:!?)\]}\"'”’။၊]|$))|ခွဲခြင်\s+ခွဲခြမ်း",
            tr_text,
        )
        if m_dup and m_dup.group(0).strip() not in _ALLOWED_BURMESE_REDUPLICATIONS:
            issues.append(
                {
                    "severity": "error",
                    "code": "prose_word_duplication",
                    "block_id": blk.block_id,
                    "message": (
                        f"Duplicated Burmese word/phrase {m_dup.group(0)!r} detected in block {blk.block_id}"
                    ),
                }
            )

    # 3. Cross-chapter terminology consistency check (full-book scope)
    consistency_warnings: list[dict[str, Any]] = []
    if chapter_id is None:
        for term, ch_map in sorted(term_chapter_forms.items()):
            if len(ch_map) < 2:
                continue
            all_kinds = set().union(*ch_map.values())
            # Case A: standardized term uses approved form in some chapters and unapproved variant in others
            approved_chs = [cid for cid, ks in ch_map.items() if ks & {"paired", "burmese", "english"}]
            unapproved_chs = [cid for cid, ks in ch_map.items() if "unapproved_variant" in ks]
            if approved_chs and unapproved_chs:
                msg = (
                    f"Term {term!r} uses approved glossary form in {approved_chs} "
                    f"but drifts to an unapproved Burmese/other variant in {unapproved_chs}"
                )
                consistency_warnings.append(
                    {
                        "source_term": term,
                        "chapter_variants": {cid: sorted(ks) for cid, ks in sorted(ch_map.items())},
                        "message": msg,
                    }
                )
                issues.append(
                    {
                        "severity": "warning",
                        "code": "cross_chapter_term_inconsistency",
                        "block_id": None,
                        "message": msg,
                    }
                )
                continue

            # Case B: pure un-paired split (Ch A uses ONLY burmese while Ch B uses ONLY english)
            if "paired" in all_kinds:
                continue
            only_burmese_chs = [cid for cid, ks in ch_map.items() if ks == {"burmese"}]
            only_english_chs = [cid for cid, ks in ch_map.items() if ks == {"english"}]
            if only_burmese_chs and only_english_chs:
                msg = (
                    f"Term {term!r} switches between Burmese-only ({only_burmese_chs}) "
                    f"and English-only ({only_english_chs}) across chapters without pairing"
                )
                consistency_warnings.append(
                    {
                        "source_term": term,
                        "chapter_variants": {cid: sorted(ks) for cid, ks in sorted(ch_map.items())},
                        "message": msg,
                    }
                )
                issues.append(
                    {
                        "severity": "warning",
                        "code": "cross_chapter_term_inconsistency",
                        "block_id": None,
                        "message": msg,
                    }
                )

    # 4. Repeated/tripled Burmese syllable artifact check in headings, titles, and PDF outline/heading spans
    allowed_glossary_my: set[str] = set()
    for entry in glossary.entries:
        for tok in re.findall(r"[\u1000-\u109F]+", entry.target_term or ""):
            if len(tok) >= 2:
                allowed_glossary_my.add(tok)

    seen_rep_hits: set[tuple[str | None, str]] = set()
    heading_candidates: list[tuple[str | None, str, str]] = []
    if chapter_id is None and (ir.translated_title or "").strip():
        heading_candidates.append((None, "document_title", ir.translated_title.strip()))
    for ch in ir.chapters:
        if chapter_id is not None and ch.chapter_id != chapter_id:
            continue
        if (ch.translated_title or "").strip():
            heading_candidates.append((None, f"chapter_title:{ch.chapter_id}", ch.translated_title.strip()))
    for b in ir.blocks:
        if chapter_id is not None and b.chapter_id != chapter_id:
            continue
        if (b.block_type or "").lower() == "heading" and (b.translated_text or "").strip():
            heading_candidates.append((b.block_id, f"heading:{b.block_id}", b.translated_text.strip()))

    if output_pdf_path is not None:
        pdf_p = Path(output_pdf_path)
        if pdf_p.exists() and pdf_p.is_file():
            try:
                import pymupdf as fitz  # type: ignore
                with fitz.open(str(pdf_p)) as pdf_doc:
                    for item in pdf_doc.get_toc() or []:
                        if len(item) >= 2 and str(item[1]).strip():
                            heading_candidates.append((None, "pdf_outline", str(item[1]).strip()))
                    for pg_idx in range(len(pdf_doc)):
                        p_dict = pdf_doc[pg_idx].get_text("dict") or {}
                        for pblk in p_dict.get("blocks", []):
                            if pblk.get("type") != 0:
                                continue
                            for pln in pblk.get("lines", []):
                                h_spans = [
                                    str(sp.get("text", ""))
                                    for sp in pln.get("spans", [])
                                    if float(sp.get("size", 0.0) or 0.0) >= 11.4 and str(sp.get("text", "")).strip()
                                ]
                                if h_spans:
                                    line_txt = " ".join(s.strip() for s in h_spans).strip()
                                    heading_candidates.append((None, f"pdf_page_{pg_idx + 1}", line_txt))
            except Exception:
                pass

    for blk_id_c, src_label, h_txt in heading_candidates:
        for hit_tok in _find_repeated_syllables(h_txt, allowed_glossary_my):
            dedup_k = (blk_id_c, hit_tok)
            if dedup_k in seen_rep_hits:
                continue
            seen_rep_hits.add(dedup_k)
            issues.append(
                {
                    "severity": "error",
                    "code": "repeated_syllable_in_heading",
                    "block_id": blk_id_c,
                    "message": (
                        f"Repeated/tripled Burmese syllable artifact {hit_tok!r} detected in "
                        f"{src_label}: {h_txt[:100]!r}"
                    ),
                }
            )

    has_error = any(i["severity"] == "error" for i in issues)
    has_warning = any(i["severity"] == "warning" for i in issues)
    status = "failed" if has_error else ("warning" if has_warning else "passed")

    return {
        "status": status,
        "glossary_version": glossary.version,
        "terms_checked": terms_checked,
        "glossary_matches": glossary_matches,
        "glossary_violations": glossary_violations,
        "consistency_warnings": consistency_warnings,
        "language_drift_issues": language_drift_issues,
        "unresolved_terms": unresolved_terms,
        "issues": issues,
    }

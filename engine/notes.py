"""Structured Translation Notes / Source Warnings engine (MVP).

Enforces strict non-mutation of extracted source_text while capturing:
  - extraction_uncertainty (code-first raw PDF/OCR extraction telemetry)
  - possible_source_error  (model-suspected typo/formula/reference warnings; never confirmed by default)
  - terminology_ambiguity  (model/review notes for context-sensitive terms)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

NOTE_CATEGORIES_MVP: tuple[str, ...] = (
    "extraction_uncertainty",
    "possible_source_error",
    "terminology_ambiguity",
)
NOTE_SEVERITIES: tuple[str, ...] = ("info", "warning", "error")
NOTE_ORIGINS: tuple[str, ...] = ("code_extraction", "model_suspected", "user_override")
NOTE_STATUSES: tuple[str, ...] = ("open", "accepted", "dismissed", "resolved")

CATEGORY_LABELS_MY: dict[str, str] = {
    "extraction_uncertainty": "ထုတ်ယူမှု မသေချာချက်",
    "possible_source_error": "မူရင်းအမှား ဖြစ်နိုင်ခြေ",
    "terminology_ambiguity": "ဝေါဟာရ အနက်ကွဲလွဲမှု",
}

MODEL_SUSPECTED_DISCLAIMER_MY = "[မူရင်းသံသယ — စစ်ဆေးရန်]"


@dataclass
class TranslationNote:
    """Single structured Translation Note / Source Warning attached to a ContentBlock."""

    note_id: str
    category: str
    severity: str
    needs_review: bool
    origin: str
    confirmed: bool
    status: str
    chapter_id: str
    block_id: str
    source_page: Optional[int]
    source_excerpt: str
    asset_ref: Optional[str]
    literal_rendering: str
    note_burmese: str
    suggested_term: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.category not in NOTE_CATEGORIES_MVP:
            raise ValueError(f"Invalid MVP note category: {self.category!r}")
        if self.severity not in NOTE_SEVERITIES:
            raise ValueError(f"Invalid note severity: {self.severity!r}")
        if self.origin not in NOTE_ORIGINS:
            raise ValueError(f"Invalid note origin: {self.origin!r}")
        if self.status not in NOTE_STATUSES:
            raise ValueError(f"Invalid note status: {self.status!r}")
        self.needs_review = bool(self.needs_review)
        self.confirmed = bool(self.confirmed)
        self.source_excerpt = (self.source_excerpt or "").strip()
        self.note_burmese = (self.note_burmese or "").strip()
        self.literal_rendering = self.literal_rendering or ""
        if self.asset_ref == "":
            self.asset_ref = None
        if self.suggested_term == "":
            self.suggested_term = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TranslationNote":
        return cls(
            note_id=str(data["note_id"]),
            category=str(data["category"]),
            severity=str(data.get("severity") or "warning"),
            needs_review=bool(data.get("needs_review", True)),
            origin=str(data.get("origin") or "code_extraction"),
            confirmed=bool(data.get("confirmed", False)),
            status=str(data.get("status") or "open"),
            chapter_id=str(data.get("chapter_id") or "ch_001"),
            block_id=str(data["block_id"]),
            source_page=data.get("source_page"),
            source_excerpt=str(data.get("source_excerpt") or ""),
            asset_ref=data.get("asset_ref"),
            literal_rendering=str(data.get("literal_rendering") or ""),
            note_burmese=str(data.get("note_burmese") or ""),
            suggested_term=data.get("suggested_term"),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


_MYANMAR_COMBINING_MARKS_RE = re.compile(
    r"[\u102B-\u103E\u1056-\u1059\u105E-\u1060\u1062-\u1064\u1067-\u106D\u1071-\u1074\u1082-\u108D\u108F\u109A-\u109D]"
)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _safe_truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly at sentence/word boundaries without splitting Myanmar grapheme clusters."""
    s = (text or "").strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s

    lo = max(1, int(max_chars * 0.60))
    cut: int | None = None

    # 1. Prefer sentence boundary within [lo, max_chars]
    for m in re.finditer(r"[။.!?](?:\s|$)", s[: max_chars + 1]):
        end_pos = m.start() + 1
        if lo <= end_pos <= max_chars:
            cut = end_pos

    # 2. Otherwise cut at whitespace within [lo, max_chars]
    if cut is None:
        ws_pos = s.rfind(" ", lo, max_chars + 1)
        if ws_pos >= lo:
            cut = ws_pos

    # 3. Fallback: back off from max_chars so we never split a Myanmar combining mark or virama cluster
    if cut is None:
        cut = max_chars
        while cut > 1 and (
            _MYANMAR_COMBINING_MARKS_RE.match(s[cut])
            or s[cut - 1] == "\u1039"
        ):
            cut -= 1

    out = s[:cut].rstrip()
    # Strip trailing unmatched opening bracket left by truncation
    if out.endswith("[") and out.count("[") > out.count("]"):
        out = out[:-1].rstrip()
    if not out.endswith(("။", ".", "!", "?", "…")):
        out = out.rstrip("၊,;: ") + "…"
    return out


def make_note_id(block_id: str, category: str, origin: str, source_excerpt: str) -> str:
    """Create a deterministic, deduplication-safe note identifier."""
    digest = hashlib.sha256(
        f"{block_id}|{category}|{origin}|{_norm_ws(source_excerpt).lower()}".encode("utf-8")
    ).hexdigest()[:12]
    return f"note_{digest}"


def analyze_extraction_uncertainty(ir: Any) -> list[TranslationNote]:
    """Inspect DocumentIR + raw PDF/OCR telemetry deterministically (0 LLM calls).

    Strictly read-only on `block.source_text`: detects probable extraction uncertainty
    such as low OCR confidence, `.notdef`/`U+FFFD` glyphs, ligature artifacts,
    scanned equation crops, split page-boundary sentences, or inline-math crop bleed.
    """
    notes: list[TranslationNote] = []
    seen_ids: set[str] = set()
    now = _utc_now_iso()

    def _emit(
        *,
        blk: Any,
        severity: str,
        excerpt: str,
        note_mm: str,
        asset_ref: Optional[str] = None,
    ) -> None:
        clean_excerpt = _safe_truncate_text(_norm_ws(excerpt), 320) or f"[block:{blk.block_id}]"
        nid = make_note_id(blk.block_id, "extraction_uncertainty", "code_extraction", clean_excerpt)
        if nid in seen_ids:
            return
        seen_ids.add(nid)
        notes.append(
            TranslationNote(
                note_id=nid,
                category="extraction_uncertainty",
                severity=severity,
                needs_review=True,
                origin="code_extraction",
                confirmed=True,
                status="open",
                chapter_id=str(getattr(blk, "chapter_id", "ch_001") or "ch_001"),
                block_id=str(blk.block_id),
                source_page=getattr(blk, "source_page", None),
                source_excerpt=clean_excerpt,
                asset_ref=asset_ref,
                literal_rendering="",
                note_burmese=note_mm,
                created_at=now,
                updated_at=now,
            )
        )

    for blk in list(getattr(ir, "blocks", []) or []):
        if (getattr(blk, "translation_status", "") or "").lower() == "skipped":
            continue
        btype = (getattr(blk, "block_type", "") or "").lower()
        if btype in {"header", "footer"}:
            continue
        src = str(getattr(blk, "source_text", "") or "")
        fmt = getattr(blk, "formatting", None) or {}
        if not isinstance(fmt, dict):
            fmt = {}

        # 1. Unicode replacement chars or PDF .notdef glyph markers
        notdef_cnt = int(fmt.get("notdef_count") or 0)
        if "\ufffd" in src or ".notdef" in src or notdef_cnt > 0:
            _emit(
                blk=blk,
                severity="warning",
                excerpt=src[:140] or f"notdef_count={notdef_cnt}",
                note_mm=(
                    "မူရင်း PDF မှ စာသားထုတ်ယူရာတွင် ဖောင့်ကုဒ်မပြည့်စုံမှု (U+FFFD / .notdef) "
                    "တွေ့ရှိရသဖြင့် မူရင်းစာသားကို မပြင်ဆင်ဘဲ ပြန်လည်စစ်ဆေးရန် မှတ်သားထားပါသည်။"
                ),
                asset_ref=getattr(blk, "asset_path", None),
            )

        # 2. OCR low-confidence prose blocks or scanned equation crops
        if fmt.get("is_ocr"):
            ocr_conf = fmt.get("ocr_confidence")
            ocr_min = fmt.get("ocr_min_confidence")
            low_conf = (isinstance(ocr_conf, (int, float)) and float(ocr_conf) < 75.0) or (
                isinstance(ocr_min, (int, float)) and float(ocr_min) < 50.0
            )
            if fmt.get("manual_review_required") or low_conf:
                if btype == "equation":
                    note_mm = (
                        "စကင်န်ဖတ်ထားသော စာမျက်နှာမှ ညီမျှခြင်းကို 300 DPI ပုံအဖြစ် မူရင်းအတိုင်း "
                        "ထိန်းသိမ်းထားပါသည်။ မူရင်းပုံနှင့် ကိုက်ညီမှုရှိ/မရှိ စစ်ဆေးပါ။"
                    )
                else:
                    conf_desc = f" (confidence={ocr_conf:.1f}%)" if isinstance(ocr_conf, (int, float)) else ""
                    note_mm = (
                        f"စကင်န်ဖတ် OCR ထုတ်ယူမှု ယုံကြည်စိတ်ချရမှု နိမ့်ကျနေပါသည်{conf_desc}။ "
                        "မူရင်းစာမျက်နှာနှင့် နှိုင်းယှဉ်စစ်ဆေးရန် လိုအပ်ပါသည်။"
                    )
                _emit(
                    blk=blk,
                    severity="warning",
                    excerpt=src[:140] or "[OCR crop/region]",
                    note_mm=note_mm,
                    asset_ref=getattr(blk, "asset_path", None),
                )

        # 3. Raw TeX/PDF ligature or whitespace glue telemetry (e.g., oﬀthe, ﬁnal split)
        lig_artifacts = fmt.get("ligature_artifacts") or []
        if isinstance(lig_artifacts, list) and lig_artifacts:
            sample_str = ", ".join(str(x) for x in lig_artifacts[:4])
            _emit(
                blk=blk,
                severity="info",
                excerpt=sample_str,
                note_mm=(
                    f"မူရင်း PDF ထုတ်ယူရာတွင် ligature/စာလုံးဆက် ကွဲလွဲချက် ({sample_str}) "
                    "တွေ့ရှိရပါသည်။ မူရင်းစာသားကို မပြင်ဆင်ဘဲ စစ်ဆေးရန် မှတ်သားထားပါသည်။"
                ),
            )

        # 4. Mid-sentence page-break split telemetry
        if fmt.get("split_sentence_boundary"):
            _emit(
                blk=blk,
                severity="info",
                excerpt=src[-120:] if len(src) > 120 else src,
                note_mm=(
                    "ဤစာပိုဒ်သည် စာမျက်နှာအဆုံးတွင် ဝါကျတစ်ဝက်ပြတ်တောက်နေနိုင်ပါသည်။ "
                    "နောက်စာမျက်နှာနှင့် ချိတ်ဆက်မှု မှန်ကန်ကြောင်း စစ်ဆေးပါ။"
                ),
            )

        # 5. Inline math crop bleed / fallback telemetry
        for im in fmt.get("inline_math") or []:
            if not isinstance(im, dict):
                continue
            bleed = im.get("crop_bleed_hint") or im.get("fallback_reason")
            if bleed:
                _emit(
                    blk=blk,
                    severity="info",
                    excerpt=str(im.get("fallback_text") or im.get("token") or src[:80]),
                    note_mm=(
                        f"စာကြောင်းတွင်း သင်္ချာဖြတ်ပုံ ({im.get('token', 'IMATH')}) တွင် "
                        f"ထုတ်ယူမှု သတိပေးချက် ({bleed}) ရှိပါသည်။ မူရင်းပုံအတိုင်း ထိန်းသိမ်းထားပါသည်။"
                    ),
                    asset_ref=im.get("asset_path"),
                )

    return notes


def validate_and_normalize_model_notes(
    raw_notes: Sequence[Mapping[str, Any]],
    *,
    blocks_by_id: Mapping[str, Any],
    translated_by_id: Mapping[str, str],
    max_notes_per_chunk: int = 3,
) -> list[TranslationNote]:
    """Validate model-emitted translation notes and enforce strict anti-hallucination rules.

    - Requires matching chunk `block_id` and allowed MVP category (`possible_source_error` or `terminology_ambiguity`).
    - Requires `source_excerpt` to actually appear in the block's `source_text` (or inline fallback text).
    - Coerces `origin='model_suspected'`, `confirmed=False`, `needs_review=True`, `status='open'`.
    - Caps notes per chunk to avoid noisy over-flagging.
    """
    if not raw_notes:
        return []

    accepted: list[TranslationNote] = []
    seen_ids: set[str] = set()
    now = _utc_now_iso()

    for item in raw_notes:
        if len(accepted) >= max_notes_per_chunk:
            break
        if not isinstance(item, Mapping):
            continue
        bid = str(item.get("block_id") or "").strip()
        blk = blocks_by_id.get(bid)
        if blk is None:
            continue

        cat = str(item.get("category") or "").strip().lower()
        if cat not in {"possible_source_error", "terminology_ambiguity"}:
            continue

        note_mm = _norm_ws(str(item.get("note_burmese") or ""))
        excerpt = _norm_ws(str(item.get("source_excerpt") or ""))
        if not note_mm or not excerpt:
            continue

        src = str(getattr(blk, "source_text", "") or "")
        fmt = getattr(blk, "formatting", None) or {}
        searchable_parts = [_norm_ws(src)]
        for im in fmt.get("inline_math") or []:
            if isinstance(im, dict):
                searchable_parts.append(_norm_ws(str(im.get("fallback_text") or "")))
                searchable_parts.append(_norm_ws(str(im.get("typst") or "")))
        haystack = " ".join(p for p in searchable_parts if p).casefold()
        if excerpt.casefold() not in haystack:
            continue

        sev = str(item.get("severity") or "warning").strip().lower()
        if sev not in NOTE_SEVERITIES:
            sev = "warning"

        suggested_term = item.get("suggested_term")
        clean_suggested = str(suggested_term).strip() if suggested_term else None

        nid = make_note_id(bid, cat, "model_suspected", excerpt)
        if nid in seen_ids:
            continue
        seen_ids.add(nid)

        accepted.append(
            TranslationNote(
                note_id=nid,
                category=cat,
                severity=sev,
                needs_review=True,
                origin="model_suspected",
                confirmed=False,
                status="open",
                chapter_id=str(getattr(blk, "chapter_id", "ch_001") or "ch_001"),
                block_id=bid,
                source_page=getattr(blk, "source_page", None),
                source_excerpt=_safe_truncate_text(excerpt, 360),
                asset_ref=getattr(blk, "asset_path", None),
                literal_rendering=_safe_truncate_text(_norm_ws(translated_by_id.get(bid, "")), 800),
                note_burmese=note_mm,
                suggested_term=clean_suggested,
                created_at=now,
                updated_at=now,
            )
        )

    return accepted


def load_note_overrides(path: str | Path) -> list[dict[str, Any]]:
    """Load user translation-note review overrides from JSON."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Notes overrides file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [dict(x) for x in data if isinstance(x, Mapping)]
    if isinstance(data, dict):
        items = data.get("overrides") or data.get("notes") or []
        if isinstance(items, list):
            return [dict(x) for x in items if isinstance(x, Mapping)]
    raise ValueError(f"Invalid notes overrides JSON format in {p}")


def summarize_translation_notes(notes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute summary counts by category, origin, status, and review flags."""
    by_cat: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    active = 0
    dismissed = 0
    needs_review = 0
    unconfirmed_model = 0

    for n in notes:
        cat = str(n.get("category") or "unknown")
        orig = str(n.get("origin") or "unknown")
        st = str(n.get("status") or "open")
        by_cat[cat] += 1
        by_origin[orig] += 1
        by_status[st] += 1
        if st == "dismissed":
            dismissed += 1
        else:
            active += 1
            if n.get("needs_review"):
                needs_review += 1
        if orig == "model_suspected" and not bool(n.get("confirmed")):
            unconfirmed_model += 1

    return {
        "total": len(notes),
        "active": active,
        "dismissed": dismissed,
        "needs_review": needs_review,
        "unconfirmed_model_suspected": unconfirmed_model,
        "by_category": dict(sorted(by_cat.items())),
        "by_origin": dict(sorted(by_origin.items())),
        "by_status": dict(sorted(by_status.items())),
    }


def save_translation_notes_report(
    report_path: str | Path,
    doc_id: str,
    notes: Sequence[Mapping[str, Any] | TranslationNote],
) -> Path:
    """Atomically persist `<doc_id>_translation_notes.json`."""
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        n.to_dict() if isinstance(n, TranslationNote) else dict(n)
        for n in notes
    ]
    payload = {
        "doc_id": doc_id,
        "updated_at": _utc_now_iso(),
        "count": len(serialized),
        "summary": summarize_translation_notes(serialized),
        "notes": serialized,
    }
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out

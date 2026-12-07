"""Auto Tone Selection presets, zero-LLM document-type classifier, and config hashing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence

DEFAULT_LEGACY_REGISTER = "Clear, informative, natural Burmese"


@dataclass(frozen=True)
class TonePreset:
    """Definition of a Burmese translation tone preset."""

    preset_id: str
    display_name: str
    register: str
    mixed_register_default: bool
    burmese_guidance: str
    prompt_instructions: str


@dataclass(frozen=True)
class DocTypeDetection:
    """Result of zero-LLM heuristic document-type detection."""

    doc_type: str
    confidence: float
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_type": self.doc_type,
            "confidence": round(float(self.confidence), 3),
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class ToneProfile:
    """Resolved tone profile combining priority chain, preset, and mixed-register settings."""

    preset_id: str
    display_name: str
    register: str
    source: str  # "explicit_preset" | "explicit_custom" | "explicit_register" | "explicit_doc_type" | "auto_detected" | "default"
    doc_type: str
    doc_type_confidence: float
    mixed_register: bool
    prompt_instructions: str
    detection_signals: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["detection_signals"] = list(self.detection_signals)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToneProfile":
        preset_id = str(data.get("preset_id") or "default")
        preset = TONE_PRESETS.get(preset_id, TONE_PRESETS["default"])
        return cls(
            preset_id=preset_id,
            display_name=str(data.get("display_name") or preset.display_name),
            register=str(data.get("register") or preset.register),
            source=str(data.get("source") or "default"),
            doc_type=str(data.get("doc_type") or preset_id),
            doc_type_confidence=float(data.get("doc_type_confidence") or 0.0),
            mixed_register=bool(data.get("mixed_register", preset.mixed_register_default)),
            prompt_instructions=str(data.get("prompt_instructions") or preset.prompt_instructions),
            detection_signals=tuple(str(s) for s in (data.get("detection_signals") or ())),
        )


TONE_PRESETS: dict[str, TonePreset] = {
    "default": TonePreset(
        preset_id="default",
        display_name="Default (Formal-Neutral / Self-Study Burmese)",
        register=DEFAULT_LEGACY_REGISTER,
        mixed_register_default=False,
        burmese_guidance="သဘာဝကျ၍ ရှင်းလင်းတိကျသော ပုံမှန်-တရားဝင် မြန်မာစကားပြေ",
        prompt_instructions=(
            "Natural, clear, direct active self-study Burmese (`...သည်။` / `...ပါ။`). "
            "Write smooth, idiomatic active sentences; avoid stiff bookish endings (`ဖြစ်သည်`, `ဖြစ်ကြောင်း`, `စေရန် ဖြစ်သည်`, `ပြုလုပ်ခြင်းဖြစ်သည်`) "
            "and stiff pronouns (`ယင်း`, `၎င်း`) when natural phrasing (`ထို...`, direct verbs) works better. "
            "Keep repeated section labels consistent across headings (e.g. `Pattern 1/2/3` -> `ပုံစံ 1/2/3`), and keep established "
            "technical/AI terms (`swarm`, `orchestrator`, `worker`, `checker`, `thinking level`, `prompt`, `cache`, `API`, `ADK`, model/code identifiers) consistent in English."
        ),
    ),
    "academic_paper": TonePreset(
        preset_id="academic_paper",
        display_name="Academic/Research Paper",
        register="Formal academic and mathematical Burmese",
        mixed_register_default=False,
        burmese_guidance="ပညာရပ်ဆိုင်ရာ တိကျခိုင်မာသော မြန်မာစာပေဟန်",
        prompt_instructions=(
            "Formal academic/research Burmese (`...ဖြစ်သည်`, `...တွေ့ရှိရသည်`). "
            "Preserve rigorous mathematical/scientific precision, passive/impersonal framing, and English technical terms."
        ),
    ),
    "textbook_tutorial": TonePreset(
        preset_id="textbook_tutorial",
        display_name="Textbook/Tutorial",
        register="Clear pedagogical self-study Burmese with formal definitions",
        mixed_register_default=True,
        burmese_guidance="သင်ကြားရေး/ကိုယ်တိုင်လေ့လာရန် ရှင်းလင်းသော စကားပြေ (အဓိပ္ပာယ်ဖွင့်ဆိုချက်များတွင် ပညာရပ်ဆန်သော တိကျမှု ထိန်းသိမ်း)",
        prompt_instructions=(
            "Pedagogical self-study Burmese: keep intuitive explanations clear and approachable for learners, "
            "while using strict formal-mathematical precision for definitions, theorems, rules, and equations."
        ),
    ),
    "technical_manual": TonePreset(
        preset_id="technical_manual",
        display_name="Technical Manual",
        register="Concise instructional technical Burmese",
        mixed_register_default=True,
        burmese_guidance="တိကျပြတ်သားသော နည်းပညာလမ်းညွှန်ဟန်",
        prompt_instructions=(
            "Concise, procedural technical Burmese using direct imperative steps (`...ပါ`) for instructions "
            "and strict accuracy for specs, warnings, CLI flags, APIs, and code terms."
        ),
    ),
    "legal_document": TonePreset(
        preset_id="legal_document",
        display_name="Legal Document",
        register="Strict formal legal/statutory Burmese",
        mixed_register_default=False,
        burmese_guidance="တရားဝင် ဥပဒေ/စာချုပ် စံနှုန်း မြန်မာစာပေဟန်",
        prompt_instructions=(
            "Strict formal legal/statutory Burmese preserving exact obligations (`shall`/`must`/`may`), "
            "defined capitalized terms, clause cross-references, and zero paraphrasing ambiguity."
        ),
    ),
    "business_report": TonePreset(
        preset_id="business_report",
        display_name="Business Report",
        register="Professional executive business Burmese",
        mixed_register_default=False,
        burmese_guidance="စီးပွားရေးနှင့် အစီရင်ခံစာဆိုင်ရာ ပရော်ဖက်ရှင်နယ် မြန်မာဟန်",
        prompt_instructions=(
            "Crisp, executive-ready business Burmese for reports, KPIs, strategy, and financial/operational summaries; "
            "retain standard English business acronyms (KPI, ROI, YoY)."
        ),
    ),
    "general_article": TonePreset(
        preset_id="general_article",
        display_name="General Article",
        register="Accessible informative journalistic Burmese",
        mixed_register_default=False,
        burmese_guidance="ဖတ်ရှုရလွယ်ကူပြီး သဘာဝကျသော ဆောင်းပါးဟန်",
        prompt_instructions=(
            "Smooth, engaging, informative modern Burmese suitable for essays, blog posts, and non-fiction articles."
        ),
    ),
    "fiction_narrative": TonePreset(
        preset_id="fiction_narrative",
        display_name="Fiction/Narrative",
        register="Expressive literary narrative Burmese",
        mixed_register_default=False,
        burmese_guidance="ဇာတ်ကြောင်းပြန် သရုပ်ဖော် ရသစာပေဟန်",
        prompt_instructions=(
            "Natural literary narrative Burmese conveying dialogue cadence, emotional tone, imagery, and pacing smoothly "
            "without sounding stiff or textbook-like."
        ),
    ),
}

_PRESET_ALIASES: dict[str, str] = {
    "default": "default",
    "neutral": "default",
    "formal-neutral": "default",
    "formal_neutral": "default",
    "self-study": "default",
    "self_study": "default",
    "academic": "academic_paper",
    "academic_paper": "academic_paper",
    "academic/research paper": "academic_paper",
    "research": "academic_paper",
    "research_paper": "academic_paper",
    "paper": "academic_paper",
    "textbook": "textbook_tutorial",
    "textbook_tutorial": "textbook_tutorial",
    "textbook/tutorial": "textbook_tutorial",
    "tutorial": "textbook_tutorial",
    "course": "textbook_tutorial",
    "manual": "technical_manual",
    "technical": "technical_manual",
    "technical_manual": "technical_manual",
    "technical manual": "technical_manual",
    "docs": "technical_manual",
    "documentation": "technical_manual",
    "legal": "legal_document",
    "legal_document": "legal_document",
    "legal document": "legal_document",
    "contract": "legal_document",
    "policy": "legal_document",
    "treaty": "legal_document",
    "business": "business_report",
    "business_report": "business_report",
    "business report": "business_report",
    "report": "business_report",
    "executive": "business_report",
    "general": "general_article",
    "article": "general_article",
    "general_article": "general_article",
    "general article": "general_article",
    "essay": "general_article",
    "fiction": "fiction_narrative",
    "narrative": "fiction_narrative",
    "fiction_narrative": "fiction_narrative",
    "fiction/narrative": "fiction_narrative",
    "novel": "fiction_narrative",
    "story": "fiction_narrative",
}

_FORMAL_SUBREG_PREFIX_RE = re.compile(
    r"^\s*(?:Definition|Theorem|Lemma|Corollary|Proposition|Axiom|Rule|Property|"
    r"Proof|Formula|Syntax|Warning|Caution|Important|Notice|Constraint|Clause|Article|Section)\b",
    re.IGNORECASE,
)
_INLINE_OR_LATEX_MATH_RE = re.compile(
    r"\[\[(?:I?MATH)_\d{3,}\]\]|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\(?:frac|sum|partial|nabla|int)\b"
)


def normalize_preset_name(value: Optional[str]) -> Optional[str]:
    """Resolve a preset ID, alias, or display name to a canonical key in `TONE_PRESETS`."""
    if not value:
        return None
    norm = re.sub(r"[\s]+", " ", str(value).strip().lower())
    if norm in _PRESET_ALIASES:
        return _PRESET_ALIASES[norm]
    slug = norm.replace("-", "_").replace(" ", "_")
    if slug in _PRESET_ALIASES:
        return _PRESET_ALIASES[slug]
    return None


def list_tone_presets() -> list[dict[str, Any]]:
    """Return user-facing metadata for all built-in tone presets."""
    return [
        {
            "preset_id": p.preset_id,
            "display_name": p.display_name,
            "register": p.register,
            "mixed_register_default": p.mixed_register_default,
            "burmese_guidance": p.burmese_guidance,
        }
        for p in TONE_PRESETS.values()
    ]


def detect_document_type(
    ir_or_report: Any,
    blocks: Optional[Sequence[Any]] = None,
) -> DocTypeDetection:
    """Heuristically classify document type without any LLM calls."""
    if isinstance(ir_or_report, Mapping):
        title = str(ir_or_report.get("title") or "")
        chapters = list(ir_or_report.get("chapters") or [])
        eq_count = int(ir_or_report.get("equation_count") or 0)
        tbl_count = int(ir_or_report.get("table_count") or 0)
        page_count = int(ir_or_report.get("page_count") or 0)
        sample_blocks = list(blocks or ())
    else:
        title = str(getattr(ir_or_report, "title", "") or "")
        chapters = list(getattr(ir_or_report, "chapters", []) or [])
        sample_blocks = list(blocks if blocks is not None else (getattr(ir_or_report, "blocks", []) or []))
        eq_count = int(getattr(ir_or_report, "equation_count", 0) or 0)
        if eq_count == 0 and sample_blocks:
            eq_count = sum(1 for b in sample_blocks if getattr(b, "block_type", "") == "equation")
        tbl_count = int(getattr(ir_or_report, "table_count", 0) or 0)
        if tbl_count == 0 and sample_blocks:
            tbl_count = sum(1 for b in sample_blocks if getattr(b, "block_type", "") == "table")
        page_count = int(getattr(ir_or_report, "page_count", 0) or 0)

    chapter_titles: list[str] = []
    for ch in chapters:
        t = ch.get("title") if isinstance(ch, Mapping) else getattr(ch, "title", "")
        if t:
            chapter_titles.append(str(t))

    heading_texts: list[str] = []
    code_count = 0
    citation_count = 0
    body_samples: list[str] = []
    for b in sample_blocks[:160]:
        bt = str(getattr(b, "block_type", "") or "").lower()
        st = str(getattr(b, "source_text", "") or "").strip()
        if not st:
            continue
        if bt == "heading":
            heading_texts.append(st)
        elif bt == "code":
            code_count += 1
        elif bt == "citation":
            citation_count += 1
        if len(body_samples) < 80:
            body_samples.append(st)

    combined_headings = "\n".join([title, *chapter_titles, *heading_texts]).lower()
    combined_sample = "\n".join([title, *chapter_titles, *body_samples[:60]])
    sample_lower = combined_sample.lower()

    scores: dict[str, float] = {k: 0.0 for k in TONE_PRESETS if k != "default"}
    signals: dict[str, list[str]] = {k: [] for k in scores}

    def add_score(dtype: str, pts: float, reason: str) -> None:
        scores[dtype] += pts
        signals[dtype].append(reason)

    # Academic/Research Paper signals
    if re.search(r"\b(?:abstract|introduction|related work|methodology|experiments?|conclusion|references|bibliography|acknowledg?ments?)\b", combined_headings):
        add_score("academic_paper", 0.35, "academic section headings")
    if re.search(r"\b(?:et al\.|arxiv|proceedings|theorem|lemma|abstract|doi:|preprint|university)\b", sample_lower):
        add_score("academic_paper", 0.25, "research paper vocabulary/citations")
    if citation_count >= 2:
        add_score("academic_paper", 0.20, f"{citation_count} citation blocks")
    if eq_count >= 5:
        add_score("academic_paper", 0.22, f"{eq_count} mathematical equations")

    # Textbook/Tutorial signals
    if re.search(r"\b(?:chapter\s+\d+|lesson\s+\d+|module\s+\d+|exercises?|practice problems?|summary|review|you need for|step[- ]by[- ]step|tutorial|guide for)\b", combined_headings):
        add_score("textbook_tutorial", 0.35, "pedagogical/chapter headings")
    if re.search(r"\b(?:let's|we will learn|exercise|homework|review|definition|intuition|for example)\b", sample_lower):
        add_score("textbook_tutorial", 0.22, "tutorial/self-study exposition markers")
    if len(chapters) >= 4 and eq_count >= 2:
        add_score("textbook_tutorial", 0.18, "multi-chapter instructional layout with equations")

    # Technical Manual signals
    if re.search(r"\b(?:installation|configuration|quickstart|command|cli|api|troubleshooting|reference manual|user guide|protocol|specification|usage|parameters)\b", combined_headings):
        add_score("technical_manual", 0.38, "technical/manual section headings")
    if code_count >= 2 or re.search(r"(?:--\w+|```\w*|\b(?:pip|npm|apt|docker|python3|curl|sudo|http://|https://)\b)", combined_sample):
        add_score("technical_manual", 0.32, "CLI/code/API instructions")
    if re.search(r"\b(?:prerequisite|step\s+\d+|warning:|note:|caution:|troubleshoot)\b", sample_lower):
        add_score("technical_manual", 0.15, "procedural callouts")

    # Legal Document signals
    if re.search(r"\b(?:agreement|contract|statute|terms of service|privacy policy|charter|treaty|resolution|decision|declaration|whereas|herein|hereinafter|article\s+[ivx\d]+)\b", sample_lower):
        add_score("legal_document", 0.45, "legal/treaty terminology")
    if re.search(r"\b(?:shall|hereby|pursuant to|notwithstanding|obligation|jurisdiction|liability|indemnif|termination)\b", sample_lower):
        add_score("legal_document", 0.38, "binding legal phrasing")

    # Business Report signals
    if re.search(r"\b(?:executive summary|quarterly|annual report|fiscal|revenue|profit|kpi|roi|stakeholder|market analysis|forecast|financial|ebitda|budget)\b", sample_lower):
        add_score("business_report", 0.42, "business/financial terminology")
    if tbl_count >= 3 and eq_count == 0 and code_count == 0:
        add_score("business_report", 0.18, f"{tbl_count} data tables without equations/code")

    # Fiction/Narrative signals
    quote_count = len(re.findall(r'[“"”][^"”\n]{4,}[”"]', combined_sample))
    if quote_count >= 3:
        add_score("fiction_narrative", 0.35, "dialogue quotation density")
    if re.search(
        r"\b(?:prologue|epilogue|novel|fiction|short story|chapter\s+(?:one|two|three))\b",
        combined_headings,
    ) or re.search(
        r"\b(?:whispered|walked|stared|looked back|remembered|smiled|laughed|darkness|morning|evening|once upon a time|protagonist|narrator)\b",
        sample_lower,
    ):
        add_score("fiction_narrative", 0.38, "literary narrative cues")

    # General Article signals
    if 1 <= page_count <= 12 and len(chapters) <= 2 and eq_count == 0 and code_count == 0:
        add_score("general_article", 0.30, "short-form non-technical structure")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_type, best_score = ranked[0] if ranked else ("default", 0.0)
    if best_score < 0.35:
        return DocTypeDetection(
            doc_type="default",
            confidence=round(min(0.5, best_score), 3),
            signals=tuple(signals.get(best_type, ())),
        )

    confidence = min(0.96, round(best_score, 3))
    return DocTypeDetection(
        doc_type=best_type,
        confidence=confidence,
        signals=tuple(signals[best_type]),
    )


def resolve_tone_profile(
    *,
    explicit_tone: Optional[str] = None,
    explicit_register: Optional[str] = None,
    explicit_doc_type: Optional[str] = None,
    detected: Optional[DocTypeDetection] = None,
    mixed_register: Optional[bool] = None,
) -> ToneProfile:
    """Resolve effective Burmese tone following strict MVP priority:

    1. Explicit user tone (`--tone` preset ID/alias or free-text custom tone)
    2. Non-default explicit `--register`
    3. Explicit `--doc-type`
    4. Auto-detected document type (when confidence >= 0.55)
    5. Built-in `default` (formal-neutral / self-study Burmese)
    """
    det_type = detected.doc_type if detected else "default"
    det_conf = detected.confidence if detected else 0.0
    det_sigs = detected.signals if detected else ()

    clean_tone = (explicit_tone or "").strip()
    clean_reg = (explicit_register or "").strip()
    clean_dtype = (explicit_doc_type or "").strip()

    if clean_tone:
        preset_key = normalize_preset_name(clean_tone)
        if preset_key is not None:
            preset = TONE_PRESETS[preset_key]
            mr = preset.mixed_register_default if mixed_register is None else bool(mixed_register)
            return ToneProfile(
                preset_id=preset.preset_id,
                display_name=preset.display_name,
                register=preset.register,
                source="explicit_preset",
                doc_type=det_type if det_type != "default" else preset.preset_id,
                doc_type_confidence=det_conf,
                mixed_register=mr,
                prompt_instructions=preset.prompt_instructions,
                detection_signals=det_sigs,
            )
        mr = False if mixed_register is None else bool(mixed_register)
        return ToneProfile(
            preset_id="custom",
            display_name=f"Custom ({clean_tone[:40]})",
            register=clean_tone,
            source="explicit_custom",
            doc_type=det_type,
            doc_type_confidence=det_conf,
            mixed_register=mr,
            prompt_instructions=(
                f"Target Burmese tone requested by user: {clean_tone}. "
                "Keep standard Unicode Burmese, exact technical/mathematical fidelity, and consistent terminology."
            ),
            detection_signals=det_sigs,
        )

    if clean_reg and clean_reg != DEFAULT_LEGACY_REGISTER:
        preset_key = normalize_preset_name(clean_reg)
        if preset_key is not None and preset_key != "default":
            preset = TONE_PRESETS[preset_key]
            mr = preset.mixed_register_default if mixed_register is None else bool(mixed_register)
            return ToneProfile(
                preset_id=preset.preset_id,
                display_name=preset.display_name,
                register=clean_reg,
                source="explicit_register",
                doc_type=det_type if det_type != "default" else preset.preset_id,
                doc_type_confidence=det_conf,
                mixed_register=mr,
                prompt_instructions=preset.prompt_instructions,
                detection_signals=det_sigs,
            )
        mr = False if mixed_register is None else bool(mixed_register)
        return ToneProfile(
            preset_id="custom_register",
            display_name="Custom Register",
            register=clean_reg,
            source="explicit_register",
            doc_type=det_type,
            doc_type_confidence=det_conf,
            mixed_register=mr,
            prompt_instructions=f"Target Burmese register: {clean_reg}.",
            detection_signals=det_sigs,
        )

    if clean_dtype:
        preset_key = normalize_preset_name(clean_dtype)
        if preset_key is not None:
            preset = TONE_PRESETS[preset_key]
            mr = preset.mixed_register_default if mixed_register is None else bool(mixed_register)
            return ToneProfile(
                preset_id=preset.preset_id,
                display_name=preset.display_name,
                register=preset.register,
                source="explicit_doc_type",
                doc_type=preset.preset_id,
                doc_type_confidence=1.0,
                mixed_register=mr,
                prompt_instructions=preset.prompt_instructions,
                detection_signals=("explicit doc-type override",),
            )

    if detected is not None and detected.confidence >= 0.55 and detected.doc_type in TONE_PRESETS and detected.doc_type != "default":
        preset = TONE_PRESETS[detected.doc_type]
        mr = preset.mixed_register_default if mixed_register is None else bool(mixed_register)
        return ToneProfile(
            preset_id=preset.preset_id,
            display_name=preset.display_name,
            register=preset.register,
            source="auto_detected",
            doc_type=detected.doc_type,
            doc_type_confidence=detected.confidence,
            mixed_register=mr,
            prompt_instructions=preset.prompt_instructions,
            detection_signals=detected.signals,
        )

    preset = TONE_PRESETS["default"]
    mr = preset.mixed_register_default if mixed_register is None else bool(mixed_register)
    return ToneProfile(
        preset_id=preset.preset_id,
        display_name=preset.display_name,
        register=preset.register,
        source="default",
        doc_type=det_type,
        doc_type_confidence=det_conf,
        mixed_register=mr,
        prompt_instructions=preset.prompt_instructions,
        detection_signals=det_sigs,
    )


def classify_block_sub_register(block: Any, tone_profile: Optional[ToneProfile]) -> Optional[str]:
    """Return `'formal_technical'` or `'body_accessible'` when mixed_register is active."""
    if tone_profile is None or not tone_profile.mixed_register:
        return None
    btype = (getattr(block, "block_type", "") or "").strip().lower()
    text = (getattr(block, "source_text", "") or "").strip()
    fmt = getattr(block, "formatting", None) or {}

    if btype in {"heading", "caption", "table", "footnote", "citation"}:
        return "formal_technical"
    if _FORMAL_SUBREG_PREFIX_RE.match(text):
        return "formal_technical"
    if _INLINE_OR_LATEX_MATH_RE.search(text) or bool(fmt.get("inline_math")):
        return "formal_technical"
    return "body_accessible"


def compute_tone_config_hash(
    register: str,
    model: Optional[str] = None,
    tone_profile: Optional[ToneProfile] = None,
) -> tuple[str, bool]:
    """Compute config SHA-256 and whether it matches the legacy v1/v2 default format.

    Preserves exact hash parity with v1.0/v1.1 caches when default or legacy register
    settings are used, while isolating cache keys when non-default tone presets,
    custom tones, or mixed-register mode are explicitly enabled.
    """
    clean_reg = (register or "").strip().lower()
    clean_model = (model or "").strip()

    use_legacy_shape = False
    if tone_profile is None:
        use_legacy_shape = True
    elif (
        tone_profile.source == "default"
        and not tone_profile.mixed_register
        and (tone_profile.register or "").strip() == DEFAULT_LEGACY_REGISTER
    ):
        use_legacy_shape = True
    elif tone_profile.source == "explicit_register" and not tone_profile.mixed_register:
        use_legacy_shape = True

    if use_legacy_shape:
        payload: dict[str, Any] = {
            "model": clean_model,
            "register": (tone_profile.register if tone_profile else register or "").strip().lower(),
        }
    else:
        assert tone_profile is not None
        payload = {
            "mixed_register": bool(tone_profile.mixed_register),
            "model": clean_model,
            "preset_id": tone_profile.preset_id,
            "register": (tone_profile.register or clean_reg).strip().lower(),
        }

    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), use_legacy_shape

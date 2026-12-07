"""Interactive Intake & Pre-Flight Clarification planner for Agy Document Translator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional

from engine.tone import (
    detect_document_type,
    list_tone_presets,
    resolve_tone_profile,
)

def get_default_output_dir() -> Path:
    """Return the cross-platform default translated output directory.

    Priority:
    1. ``MMXLATE_OUTPUT_DIR`` environment variable (expanded).
    2. Android / Termux shared storage (preserving legacy ``AgyTranslatedDoc``
       directory if it already exists, otherwise ``MMxlate``).
    3. Desktop (Linux / macOS / Windows): ``~/Documents/MMxlate``.
    """
    env_dir = os.environ.get("MMXLATE_OUTPUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    android_docs = Path("/storage/emulated/0/Documents")
    if os.environ.get("TERMUX_VERSION") or android_docs.exists():
        legacy = android_docs / "AgyTranslatedDoc"
        if legacy.exists():
            return legacy
        return android_docs / "MMxlate"
    return Path.home() / "Documents" / "MMxlate"


DEFAULT_OUTPUT_DIR = get_default_output_dir()


def _default_output_path(
    source_path: Optional[str],
    *,
    mode: str,
    chapter: Optional[str] = None,
    output_format: str = "pdf",
) -> str:
    stem = Path(source_path).stem if source_path else "translated_document"
    ext = ".md" if output_format == "md" else (".epub" if output_format == "epub" else ".pdf")
    if mode == "chapter" and chapter:
        safe_ch = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in chapter.strip()).strip("_") or "chapter"
        return str(DEFAULT_OUTPUT_DIR / f"{stem}_{safe_ch}_mm{ext}")
    return str(DEFAULT_OUTPUT_DIR / f"{stem}_mm{ext}")


def build_intake_plan(
    *,
    source_path: Optional[str] = None,
    inspection_report: Optional[Mapping[str, Any]] = None,
    ir: Any = None,
    output_path: Optional[str] = None,
    output_format: Optional[str] = None,
    mode: Optional[str] = None,
    chapter: Optional[str] = None,
    chapter_resolution: Optional[Mapping[str, Any]] = None,
    explicit_tone: Optional[str] = None,
    explicit_register: Optional[str] = None,
    explicit_doc_type: Optional[str] = None,
    mixed_register: Optional[bool] = None,
    notes_mode: str = "appendix",
) -> dict[str, Any]:
    """Inspect request completeness & ambiguity and return a grouped intake plan."""
    report = dict(inspection_report or {})
    src = source_path or str(report.get("source_path") or (getattr(ir, "source_path", "") if ir else "") or "")
    chapters = list(report.get("chapters") or (getattr(ir, "chapters", []) if ir else []) or [])
    chapter_count = len(chapters)

    detected = detect_document_type(ir if ir is not None else report)
    tone_profile = resolve_tone_profile(
        explicit_tone=explicit_tone,
        explicit_register=explicit_register,
        explicit_doc_type=explicit_doc_type,
        detected=detected,
        mixed_register=mixed_register,
    )

    clean_fmt = (output_format or "").strip().lower() or "pdf"
    effective_mode = (mode or ("chapter" if chapter else "full-book")).strip().lower()
    proposed_output = output_path or _default_output_path(
        src,
        mode=effective_mode,
        chapter=chapter,
        output_format=clean_fmt,
    )

    clarifications: list[dict[str, Any]] = []

    # 1. Missing output format or output path
    if not output_path or not output_format:
        clarifications.append(
            {
                "id": "output_target",
                "reason": "missing_output_path_or_format" if not output_path else "confirm_output_format",
                "question": (
                    f"Where should the translated Burmese output be saved (and confirm format `{clean_fmt.upper()}`)? "
                    f"Proposed default: `{proposed_output}`."
                ),
                "proposed_default": {
                    "output_format": clean_fmt,
                    "output_path": proposed_output,
                },
            }
        )

    # 2. Auto tone confirmation when user did not explicitly specify --tone / --register / --doc-type
    if tone_profile.source in {"auto_detected", "default"}:
        clarifications.append(
            {
                "id": "tone_confirmation",
                "reason": "auto_selected_tone_needs_confirmation",
                "question": (
                    f"Auto-detected document type: `{detected.doc_type}` "
                    f"(confidence={detected.confidence:.2f}; signals={list(detected.signals) or ['none']}). "
                    f"Default tone selected: `{tone_profile.preset_id}` ({tone_profile.display_name}, "
                    f"mixed_register={tone_profile.mixed_register}). Would you like to keep this tone or choose another?"
                ),
                "proposed_default": {
                    "doc_type": detected.doc_type,
                    "tone": tone_profile.preset_id,
                    "register": tone_profile.register,
                    "mixed_register": tone_profile.mixed_register,
                },
                "choices": list_tone_presets(),
            }
        )

    # 3. Chapter scope ambiguity check
    if chapter and chapter_resolution and chapter_resolution.get("status") != "matched":
        cands = chapter_resolution.get("candidates") or chapter_resolution.get("available") or []
        clarifications.append(
            {
                "id": "chapter_selector",
                "reason": f"chapter_{chapter_resolution.get('status', 'invalid')}",
                "question": f"Chapter selector `{chapter}` did not uniquely match a chapter. Please pick a specific chapter:",
                "candidates": cands,
            }
        )
    elif chapter_count > 1 and mode is None and not chapter:
        ch_preview = [
            {
                "chapter_id": ch.get("chapter_id") if isinstance(ch, Mapping) else getattr(ch, "chapter_id", ""),
                "title": ch.get("title") if isinstance(ch, Mapping) else getattr(ch, "title", ""),
                "start_page": ch.get("start_page") if isinstance(ch, Mapping) else getattr(ch, "start_page", None),
                "end_page": ch.get("end_page") if isinstance(ch, Mapping) else getattr(ch, "end_page", None),
            }
            for ch in chapters[:15]
        ]
        clarifications.append(
            {
                "id": "chapter_scope",
                "reason": "multi_chapter_scope_unspecified",
                "question": (
                    f"This document has {chapter_count} chapters. Do you want to translate the Full Book (`full-book`) "
                    "or a specific Chapter (`--mode chapter --chapter <selector>`)?"
                ),
                "proposed_default": {"mode": "full-book", "chapters_total": chapter_count},
                "chapters": ch_preview,
            }
        )

    return {
        "ready": len(clarifications) == 0,
        "source_path": src,
        "source_format": report.get("source_format") or (getattr(ir, "source_format", None) if ir else None),
        "title": report.get("title") or (getattr(ir, "title", None) if ir else None),
        "chapters_total": chapter_count,
        "detected_document_type": detected.to_dict(),
        "resolved_tone": tone_profile.to_dict(),
        "proposed_defaults": {
            "mode": effective_mode,
            "chapter": chapter,
            "output_format": clean_fmt,
            "output_path": proposed_output,
            "notes_mode": notes_mode,
        },
        "clarifications": clarifications,
    }


def format_intake_prompt(plan: Mapping[str, Any]) -> str:
    """Format a concise, grouped clarification prompt from `build_intake_plan()`."""
    lines = [
        "=" * 68,
        f"Pre-Flight Intake Plan: {plan.get('title') or plan.get('source_path') or 'Document'}",
        "=" * 68,
        f"Ready without prompts: {'Yes' if plan.get('ready') else 'No'}",
    ]
    det = plan.get("detected_document_type") or {}
    tone = plan.get("resolved_tone") or {}
    defaults = plan.get("proposed_defaults") or {}
    lines.append(f"Detected doc type:     {det.get('doc_type', 'default')} (conf={det.get('confidence', 0.0):.2f})")
    lines.append(
        f"Selected tone:         {tone.get('preset_id', 'default')} "
        f"[source={tone.get('source', 'default')}, mixed_register={tone.get('mixed_register')}]"
    )
    lines.append(f"Default output:        {defaults.get('output_path')} ({defaults.get('output_format', 'pdf')}, notes={defaults.get('notes_mode', 'appendix')})")

    clarifications = list(plan.get("clarifications") or [])
    if clarifications:
        lines.append("\nGrouped Questions Before Starting:")
        for idx, q in enumerate(clarifications, start=1):
            lines.append(f"  {idx}. {q.get('question')}")
    return "\n".join(lines)

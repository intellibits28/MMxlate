"""Source- and content-SHA-256 guarded override registry for Hybrid Layout PoC."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from exporters.override_registry import (
    MATRIX_CALCULUS_SOURCE_SHA256,
    VerifiedOverrideEntry,
    is_valid_sha256,
    normalize_math_preserving_text,
)
from processors.hybrid_layout_poc.ir import LayoutPolicy


HYBRID_OVERRIDE_SCHEMA_VERSION = "hybrid_override_1.0"
_VALID_TARGET_ROLES = frozenset({"display_math", "inline_math", "table_block", "block_markup"})


def compute_hybrid_content_hash(
    *,
    kind: str,
    block_id: str,
    source_page: int | None,
    source_text: str,
    math_mode: str = "",
    math_typst: str = "",
    token: str | None = None,
    fallback_text: str = "",
    inline_typst: str = "",
    use_image: bool = False,
) -> str:
    """Compute canonical math-preserving SHA-256 over block or inline-element identity."""
    if kind == "inline_math":
        payload = {
            "schema": "inline_math_identity_v1",
            "block_id": str(block_id or ""),
            "source_page": int(source_page) if source_page is not None else None,
            "token": str(token or ""),
            "fallback_text": normalize_math_preserving_text(fallback_text),
            "typst": normalize_math_preserving_text(inline_typst),
            "use_image": bool(use_image),
        }
    else:
        payload = {
            "schema": "block_identity_v1",
            "block_type": str(kind or "").strip().lower(),
            "source_page": int(source_page) if source_page is not None else None,
            "source_text": normalize_math_preserving_text(source_text),
            "math_mode": str(math_mode or "").strip().lower(),
            "math_typst": normalize_math_preserving_text(math_typst),
        }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class HybridOverrideEntry:
    """Versioned, source- and content-hash guarded block or element override."""

    override_id: str
    schema_version: str
    role: str  # "display_math" | "inline_math" | "table_block" | "block_markup"
    source_sha256: str
    block_id: str
    content_sha256: str
    replacement: str
    policy: LayoutPolicy = LayoutPolicy.NATIVE_TYPST_VERIFIED
    element_id: str | None = None  # non-None makes it an innermost element override
    token: str | None = None
    source_page: int | None = None
    block_type: str | None = None
    verified_against: str = ""


@dataclass(frozen=True)
class HybridOverrideDecision:
    """Diagnostic record explaining acceptance, rejection, or skipping of an override."""

    override_id: str | None
    role: str
    block_id: str
    element_id: str | None
    token: str | None
    status: str  # "accepted" | "rejected" | "skipped" | "no_match"
    reason: str
    source_page: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "override_id": self.override_id,
            "role": self.role,
            "block_id": self.block_id,
            "element_id": self.element_id,
            "token": self.token,
            "status": self.status,
            "reason": self.reason,
            "source_page": self.source_page,
            "details": dict(self.details),
        }


def _strip_outer_typst_math(expr: str) -> str:
    s = (expr or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1].strip()
    return s


class HybridOverrideRegistry:
    """Strict source- and content-SHA-256 verified override registry with innermost-wins resolution."""

    def __init__(self, entries: Iterable[HybridOverrideEntry] = ()) -> None:
        self._entries: tuple[HybridOverrideEntry, ...] = tuple(
            sorted(
                entries,
                key=lambda e: (e.block_id, e.element_id or "", e.token or "", e.override_id),
            )
        )
        self._by_key: dict[tuple[str, str | None, str | None], list[HybridOverrideEntry]] = {}
        for entry in self._entries:
            self._by_key.setdefault((entry.block_id, entry.element_id, entry.token), []).append(entry)

    @property
    def entries(self) -> tuple[HybridOverrideEntry, ...]:
        return self._entries

    @staticmethod
    def _validate_metadata(entry: HybridOverrideEntry) -> str | None:
        if entry.schema_version != HYBRID_OVERRIDE_SCHEMA_VERSION:
            return "invalid_schema_version"
        if entry.role not in _VALID_TARGET_ROLES:
            return "invalid_override_role"
        if not is_valid_sha256(entry.source_sha256):
            return "missing_or_invalid_source_sha256"
        if not is_valid_sha256(entry.content_sha256):
            return "missing_or_invalid_content_sha256"
        if entry.role == "inline_math" and not (entry.token or "").strip():
            return "missing_inline_token"
        if not (entry.replacement or "").strip():
            return "empty_replacement"
        return None

    def resolve(
        self,
        *,
        role: str,
        block_id: str,
        source_sha256: str | None,
        content_sha256: str | None,
        source_page: int | None = None,
        element_id: str | None = None,
        token: str | None = None,
    ) -> tuple[HybridOverrideEntry | None, HybridOverrideDecision]:
        """Resolve innermost matching override (element_id -> block_id) with strict SHA-256 guards."""
        candidates: list[HybridOverrideEntry] = []
        if element_id is not None:
            candidates.extend(self._by_key.get((block_id, element_id, token), ()))
        if not candidates and token is not None:
            candidates.extend(self._by_key.get((block_id, None, token), ()))
        if not candidates and element_id is None and token is None:
            candidates.extend(self._by_key.get((block_id, None, None), ()))

        filtered = [c for c in candidates if c.role == role]
        if not filtered:
            return None, HybridOverrideDecision(
                override_id=None,
                role=role,
                block_id=block_id,
                element_id=element_id,
                token=token,
                status="no_match",
                reason="no_registered_override",
                source_page=source_page,
            )

        if not is_valid_sha256(source_sha256):
            first = filtered[0]
            return None, HybridOverrideDecision(
                override_id=first.override_id,
                role=role,
                block_id=block_id,
                element_id=element_id,
                token=token,
                status="skipped",
                reason="missing_document_source_sha256",
                source_page=source_page,
            )

        if not is_valid_sha256(content_sha256):
            first = filtered[0]
            return None, HybridOverrideDecision(
                override_id=first.override_id,
                role=role,
                block_id=block_id,
                element_id=element_id,
                token=token,
                status="skipped",
                reason="missing_content_sha256",
                source_page=source_page,
            )

        last_rejection: HybridOverrideDecision | None = None
        for entry in filtered:
            meta_err = self._validate_metadata(entry)
            if meta_err is not None:
                last_rejection = HybridOverrideDecision(
                    override_id=entry.override_id,
                    role=role,
                    block_id=block_id,
                    element_id=element_id,
                    token=token,
                    status="rejected",
                    reason=meta_err,
                    source_page=source_page,
                )
                continue
            if entry.source_sha256.lower() != source_sha256.strip().lower():
                last_rejection = HybridOverrideDecision(
                    override_id=entry.override_id,
                    role=role,
                    block_id=block_id,
                    element_id=element_id,
                    token=token,
                    status="rejected",
                    reason="source_sha256_mismatch",
                    source_page=source_page,
                    details={
                        "expected_source_sha256": entry.source_sha256,
                        "actual_source_sha256": source_sha256,
                    },
                )
                continue
            if entry.content_sha256.lower() != content_sha256.strip().lower():
                last_rejection = HybridOverrideDecision(
                    override_id=entry.override_id,
                    role=role,
                    block_id=block_id,
                    element_id=element_id,
                    token=token,
                    status="rejected",
                    reason="content_sha256_mismatch",
                    source_page=source_page,
                    details={
                        "expected_content_sha256": entry.content_sha256,
                        "actual_content_sha256": content_sha256,
                    },
                )
                continue
            return entry, HybridOverrideDecision(
                override_id=entry.override_id,
                role=role,
                block_id=block_id,
                element_id=element_id,
                token=token,
                status="accepted",
                reason="verified_source_and_content_sha256",
                source_page=source_page,
                details={
                    "verified_against": entry.verified_against,
                    "scope": "element" if entry.element_id else "block",
                },
            )

        assert last_rejection is not None
        return None, last_rejection


def build_matrix_calculus_hybrid_registry(*, v3_only: bool = True) -> HybridOverrideRegistry:
    """Read-only bridge importing verified Matrix Calculus overrides without modifying production registry."""
    from exporters.pdf_exporter import DEFAULT_VERIFIED_OVERRIDE_REGISTRY

    entries: list[HybridOverrideEntry] = []
    for src_entry in DEFAULT_VERIFIED_OVERRIDE_REGISTRY.entries:
        if v3_only and not src_entry.override_id.startswith("mc_v3:"):
            continue
        if src_entry.kind not in _VALID_TARGET_ROLES:
            continue
        policy = (
            LayoutPolicy.PRESERVE_TABLE_STRUCTURE
            if src_entry.kind == "table_block"
            else LayoutPolicy.NATIVE_TYPST_VERIFIED
        )
        rep = (
            _strip_outer_typst_math(src_entry.replacement)
            if src_entry.kind in ("display_math", "inline_math")
            else src_entry.replacement
        )
        entries.append(
            HybridOverrideEntry(
                override_id=src_entry.override_id,
                schema_version=HYBRID_OVERRIDE_SCHEMA_VERSION,
                role=src_entry.kind,
                source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
                block_id=src_entry.block_id,
                content_sha256=src_entry.block_content_sha256,
                replacement=rep,
                policy=policy,
                element_id=None,
                token=src_entry.token,
                source_page=src_entry.source_page,
                block_type=src_entry.block_type,
                verified_against=src_entry.verified_against,
            )
        )
    return HybridOverrideRegistry(entries)

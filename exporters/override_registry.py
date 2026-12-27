"""Source-guarded verified override registry with SHA-256 source & block identity verification."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from engine.ir import ContentBlock


OVERRIDE_REGISTRY_SCHEMA_VERSION = "1.0"
MATRIX_CALCULUS_SOURCE_SHA256 = (
    "5ec0f6fc76751527bbcf9ec076a82a490ad2f6fde05f2c140b181386bbeffbd8"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_V2_DOC_IDS: tuple[str, ...] = (
    "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v2",
    "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc",
)
_V3_DOC_IDS: tuple[str, ...] = (
    "the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3",
)


class OverrideKind(str, Enum):
    INLINE_MATH = "inline_math"
    DISPLAY_MATH = "display_math"
    TABLE_BLOCK = "table_block"
    BLOCK_MARKUP = "block_markup"
    MERGED_INTO_TABLE = "merged_into_table"


_VALID_OVERRIDE_KINDS = frozenset(k.value for k in OverrideKind)


def is_valid_sha256(value: str | None) -> bool:
    """Return True if value is a 64-character hexadecimal SHA-256 digest."""
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value.strip()))


def normalize_math_preserving_text(text: str | None) -> str:
    """Normalize line endings and horizontal whitespace while preserving math distinctions.

    Uses Unicode NFC (never NFKC) so superscripts/subscripts, bold mathematical
    alphanumeric symbols, signs (`-`/`−`), operators (`≠`/`∘`/`⊗`/`⊘`),
    fractions, delimiters, and case distinctions remain strictly distinct.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def compute_block_identity_hash(block: ContentBlock) -> str:
    """Compute canonical SHA-256 identity hash over a ContentBlock's source & math content."""
    fmt = block.formatting if isinstance(block.formatting, dict) else {}
    payload = {
        "schema": "block_identity_v1",
        "block_type": str(block.block_type or "").strip().lower(),
        "source_page": int(block.source_page) if block.source_page is not None else None,
        "source_text": normalize_math_preserving_text(block.source_text or ""),
        "math_mode": str(fmt.get("math_mode") or "").strip().lower(),
        "math_typst": normalize_math_preserving_text(str(fmt.get("math_typst") or "")),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_inline_math_identity_hash(block: ContentBlock, entry: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 identity hash over an inline_math token entry within its host block."""
    payload = {
        "schema": "inline_math_identity_v1",
        "block_id": str(block.block_id or ""),
        "source_page": int(block.source_page) if block.source_page is not None else None,
        "token": str(entry.get("token") or ""),
        "fallback_text": normalize_math_preserving_text(str(entry.get("fallback_text") or "")),
        "typst": normalize_math_preserving_text(str(entry.get("typst") or "")),
        "use_image": bool(entry.get("use_image", False)),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class VerifiedOverrideEntry:
    """Versioned, source- and block-hash-guarded verified mathematical override."""

    override_id: str
    schema_version: str
    kind: str
    source_sha256: str
    block_id: str
    block_content_sha256: str
    replacement: str
    doc_ids: tuple[str, ...] = ()
    token: str | None = None
    block_type: str | None = None
    source_page: int | None = None
    target_table_block_id: str | None = None
    verified_against: str = ""


@dataclass
class OverrideDecision:
    """Diagnostic audit record describing acceptance, rejection, or skipping of an override."""

    override_id: str | None
    kind: str
    block_id: str
    token: str | None
    status: str  # "accepted" | "rejected" | "skipped"
    reason: str
    source_page: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "override_id": self.override_id,
            "kind": self.kind,
            "block_id": self.block_id,
            "token": self.token,
            "status": self.status,
            "reason": self.reason,
            "source_page": self.source_page,
            "details": dict(self.details),
        }


@dataclass
class ResolvedOverrides:
    """Resolved verified overrides partitioned by rendering role alongside diagnostic decisions."""

    inline_math_by_block: dict[str, dict[str, str]] = field(default_factory=dict)
    display_math: dict[str, str] = field(default_factory=dict)
    table_blocks: dict[str, str] = field(default_factory=dict)
    block_markup: dict[str, str] = field(default_factory=dict)
    merged_into_table: dict[str, str] = field(default_factory=dict)
    decisions: list[OverrideDecision] = field(default_factory=list)


class VerifiedOverrideRegistry:
    """Registry that verifies source PDF SHA-256 and block/inline identity before applying overrides."""

    def __init__(self, entries: Iterable[VerifiedOverrideEntry] = ()) -> None:
        self._entries: tuple[VerifiedOverrideEntry, ...] = tuple(
            sorted(
                entries,
                key=lambda e: (e.block_id, e.kind, e.token or "", e.override_id),
            )
        )
        self._block_entries: dict[str, list[VerifiedOverrideEntry]] = {}
        self._inline_entries: dict[tuple[str, str], list[VerifiedOverrideEntry]] = {}
        self._known_doc_ids: set[str] = set()
        for entry in self._entries:
            self._known_doc_ids.update(d for d in entry.doc_ids if d)
            if entry.kind == OverrideKind.INLINE_MATH.value:
                self._inline_entries.setdefault((entry.block_id, entry.token or ""), []).append(entry)
            else:
                self._block_entries.setdefault(entry.block_id, []).append(entry)

    @property
    def entries(self) -> tuple[VerifiedOverrideEntry, ...]:
        return self._entries

    def _validate_entry_metadata(self, entry: VerifiedOverrideEntry) -> str | None:
        if entry.schema_version != OVERRIDE_REGISTRY_SCHEMA_VERSION:
            return "malformed_override_metadata"
        if entry.kind not in _VALID_OVERRIDE_KINDS:
            return "malformed_override_metadata"
        if not is_valid_sha256(entry.source_sha256):
            return "malformed_override_metadata"
        if not (entry.block_content_sha256 or "").strip():
            return "missing_block_content_hash"
        if not is_valid_sha256(entry.block_content_sha256):
            return "malformed_override_metadata"
        if entry.kind == OverrideKind.INLINE_MATH.value and not (entry.token or "").strip():
            return "malformed_override_metadata"
        if entry.kind == OverrideKind.MERGED_INTO_TABLE.value and not (entry.target_table_block_id or "").strip():
            return "malformed_override_metadata"
        return None

    def _evaluate_candidate(
        self,
        entry: VerifiedOverrideEntry,
        block: ContentBlock,
        *,
        source_sha256: str | None,
        duplicate_block_id: bool,
        actual_hash: str,
    ) -> OverrideDecision:
        if duplicate_block_id:
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="duplicate_block_id_ambiguous",
                source_page=block.source_page,
            )

        src_clean = (source_sha256 or "").strip().lower()
        if not src_clean:
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="missing_source_sha256",
                source_page=block.source_page,
            )
        if not is_valid_sha256(src_clean):
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="malformed_source_sha256",
                source_page=block.source_page,
                details={"source_sha256": source_sha256},
            )

        meta_err = self._validate_entry_metadata(entry)
        if meta_err is not None:
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason=meta_err,
                source_page=block.source_page,
            )

        if src_clean != entry.source_sha256.strip().lower():
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="source_sha256_mismatch",
                source_page=block.source_page,
                details={
                    "expected_source_sha256": entry.source_sha256.lower(),
                    "actual_source_sha256": src_clean,
                },
            )

        if entry.block_type is not None and str(block.block_type or "").strip().lower() != entry.block_type.lower():
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="block_type_mismatch",
                source_page=block.source_page,
                details={"expected_block_type": entry.block_type, "actual_block_type": block.block_type},
            )

        if entry.source_page is not None and block.source_page != entry.source_page:
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="source_page_mismatch",
                source_page=block.source_page,
                details={"expected_source_page": entry.source_page, "actual_source_page": block.source_page},
            )

        if actual_hash != entry.block_content_sha256.strip().lower():
            return OverrideDecision(
                override_id=entry.override_id,
                kind=entry.kind,
                block_id=block.block_id,
                token=entry.token,
                status="rejected",
                reason="block_content_hash_mismatch",
                source_page=block.source_page,
                details={
                    "expected_block_hash": entry.block_content_sha256.lower(),
                    "actual_block_hash": actual_hash,
                },
            )

        return OverrideDecision(
            override_id=entry.override_id,
            kind=entry.kind,
            block_id=block.block_id,
            token=entry.token,
            status="accepted",
            reason="matched_source_and_block_hash",
            source_page=block.source_page,
            details={"block_content_sha256": actual_hash, "schema_version": entry.schema_version},
        )

    def _scope_candidates(
        self,
        candidates: list[VerifiedOverrideEntry],
        doc_id: str | None,
    ) -> tuple[list[VerifiedOverrideEntry], list[VerifiedOverrideEntry]]:
        if doc_id:
            scoped = [c for c in candidates if doc_id in c.doc_ids]
            if scoped:
                return scoped, []
            if doc_id in self._known_doc_ids:
                # Known different revision (e.g. v2 vs v3 of the same book): skip cross-revision entries cleanly
                return [], candidates
        return candidates, []

    def resolve_for_blocks(
        self,
        blocks: Sequence[ContentBlock],
        *,
        doc_id: str | None = None,
        source_sha256: str | None = None,
        all_block_ids: Sequence[str] | None = None,
    ) -> ResolvedOverrides:
        """Resolve verified overrides for blocks only when source and content identities match."""
        resolved = ResolvedOverrides()
        if not blocks or not self._entries:
            return resolved

        id_source = all_block_ids if all_block_ids is not None else [b.block_id for b in blocks]
        id_counts: dict[str, int] = {}
        for bid in id_source:
            id_counts[bid] = id_counts.get(bid, 0) + 1

        pending_merges: list[tuple[VerifiedOverrideEntry, OverrideDecision]] = []

        for block in sorted(blocks, key=lambda b: (b.order_index, b.block_id)):
            is_dup_block = id_counts.get(block.block_id, 0) > 1

            # 1. Block-level override evaluation
            raw_blk_candidates = self._block_entries.get(block.block_id, [])
            if raw_blk_candidates:
                blk_candidates, skipped_blk = self._scope_candidates(raw_blk_candidates, doc_id)
                for sk_e in skipped_blk:
                    resolved.decisions.append(
                        OverrideDecision(
                            override_id=sk_e.override_id,
                            kind=sk_e.kind,
                            block_id=block.block_id,
                            token=None,
                            status="skipped",
                            reason="other_document_revision",
                            source_page=block.source_page,
                        )
                    )
                if blk_candidates:
                    actual_blk_hash = compute_block_identity_hash(block)
                    decisions_here: list[tuple[VerifiedOverrideEntry, OverrideDecision]] = []
                    for entry in blk_candidates:
                        dec = self._evaluate_candidate(
                            entry,
                            block,
                            source_sha256=source_sha256,
                            duplicate_block_id=is_dup_block,
                            actual_hash=actual_blk_hash,
                        )
                        decisions_here.append((entry, dec))

                    accepted_here = [(e, d) for e, d in decisions_here if d.status == "accepted"]
                    if len(accepted_here) > 1:
                        for e, _ in accepted_here:
                            resolved.decisions.append(
                                OverrideDecision(
                                    override_id=e.override_id,
                                    kind=e.kind,
                                    block_id=block.block_id,
                                    token=None,
                                    status="rejected",
                                    reason="duplicate_override_match_ambiguous",
                                    source_page=block.source_page,
                                )
                            )
                        for _, d in decisions_here:
                            if d.status != "accepted":
                                resolved.decisions.append(d)
                    elif len(accepted_here) == 1:
                        win_entry, win_dec = accepted_here[0]
                        for _, d in decisions_here:
                            resolved.decisions.append(d)
                        if win_entry.kind == OverrideKind.DISPLAY_MATH.value:
                            resolved.display_math[block.block_id] = win_entry.replacement
                        elif win_entry.kind == OverrideKind.TABLE_BLOCK.value:
                            resolved.table_blocks[block.block_id] = win_entry.replacement
                        elif win_entry.kind == OverrideKind.BLOCK_MARKUP.value:
                            resolved.block_markup[block.block_id] = win_entry.replacement
                        elif win_entry.kind == OverrideKind.MERGED_INTO_TABLE.value:
                            pending_merges.append((win_entry, win_dec))
                    else:
                        for _, d in decisions_here:
                            resolved.decisions.append(d)

            # 2. Inline-math override evaluation
            fmt = block.formatting if isinstance(block.formatting, dict) else {}
            inline_list = fmt.get("inline_math")
            if isinstance(inline_list, list):
                for im in inline_list:
                    if not isinstance(im, dict) or not im.get("token"):
                        continue
                    tok = str(im["token"])
                    raw_im_candidates = self._inline_entries.get((block.block_id, tok), [])
                    if not raw_im_candidates:
                        continue
                    im_candidates, skipped_im = self._scope_candidates(raw_im_candidates, doc_id)
                    for sk_e in skipped_im:
                        resolved.decisions.append(
                            OverrideDecision(
                                override_id=sk_e.override_id,
                                kind=sk_e.kind,
                                block_id=block.block_id,
                                token=tok,
                                status="skipped",
                                reason="other_document_revision",
                                source_page=block.source_page,
                            )
                        )
                    if not im_candidates:
                        continue
                    actual_im_hash = compute_inline_math_identity_hash(block, im)
                    im_evals: list[tuple[VerifiedOverrideEntry, OverrideDecision]] = []
                    for entry in im_candidates:
                        dec = self._evaluate_candidate(
                            entry,
                            block,
                            source_sha256=source_sha256,
                            duplicate_block_id=is_dup_block,
                            actual_hash=actual_im_hash,
                        )
                        im_evals.append((entry, dec))

                    im_accepted = [(e, d) for e, d in im_evals if d.status == "accepted"]
                    if len(im_accepted) > 1:
                        for e, _ in im_accepted:
                            resolved.decisions.append(
                                OverrideDecision(
                                    override_id=e.override_id,
                                    kind=e.kind,
                                    block_id=block.block_id,
                                    token=tok,
                                    status="rejected",
                                    reason="duplicate_override_match_ambiguous",
                                    source_page=block.source_page,
                                )
                            )
                        for _, d in im_evals:
                            if d.status != "accepted":
                                resolved.decisions.append(d)
                    elif len(im_accepted) == 1:
                        win_e, _ = im_accepted[0]
                        for _, d in im_evals:
                            resolved.decisions.append(d)
                        resolved.inline_math_by_block.setdefault(block.block_id, {})[tok] = win_e.replacement
                    else:
                        for _, d in im_evals:
                            resolved.decisions.append(d)

        # Enforce parent-table dependency for MERGED_INTO_TABLE fragments
        for m_entry, m_dec in pending_merges:
            parent_bid = str(m_entry.target_table_block_id or "")
            if parent_bid in resolved.table_blocks:
                resolved.merged_into_table[m_entry.block_id] = parent_bid
            else:
                # Replace accepted decision with rejected dependency decision
                for idx, prev_d in enumerate(resolved.decisions):
                    if prev_d is m_dec:
                        resolved.decisions[idx] = OverrideDecision(
                            override_id=m_entry.override_id,
                            kind=m_entry.kind,
                            block_id=m_entry.block_id,
                            token=None,
                            status="rejected",
                            reason="parent_table_override_not_accepted",
                            source_page=m_dec.source_page,
                            details={"target_table_block_id": parent_bid},
                        )
                        break

        return resolved


# Canonical block-identity SHA-256 hashes verified against Matrix Calculus v2/v3 DBs
_V2_BLOCK_SPECS: tuple[tuple[str, str, str, int, str, str | None], ...] = (
    # (kind, block_id, block_type, source_page, block_content_sha256, target_table_block_id)
    ("display_math", "blk_0372", "equation", 29, "0177770c769edaaab50e6ac1b66202525f134931789118ba8808bb8276289b14", None),
    ("display_math", "blk_0379", "equation", 30, "7ae1b7feeaef68adec56e493ff721375872734fd671ec2ff1b2278d7993b1cf2", None),
    ("display_math", "blk_0381", "equation", 30, "abc0f4f521b8f62c43d5171be61a44422b8e1fe5d8cbab98ca8da91e71460e8b", None),
    ("table_block", "blk_0040", "paragraph", 5, "a58631b2f947195e1d9cb30113385a088ba86f8acb904f76cf3392f5bf85f2a3", None),
    ("table_block", "blk_0080", "paragraph", 8, "ba547209110cc7bbe1d69060a59d720ba34ee22036c4ddac93147fdb8bda6d79", None),
    ("table_block", "blk_0122", "equation", 11, "b0f6501b4f542f272217dfa18d247330d4a0bb2aecdc3c88033dd75673debc48", None),
    ("table_block", "blk_0383", "equation", 30, "318d6aefe3c6891d76191d8b26dbe0a07799d337a55fea68d68419fcc4b6ea3d", None),
    ("table_block", "blk_0399", "paragraph", 31, "bbbd3c32948af36b891e4e085d851276019b30ea9d505c584398de64978553f4", None),
    ("block_markup", "blk_0091", "equation", 8, "332d8970e5ac44dd4e9b2246fcff0f38a7cc411f7781203b441b79ce8d170a74", None),
    ("merged_into_table", "blk_0041", "equation", 5, "17508ea881120441b151e4a8957584b7ff3aacced94c79ebca3557697a7e0edb", "blk_0040"),
    ("merged_into_table", "blk_0042", "equation", 5, "89988d5746d353ce79f4b8df502f138104514c6ce73b563da31373d7e7bdef7a", "blk_0040"),
    ("merged_into_table", "blk_0081", "equation", 8, "1e9cfd2e8d4759d908791c311c9841d5a2abd3e4d4f83d5c624e713d4872119c", "blk_0080"),
    ("merged_into_table", "blk_0082", "paragraph", 8, "ba547209110cc7bbe1d69060a59d720ba34ee22036c4ddac93147fdb8bda6d79", "blk_0080"),
    ("merged_into_table", "blk_0083", "equation", 8, "f26fcaf209a9308d5772003cedf7aaf1ac31cb705b56a99a98c4dcb6c159a13a", "blk_0080"),
    ("merged_into_table", "blk_0084", "paragraph", 8, "f1f968bb50b759fe54cb9065def078fb2bf2987d37b6e2618206372772281b94", "blk_0080"),
    ("merged_into_table", "blk_0085", "equation", 8, "f26fcaf209a9308d5772003cedf7aaf1ac31cb705b56a99a98c4dcb6c159a13a", "blk_0080"),
    ("merged_into_table", "blk_0086", "paragraph", 8, "f1f968bb50b759fe54cb9065def078fb2bf2987d37b6e2618206372772281b94", "blk_0080"),
    ("merged_into_table", "blk_0087", "paragraph", 8, "81403bfd8e5d174bf6f717242e4b90243fe6e2b087358388aee4007c71e5351a", "blk_0080"),
    ("merged_into_table", "blk_0088", "equation", 8, "03a6b85713115b8d3df08319b31790e56855527c06a36fdeb0d4016fe3f53592", "blk_0080"),
    ("merged_into_table", "blk_0089", "equation", 8, "03a6b85713115b8d3df08319b31790e56855527c06a36fdeb0d4016fe3f53592", "blk_0080"),
    ("merged_into_table", "blk_0123", "equation", 11, "f752685683f3d2f914f65503eb0c32b942d79684b9968f969c53fb948fe5c445", "blk_0122"),
)

_V2_IMATH_SPECS: tuple[tuple[str, str, int, str], ...] = (
    # (block_id, token, source_page, block_content_sha256)
    ("blk_0219", "[[IMATH_236]]", 19, "a46b465f156c9b169e27a4ef93aca0dbfd0b2320c7fcf5d601365da757575135"),
    ("blk_0227", "[[IMATH_243]]", 19, "14cd121f4fd35bc2b7796cbb7843c2a9476daaa800e098800284bec70fd46a17"),
    ("blk_0288", "[[IMATH_301]]", 23, "e1c53b32a913d11c0be3d3cfddf077a6c506f9b608a9eebd997dd4c8a23ee907"),
    ("blk_0395", "[[IMATH_354]]", 31, "8b1f8d9e0cdfb2218b5817338849338c9324e76a1713da128472a90b5f55e525"),
    ("blk_0399", "[[IMATH_356]]", 31, "59ea6d765d880a8236c18177a9259861c2364079e6e1e8d5e682b81bb6d439f3"),
    ("blk_0403", "[[IMATH_364]]", 31, "fbbe6bf1def2cc1ac35c6b3d6b2ab98c56c3ef387e4525d6ee64ae617eca000c"),
    ("blk_0408", "[[IMATH_370]]", 32, "d9b94d91453816e99740bdf251fb5448bf2d6df6f843e96642ce5ca799678dd6"),
    ("blk_0409", "[[IMATH_372]]", 32, "083611e6362be9f0228b96022627769145df4ed7d9bdddf33b1ad218e2e8f2c7"),
    ("blk_0409", "[[IMATH_373]]", 32, "fa6f5caa6b97254cb1194304714ac11bbd2aff9ae907fbcf94545b1d90d54ccd"),
    ("blk_0409", "[[IMATH_375]]", 32, "53787ff97803094f5b5829dfc864defa0ce96c456a7e58a3f3c3a4fc8b32dbe4"),
    ("blk_0409", "[[IMATH_377]]", 32, "f36e1e72bd9160dfe908e89b702f1315ed63854c0f04b4eda073319d8f1ced8c"),
)

_V3_BLOCK_SPECS: tuple[tuple[str, str, str, int, str], ...] = (
    ("display_math", "blk_0067", "equation", 7, "c0c6975b4b4666e8eb1a44b13d60b3325645f903c8bc738464cc158956026ddd"),
    ("display_math", "blk_0075", "equation", 7, "a06bee724913aa85e897397a6dfbc248181f3968f4a4e93f6590774d9ec2068a"),
    ("display_math", "blk_0088", "equation", 9, "1b8b2834997f4b023fcba0eaea7366e78579a8f453bc8dfd36aa6e3aea6f0081"),
    ("display_math", "blk_0091", "equation", 9, "e6bcf1cae3e574d4538a21abd48f379212fa39c32adb964fb6ca57aa7e5d18df"),
    ("display_math", "blk_0093", "equation", 9, "56567a89e0205e962b807f9d6c9656b6c5b6c055e8a491e9e89a03ab28b838ed"),
    ("display_math", "blk_0100", "equation", 10, "ac5f2b7636c5f7b2c9c73a074e675a5356ea28e366ec0ccb0a7a81bb3cd53e64"),
    ("display_math", "blk_0103", "equation", 10, "768a2a8f4ef79d5625aba865077209bd3b1887f210c8fddd4538f48f3fe0dc9a"),
    ("display_math", "blk_0119", "equation", 12, "85d612add4adff6bf812017ac1044c2dc782f2134b25f61c090bfbfbf422e08b"),
    ("display_math", "blk_0261", "equation", 22, "45da0165b5629ac208543a0859b5aa0dfdc38143edc07a2f2b4a4e4d58e53e27"),
    ("display_math", "blk_0295", "equation", 24, "5bf4dfc4ad383b1211ce401b89c41713d54f7ff2566850140466629e5cbb8fe6"),
    ("display_math", "blk_0298", "equation", 25, "696ca6bf341e796e3f88d3c10ed7754aede6c7fa937779a47573100121b0edfe"),
    ("display_math", "blk_0361", "equation", 29, "09c47f3308542a637fbf4b772bee707412287928cf247f98436d55f8ad2a0e03"),
    ("display_math", "blk_0366", "equation", 30, "1c316cfe08d9067c2f24b225bac84e1d5f999fbd0d1d68c98f83c7186e80e030"),
    ("display_math", "blk_0368", "equation", 30, "5dbada85e5b19dc166f670e6017811b2b7e93c6af812289b460bc60b53324025"),
    ("display_math", "blk_0370", "equation", 30, "3a9a1e8e156be8d69788afe9be839ffb67301edb2d793a84bf9d05925012a328"),
    ("table_block", "blk_0040", "table", 5, "fca563de79780546f6effeb9e60a0e1847c7d386c15d281e7e2ddebab6f5c7cb"),
    ("block_markup", "blk_0080", "equation", 8, "58077f3df415bace225ac642820aee78d387482c66f1c7f25cdc473df601d0ce"),
    ("block_markup", "blk_0201", "equation", 18, "c90dba9e4f1d857bba16c1ecc408c36acae14cdc45f4cdf88c084b49e9ad0a74"),
)

_V3_IMATH_SPECS: tuple[tuple[str, str, int, str], ...] = (
    ("blk_0087", "[[IMATH_093]]", 9, "910b90173989af608a32350d416d4b38db0a309602dbf670848a641b56ba752e"),
    ("blk_0087", "[[IMATH_095]]", 9, "00c2c578faf51276625f375206f35d73e853c174b20bc8e7aec2747701dbdbdd"),
    ("blk_0087", "[[IMATH_096]]", 9, "bea114996defb3754d89538a9019a992d4936d956a33aa32b4b74af0f40e158d"),
    ("blk_0096", "[[IMATH_098]]", 10, "21b205b16e3ce809d696977f44cb3c274d3c648b8b2aa7e76d2139ec5fede89f"),
    ("blk_0096", "[[IMATH_099]]", 10, "a8acf5a0caf953b8bae67713c3d2bb8f2c4f4e0677fac64a1e645da97e8cb02e"),
    ("blk_0096", "[[IMATH_106]]", 10, "1b5c9898f1fda6568edd71e0cd2407c615e5d7965409864dc48ba0914585580b"),
    ("blk_0097", "[[IMATH_115]]", 10, "2354f594a1feb5e3a0c25e3caeb44269b9b5fb98d3d3a8e90a3314f57d7abf60"),
    ("blk_0097", "[[IMATH_116]]", 10, "d777eaaf51062fc568acb05bb5b16b748f763df5b0b58324382fffe8f5128265"),
    ("blk_0097", "[[IMATH_121]]", 10, "4cc50270249546773e426ffb4199f7d52ac79d950c5e7fd4b0cefcc8a8335fe6"),
    ("blk_0099", "[[IMATH_130]]", 10, "13e5128aa81288fd59330b4b80735a819fb2dbc090d97c2daab1f476346e7c19"),
    ("blk_0264", "[[IMATH_281]]", 22, "43b88fd0a9fff57c047f33c3ccb4df7eca0beaedb1f8fdc7a3ecff3d576c4c24"),
    ("blk_0365", "[[IMATH_334]]", 30, "edbc1c487c1d784af6bfc61b5720aaedc63df067f6be05035b4b1ddea83725fa"),
)


def build_matrix_calculus_override_registry(
    *,
    v2_imath: Mapping[str, str],
    v2_display: Mapping[str, str],
    v2_tables: Mapping[str, str],
    v2_markup: Mapping[str, str],
    v2_merged: Mapping[str, str],
    v3_imath: Mapping[str, str],
    v3_display: Mapping[str, str],
    v3_tables: Mapping[str, str],
    v3_markup: Mapping[str, str],
) -> VerifiedOverrideRegistry:
    """Build the canonical source- and block-hash-guarded Matrix Calculus registry."""
    entries: list[VerifiedOverrideEntry] = []

    v2_maps: dict[str, Mapping[str, str]] = {
        OverrideKind.DISPLAY_MATH.value: v2_display,
        OverrideKind.TABLE_BLOCK.value: v2_tables,
        OverrideKind.BLOCK_MARKUP.value: v2_markup,
        OverrideKind.MERGED_INTO_TABLE.value: v2_merged,
    }
    for kind, bid, btype, page, bhash, target_tid in _V2_BLOCK_SPECS:
        replacement = v2_maps[kind][bid]
        entries.append(
            VerifiedOverrideEntry(
                override_id=f"mc_v2:{kind}:{bid}",
                schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                kind=kind,
                source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
                block_id=bid,
                block_content_sha256=bhash,
                replacement=replacement,
                doc_ids=_V2_DOC_IDS,
                block_type=btype,
                source_page=page,
                target_table_block_id=target_tid,
                verified_against="the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v2",
            )
        )

    for bid, tok, page, im_hash in _V2_IMATH_SPECS:
        entries.append(
            VerifiedOverrideEntry(
                override_id=f"mc_v2:inline_math:{bid}:{tok}",
                schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                kind=OverrideKind.INLINE_MATH.value,
                source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
                block_id=bid,
                block_content_sha256=im_hash,
                replacement=v2_imath[tok],
                doc_ids=_V2_DOC_IDS,
                token=tok,
                source_page=page,
                verified_against="the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v2",
            )
        )

    v3_maps: dict[str, Mapping[str, str]] = {
        OverrideKind.DISPLAY_MATH.value: v3_display,
        OverrideKind.TABLE_BLOCK.value: v3_tables,
        OverrideKind.BLOCK_MARKUP.value: v3_markup,
    }
    for kind, bid, btype, page, bhash in _V3_BLOCK_SPECS:
        entries.append(
            VerifiedOverrideEntry(
                override_id=f"mc_v3:{kind}:{bid}",
                schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                kind=kind,
                source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
                block_id=bid,
                block_content_sha256=bhash,
                replacement=v3_maps[kind][bid],
                doc_ids=_V3_DOC_IDS,
                block_type=btype,
                source_page=page,
                verified_against="the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3",
            )
        )

    for bid, tok, page, im_hash in _V3_IMATH_SPECS:
        entries.append(
            VerifiedOverrideEntry(
                override_id=f"mc_v3:inline_math:{bid}:{tok}",
                schema_version=OVERRIDE_REGISTRY_SCHEMA_VERSION,
                kind=OverrideKind.INLINE_MATH.value,
                source_sha256=MATRIX_CALCULUS_SOURCE_SHA256,
                block_id=bid,
                block_content_sha256=im_hash,
                replacement=v3_imath[tok],
                doc_ids=_V3_DOC_IDS,
                token=tok,
                source_page=page,
                verified_against="the_matrix_calculus_you_need_for_deep_le_5ec0f6fc_v3",
            )
        )

    return VerifiedOverrideRegistry(entries)

"""Comprehensive Gate D unit tests for Stage 15 C5a signed-exponent integrity guard."""

from __future__ import annotations

import unittest
from types import MappingProxyType

from processors.math_extraction_poc.builder import (
    _LayoutItem,
    _ScriptAttachment,
    build_expression_for_region,
)
from processors.math_extraction_poc.cmex import assemble_cmex_delimiters
from processors.math_extraction_poc.gate import evaluate_region_pre_gate
from processors.math_extraction_poc.geometry import detect_math_regions
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
)
from processors.math_extraction_poc.signed_exponent import (
    ADOPTED_BASELINE_JITTER_DEADZONE,
    ADOPTED_FB_SMALL_BODY_PARAMS,
    DEFERRED_OD1_PARAMS,
    BaselineContext,
    SignedExponentError,
    build_baseline_context,
    build_glyph_lookup,
    build_line_context_baseline,
    classify_font_band,
    evaluate_c5a_sign_position,
    inherit_baseline_context_if_coherent,
    resolve_baseline_context,
)


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    baseline_y: float | None = None,
    font_size: float = 10.0,
    font_name: str = "CMR10",
    block_id: str | None = "blk_0",
    explicit_space_before: bool = False,
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x1, y1),
        baseline_y=y1 if baseline_y is None else baseline_y,
        font_size=font_size,
        font_name=font_name,
        font_flags=0,
        page_number=1,
        reading_order=0,
        line_dir=(1.0, 0.0),
        block_id=block_id,
        explicit_space_before=explicit_space_before,
    )


def _make_region(
    glyphs: list[GlyphBox],
    region_id: str = "r1",
    *,
    is_inline: bool = True,
    vector_lines: tuple[VectorLine, ...] = (),
    line_context_glyphs: tuple[GlyphBox, ...] = (),
) -> MathRegionCandidate:
    all_bbs = [g.bbox for g in glyphs] + [vl.bbox for vl in vector_lines]
    bb = (
        min(b[0] for b in all_bbs),
        min(b[1] for b in all_bbs),
        max(b[2] for b in all_bbs),
        max(b[3] for b in all_bbs),
    )
    return MathRegionCandidate(
        region_id=region_id,
        page_number=1,
        column_index=0,
        bbox=bb,
        glyphs=tuple(glyphs),
        vector_lines=vector_lines,
        source_text="".join(g.text for g in glyphs),
        is_inline=is_inline,
        block_id=glyphs[0].block_id if glyphs else "blk_0",
        line_context_glyphs=line_context_glyphs,
    )


def _std_sci_glyphs(
    *,
    base_str: str = "10",
    sign_char: str = "\u2212",
    exp_str: str = "6",
    base_fs: float = 10.0,
    prefix: list[GlyphBox] | None = None,
    suffix: list[GlyphBox] | None = None,
    sign_rise_ratio: float = 0.363,
    exp_fs_ratio: float = 0.70,
    space_before_sign: bool = False,
    space_before_exp: bool = False,
    sign_block_id: str | None = "blk_0",
    gap_se_ratio: float = 0.01,
    base_height_ratio: float = 1.0,
) -> list[GlyphBox]:
    glyphs: list[GlyphBox] = []
    x = 10.0
    base_oy = 100.0
    if prefix:
        glyphs.extend(prefix)
        x = max(g.bbox[2] for g in prefix) + 0.5
    for i, ch in enumerate(base_str):
        w = (0.25 if ch == "." else 0.50) * base_fs
        glyphs.append(
            _g(
                f"b{i}",
                ch,
                x,
                base_oy - base_height_ratio * base_fs,
                x + w,
                base_oy,
                baseline_y=base_oy,
                font_size=base_fs,
            )
        )
        x += w
    efs = exp_fs_ratio * base_fs
    sign_oy = base_oy - sign_rise_ratio * base_fs
    sw = 0.50 * efs
    glyphs.append(
        _g(
            "s0",
            sign_char,
            x + 0.01 * base_fs,
            sign_oy - efs,
            x + 0.01 * base_fs + sw,
            sign_oy,
            baseline_y=sign_oy,
            font_size=efs,
            font_name="CMSY7",
            block_id=sign_block_id,
            explicit_space_before=space_before_sign,
        )
    )
    x = x + 0.01 * base_fs + sw + gap_se_ratio * base_fs
    for j, ch in enumerate(exp_str):
        ew = 0.50 * efs
        glyphs.append(
            _g(
                f"e{j}",
                ch,
                x,
                sign_oy - efs,
                x + ew,
                sign_oy,
                baseline_y=sign_oy,
                font_size=efs,
                explicit_space_before=(space_before_exp and j == 0),
            )
        )
        x += ew
    if suffix:
        glyphs.extend(suffix)
    return glyphs


class TestStage15C5a(unittest.TestCase):
    def test_01_adopted_constants_match_rev5_rev6(self) -> None:
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["S_MAX_RATIO"], 0.931)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["S_DIFF_MAX"], 0.05)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["R_MIN_BASE"], 0.1407)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["R_MIN_CY"], 0.0242)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["H_TALL_RATIO"], 1.7068)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["R_MAX_BASE"], 0.6613)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["ALIGN_BASE_TOL"], 0.05)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["G_BS_MIN"], -0.072)
        self.assertEqual(ADOPTED_FB_SMALL_BODY_PARAMS["G_SE_MIN"], -0.1099)
        self.assertEqual(ADOPTED_BASELINE_JITTER_DEADZONE, 0.03)
        self.assertEqual(DEFERRED_OD1_PARAMS, ("G_BS_MAX", "G_SE_MAX", "G_DD_MIN", "G_DD_MAX"))

    def test_02_font_band_classification(self) -> None:
        self.assertEqual(classify_font_band(6.5), "FB-SMALL")
        self.assertEqual(classify_font_band(10.0), "FB-BODY")
        self.assertEqual(classify_font_band(16.0), "FB-LARGE")
        self.assertEqual(classify_font_band(12.0), "FB-TRANS")

    def test_03_dec_c01_ui04_baseline_context_rules(self) -> None:
        # Standalone "10^-4" has only 1 post-coalesce main item ("10") -> INCOMPLETE -> AMBIGUOUS
        solo = _std_sci_glyphs(base_str="10", exp_str="4", prefix=None)
        res = build_expression_for_region(_make_region(solo), 10.0, 612.0)
        self.assertEqual(res.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")
        self.assertIsNone(res.expression)

        # Incoherent baselines -> UNRELIABLE
        it1 = _LayoutItem("glyph", (0, 90, 5, 100), 100.0, 10.0, glyph_ids=("a",), text="a")
        it2 = _LayoutItem("glyph", (6, 110, 11, 120), 120.0, 10.0, glyph_ids=("b",), text="b")
        bc = build_baseline_context([it1, it2], body_font_size=10.0, structural_context_kind="MATRIX_CELL")
        self.assertEqual(bc.state, "UNRELIABLE")
        self.assertIsNone(bc.baseline_y)

    def test_04_ui05_layer1_gate_and_cmex_uniqueness(self) -> None:
        # Empty glyph_id -> INSUFFICIENT_GEOMETRY (Layer 1)
        g_empty = _g("", "x", 0, 0, 5, 10)
        chk = evaluate_region_pre_gate(_make_region([g_empty]))
        self.assertFalse(chk.passed)
        self.assertEqual(chk.outcome, DecisionOutcome.INSUFFICIENT_GEOMETRY.value)
        self.assertEqual(chk.reason, "missing_glyph_id")

        # Duplicate glyph_id in region -> AMBIGUOUS (Layer 1)
        g1 = _g("dup1", "x", 0, 0, 5, 10)
        g2 = _g("dup1", "y", 6, 0, 11, 10)
        chk2 = evaluate_region_pre_gate(_make_region([g1, g2]))
        self.assertFalse(chk2.passed)
        self.assertEqual(chk2.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(chk2.reason, "duplicate_glyph_id_in_region")

        # CMEX synthetic _cmex_stack collision -> AMBIGUOUS decision, no duplicate emitted
        cmex_gs = [
            _g("p1_g00001", "\uf8ee", 10, 10, 14, 20, baseline_y=20, font_name="CMEX10"),
            _g("p1_g00001", "\uf8f0", 10, 20, 14, 30, baseline_y=30, font_name="CMEX10"),
        ]
        # Distinct IDs where one already equals head_cmex_stack
        cmex_col = [
            _g("p1_g00001", "\uf8ee", 10, 10, 14, 20, baseline_y=20, font_name="CMEX10"),
            _g("p1_g00002", "\uf8f0", 10, 20, 14, 30, baseline_y=30, font_name="CMEX10"),
            _g("p1_g00001_cmex_stack", "x", 20, 10, 25, 20, baseline_y=20, font_name="CMR10"),
        ]
        out_gs, decs = assemble_cmex_delimiters(cmex_col, 10.0)
        self.assertTrue(any(d.uncertainty_reason == "cmex_stack_glyph_id_collision" and d.outcome == DecisionOutcome.AMBIGUOUS.value for d in decs))
        gids = [g.glyph_id for g in out_gs]
        self.assertEqual(len(gids), len(set(gids)))

    def test_05_od2_m2_glyph_lookup_layer2_uniqueness(self) -> None:
        g1 = _g("g1", "1", 0, 0, 5, 10)
        lk = build_glyph_lookup([g1])
        self.assertIsInstance(lk, MappingProxyType)
        with self.assertRaises(SignedExponentError) as ctx:
            build_glyph_lookup([_g("", "1", 0, 0, 5, 10)])
        self.assertEqual(ctx.exception.outcome, DecisionOutcome.INSUFFICIENT_GEOMETRY.value)
        with self.assertRaises(SignedExponentError) as ctx2:
            build_glyph_lookup([_g("g1", "1", 0, 0, 5, 10), _g("g1", "2", 6, 0, 11, 10)])
        self.assertEqual(ctx2.exception.outcome, DecisionOutcome.AMBIGUOUS.value)

        # Duplicate gid inside token -> Row 14 AMBIGUOUS
        g_b = _g("b0", "1", 0, 90, 5, 100, baseline_y=100, font_size=10.0)
        g_s = _g("s0", "\u2212", 5.2, 89.37, 8.7, 96.37, baseline_y=96.37, font_size=7.0)
        g_e = _g("e0", "4", 8.8, 89.37, 12.3, 96.37, baseline_y=96.37, font_size=7.0)
        seq = [
            _LayoutItem("number", (0, 90, 5, 100), 100.0, 10.0, glyph=None, glyph_ids=("b0", "b0"), text="11"),
            _LayoutItem("glyph", g_s.bbox, 96.37, 7.0, glyph=g_s, glyph_ids=("s0",), text="\u2212"),
            _LayoutItem("glyph", g_e.bbox, 96.37, 7.0, glyph=g_e, glyph_ids=("e0",), text="4"),
        ]
        bc = BaselineContext("VALID_EXPLICIT", 100.0, 10.0, 2, "STANDALONE_INLINE")
        res = evaluate_c5a_sign_position(seq, 1, glyph_lookup=build_glyph_lookup([g_b, g_s, g_e]), baseline_context=bc, layout_item_cls=_LayoutItem)
        self.assertEqual(res.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res.rule_id, "ROW_14_DUPLICATE_TOKEN_GLYPH_ID")

    def test_06_ui05_option_a_interior_dot_base_and_exp_forbidden(self) -> None:
        pfx = [_g("p0", "3", 0, 90, 5, 100, baseline_y=100), _g("p1", "×", 5.2, 90, 10.2, 100, baseline_y=100)]
        # Valid decimal base 1.5^-2 -> reaches Row 19 AMBIGUOUS (OD-4 Option B)
        dec_ok = _std_sci_glyphs(base_str="1.5", exp_str="2", prefix=pfx)
        res_ok = build_expression_for_region(_make_region(dec_ok), 10.0, 612.0)
        self.assertEqual(res_ok.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_ok.uncertainty_reason, "c5a_intercepted_od4_option_b")

        # Dot forbidden in exp (10^-1.5) -> Row 13 AMBIGUOUS
        g_b = _g("b0", "1", 10, 90, 15, 100, baseline_y=100, font_size=10.0)
        g_b2 = _g("b1", "0", 15, 90, 20, 100, baseline_y=100, font_size=10.0)
        g_s = _g("s0", "\u2212", 20.1, 89.37, 23.6, 96.37, baseline_y=96.37, font_size=7.0)
        g_e0 = _g("e0", "1", 23.7, 89.37, 27.2, 96.37, baseline_y=96.37, font_size=7.0)
        g_ed = _g("ed", ".", 27.2, 89.37, 29.0, 96.37, baseline_y=96.37, font_size=7.0)
        g_e1 = _g("e1", "5", 29.0, 89.37, 32.5, 96.37, baseline_y=96.37, font_size=7.0)
        lk = build_glyph_lookup([g_b, g_b2, g_s, g_e0, g_ed, g_e1])
        seq = [
            _LayoutItem("number", (10, 90, 20, 100), 100.0, 10.0, glyph_ids=("b0", "b1"), text="10"),
            _LayoutItem("glyph", g_s.bbox, 96.37, 7.0, glyph=g_s, glyph_ids=("s0",), text="\u2212"),
            _LayoutItem("number", (23.7, 89.37, 32.5, 96.37), 96.37, 7.0, glyph_ids=("e0", "ed", "e1"), text="1.5"),
        ]
        bc = BaselineContext("VALID_EXPLICIT", 100.0, 10.0, 3, "STANDALONE_INLINE")
        res_ed = evaluate_c5a_sign_position(seq, 1, glyph_lookup=lk, baseline_context=bc, layout_item_cls=_LayoutItem)
        self.assertEqual(res_ed.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_ed.rule_id, "ROW_13_NON_DIGIT_EXP")

    def test_07_row19_row17_row11_row15_row8_row9(self) -> None:
        pfx = [_g("p0", "3", 0, 90, 5, 100, baseline_y=100), _g("p1", "×", 5.2, 90, 10.2, 100, baseline_y=100)]
        # Row 19 (OD-4 Option B)
        r19 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx)), 10.0, 612.0)
        self.assertEqual(r19.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(r19.uncertainty_reason, "c5a_intercepted_od4_option_b")
        self.assertIsNone(r19.expression)

        # Row 17 (trailing successor)
        sfx = [_g("u0", "m", 40.0, 90, 46.0, 100, baseline_y=100)]
        r17 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx, suffix=sfx)), 10.0, 612.0)
        self.assertEqual(r17.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(r17.uncertainty_reason, "c5a_trailing_successor_closure")

        # Row 11 (transition band 0.03 < rise < 0.1407)
        r11 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx, sign_rise_ratio=0.08)), 10.0, 612.0)
        self.assertEqual(r11.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(r11.uncertainty_reason, "c5a_transition_band_ambiguous")

        # Row 15 (explicit_space_before)
        r15 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx, space_before_sign=True)), 10.0, 612.0)
        self.assertEqual(r15.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(r15.uncertainty_reason, "c5a_explicit_space_before")

        # Row 9 (cross block)
        r9 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx, sign_block_id="blk_99")), 10.0, 612.0)
        self.assertEqual(r9.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(r9.uncertainty_reason, "c5a_cross_block_conflict")

        # Row 8 (block_id None)
        r8 = build_expression_for_region(_make_region(_std_sci_glyphs(prefix=pfx, sign_block_id=None)), 10.0, 612.0)
        self.assertEqual(r8.outcome, DecisionOutcome.INSUFFICIENT_GEOMETRY.value)
        self.assertEqual(r8.uncertainty_reason, "c5a_missing_block_id")

    def test_08_deferred_fb_large_and_baseline_deadzone_all_bands(self) -> None:
        pfx = [_g("p0", "3", 0, 84, 8, 100, baseline_y=100, font_size=16.0), _g("p1", "×", 8.5, 84, 16, 100, baseline_y=100, font_size=16.0)]
        # FB-LARGE positive -> fail-closed AMBIGUOUS
        rl = build_expression_for_region(_make_region(_std_sci_glyphs(base_fs=16.0, prefix=pfx)), 16.0, 612.0)
        self.assertEqual(rl.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(rl.uncertainty_reason, "c5a_deferred_fb_large_band")

        # FB-LARGE baseline subtraction ("10 - 2") -> PASS_THROUGH under BJD 0.03!
        bl = [
            _g("a0", "1", 0, 84, 8, 100, baseline_y=100, font_size=16.0),
            _g("a1", "0", 8, 84, 16, 100, baseline_y=100, font_size=16.0),
            _g("s0", "-", 18, 84, 24, 100, baseline_y=100, font_size=16.0),
            _g("c0", "2", 26, 84, 34, 100, baseline_y=100, font_size=16.0),
        ]
        rbl = build_expression_for_region(_make_region(bl), 16.0, 612.0)
        self.assertEqual(rbl.outcome, DecisionOutcome.ACCEPTED.value)

    def test_09_od5_u002b_ambiguous_dec_c02_u207a_pass2_and_b2_symbolic(self) -> None:
        pfx = [_g("p0", "2", 0, 90, 5, 100, baseline_y=100), _g("p1", "×", 5.2, 90, 10.2, 100, baseline_y=100)]
        # OD-5: raised U+002B -> Row 18 AMBIGUOUS, never BinaryOpNode(ADD)
        rp = build_expression_for_region(_make_region(_std_sci_glyphs(sign_char="+", exp_str="4", prefix=pfx)), 10.0, 612.0)
        self.assertEqual(rp.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(rp.uncertainty_reason, "c5a_raised_u002b_ambiguous")
        self.assertIsNone(rp.expression)

        # DEC-C02: U+207A -> Row 1 pass-through to Pass 2 ScriptNode
        up = [
            _g("u0", "x", 0, 90, 5, 100, baseline_y=100, font_size=10.0, font_name="CMMI10"),
            _g("u1", "\u207a", 5.2, 87, 9.0, 95, baseline_y=95, font_size=7.0),
        ]
        rup = build_expression_for_region(_make_region(up), 10.0, 612.0)
        self.assertEqual(rup.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIsNotNone(rup.expression)

        # DEC-C03 / DEC-C04 / OD-3: symbolic B2 base -> Row 12 AMBIGUOUS (never REJECTED!)
        sym_gs = [
            _g("p0", "a", 0, 90, 5, 100, baseline_y=100, font_size=10.0),
            _g("b0", "x", 8, 90, 13, 100, baseline_y=100, font_size=10.0),
            _g("s0", "\u2212", 13.1, 89.37, 16.6, 96.37, baseline_y=96.37, font_size=7.0),
            _g("e0", "1", 16.7, 89.37, 20.2, 96.37, baseline_y=96.37, font_size=7.0),
        ]
        rsym = build_expression_for_region(_make_region(sym_gs), 10.0, 612.0)
        self.assertEqual(rsym.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(rsym.uncertainty_reason, "c5a_non_b1_base_preserved_uncertain")
        self.assertIsNone(rsym.expression)

    def test_10_neg_ui08_subop_and_unary_minus_pass_through(self) -> None:
        # K_p + P where p is lowered subscript and + is full-size baseline
        sub_gs = [
            _g("k0", "K", 0, 90, 6, 100, baseline_y=100, font_size=10.0, font_name="CMMI10"),
            _g("sub0", "p", 6.1, 96, 10, 102.5, baseline_y=102.5, font_size=6.5, font_name="CMMI7"),
            _g("op0", "+", 11.5, 90, 17.5, 100, baseline_y=100, font_size=10.0),
            _g("q0", "P", 19.0, 90, 25, 100, baseline_y=100, font_size=10.0, font_name="CMMI10"),
        ]
        rsub = build_expression_for_region(_make_region(sub_gs), 10.0, 612.0)
        self.assertEqual(rsub.outcome, DecisionOutcome.ACCEPTED.value)

        # Unary minus "-x" aligned on baseline -> PASS_THROUGH
        um = [
            _g("m0", "-", 0, 90, 4, 100, baseline_y=100, font_size=10.0),
            _g("x0", "x", 5, 90, 10, 100, baseline_y=100, font_size=10.0, font_name="CMMI10"),
        ]
        rum = build_expression_for_region(_make_region(um), 10.0, 612.0)
        self.assertEqual(rum.outcome, DecisionOutcome.ACCEPTED.value)

    def test_11_gate_d_fix_end_to_end_baseline_hijack_prevention(self) -> None:
        def _ten_pow(
            *,
            prefix_id: str = "",
            x0: float = 10.0,
            base_oy: float = 100.0,
            base_fs: float = 6.96,
            sign_char: str = "\u2212",
            exp_str: str = "7",
            exp_fs: float = 6.0,
            sign_rise_ratio: float = 0.3793,
        ) -> list[GlyphBox]:
            b0 = _g(f"{prefix_id}b0", "1", x0, base_oy - base_fs, x0 + 0.58 * base_fs, base_oy, baseline_y=base_oy, font_size=base_fs, font_name="CMR7")
            x1 = b0.bbox[2] + 0.04
            b1 = _g(f"{prefix_id}b1", "0", x1, base_oy - base_fs, x1 + 0.58 * base_fs, base_oy, baseline_y=base_oy, font_size=base_fs, font_name="CMR7")
            soy = base_oy - sign_rise_ratio * base_fs
            sx = b1.bbox[2] + 0.04
            sg = _g(f"{prefix_id}s0", sign_char, sx, soy - exp_fs, sx + 0.72 * exp_fs, soy, baseline_y=soy, font_size=exp_fs, font_name="CMSY6")
            ex = sg.bbox[2] + 0.02
            out = [b0, b1, sg]
            for idx, ch in enumerate(exp_str):
                ew = 0.55 * exp_fs
                out.append(
                    _g(f"{prefix_id}e{idx}", ch, ex, soy - exp_fs, ex + ew, soy, baseline_y=soy, font_size=exp_fs, font_name="CMR6")
                )
                ex += ew
            return out

        # 1. Standalone 10^-7 at 6.96pt / 6.0pt (s_ratio=0.8621) -> must NOT leak "10 - 7"
        solo = _ten_pow(prefix_id="s_", base_fs=6.96, exp_fs=6.0)
        res_solo = build_expression_for_region(_make_region(solo), 6.96, 612.0)
        self.assertEqual(res_solo.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_solo.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")
        self.assertIsNone(res_solo.expression)
        self.assertIsNone(res_solo.typst_output)

        # 2. Parenthesized y = (10^-7) at 6.96pt / 6.0pt (BRACKETED_GROUP) -> AMBIGUOUS
        paren_core = _ten_pow(prefix_id="p_", x0=18.0, base_fs=6.96, exp_fs=6.0)
        rx = paren_core[-1].bbox[2] + 0.2
        paren_gs = [
            _g("p_y", "y", 2.0, 93.04, 6.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMMI7"),
            _g("p_eq", "=", 7.5, 93.04, 12.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("p_lp", "(", 14.5, 93.04, 17.5, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            *paren_core,
            _g("p_rp", ")", rx, 93.04, rx + 3.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
        ]
        res_paren = build_expression_for_region(_make_region(paren_gs), 6.96, 612.0)
        self.assertEqual(res_paren.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_paren.expression)
        self.assertIsNone(res_paren.typst_output)

        # 3. FB-BODY 10pt / 8pt parenthesized y = (10^-4) (s_ratio=0.80, rise=0.35) -> AMBIGUOUS
        body_core = _ten_pow(prefix_id="b_", x0=22.0, base_fs=10.0, exp_fs=8.0, exp_str="4", sign_rise_ratio=0.35)
        brx = body_core[-1].bbox[2] + 0.3
        body_paren = [
            _g("b_y", "y", 0.0, 90.0, 5.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPS-ItalicMT"),
            _g("b_eq", "=", 6.5, 90.0, 12.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
            _g("b_lp", "(", 16.0, 90.0, 19.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
            *body_core,
            _g("b_rp", ")", brx, 90.0, brx + 3.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
        ]
        res_body_paren = build_expression_for_region(_make_region(body_paren), 10.0, 612.0)
        self.assertEqual(res_body_paren.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_body_paren.expression)
        self.assertIsNone(res_body_paren.typst_output)

        # 4. Exact HGC_100_POS_STD_MD_SMALL 3-token tuple -> AMBIGUOUS (never "10 - 42")
        hgc100 = [
            _g("p3_g00937", "1", 190.601, 253.889, 194.253, 259.867, baseline_y=258.561, font_size=5.978, font_name="CMR6"),
            _g("p3_g00938", "0", 194.253, 253.889, 197.906, 259.867, baseline_y=258.561, font_size=5.978, font_name="CMR6"),
            _g("p3_g00939", "\u2212", 197.907, 252.095, 203.302, 257.077, baseline_y=256.053, font_size=4.981, font_name="CMSY5"),
            _g("p3_g00940", "4", 203.303, 252.160, 206.695, 257.141, baseline_y=256.053, font_size=4.981, font_name="CMR5"),
            _g("p3_g00941", "2", 206.695, 252.160, 210.088, 257.141, baseline_y=256.053, font_size=4.981, font_name="CMR5"),
        ]
        res_hgc100 = build_expression_for_region(_make_region(hgc100), 5.978, 612.0)
        self.assertEqual(res_hgc100.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_hgc100.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")
        self.assertIsNone(res_hgc100.expression)
        self.assertIsNone(res_hgc100.typst_output)

        # 5. Fraction denominator 1 / 10^-7 (NESTED_FRACTION via real VectorLine) -> AMBIGUOUS
        frac_den = _ten_pow(prefix_id="fd_", x0=10.0, base_oy=102.0, base_fs=6.96, exp_fs=6.0)
        frac_num = _g("fn_1", "1", 16.0, 81.0, 20.0, 88.0, baseline_y=88.0, font_size=6.96, font_name="CMR7")
        bar = VectorLine("fbar", (8.0, 91.5, frac_den[-1].bbox[2] + 2.0, 92.2), stroke_width=0.7, page_number=1, orientation="horizontal")
        res_frac = build_expression_for_region(_make_region([frac_num, *frac_den], vector_lines=(bar,)), 6.96, 612.0)
        self.assertEqual(res_frac.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_frac.expression)
        self.assertIsNone(res_frac.typst_output)

        # 6. Matrix cell [10^-7; 2] (MATRIX_CELL both via direct build_baseline_context and real build_expression_for_region)
        cell_items = [
            _LayoutItem("number", (10.0, 93.04, 18.0, 100.0), 100.0, 6.96, glyph_ids=("mc0", "mc1"), text="10"),
            _LayoutItem("glyph", (18.1, 91.36, 22.4, 97.36), 97.36, 6.0, glyph_ids=("ms0",), text="\u2212"),
            _LayoutItem("glyph", (22.5, 91.36, 25.8, 97.36), 97.36, 6.0, glyph_ids=("me0",), text="7"),
        ]
        mc_ctx = build_baseline_context(cell_items, body_font_size=6.96, structural_context_kind="MATRIX_CELL")
        self.assertEqual(mc_ctx.state, "INCOMPLETE")
        self.assertEqual(mc_ctx.post_coalesce_main_item_count, 1)

        mat_r0c0 = _ten_pow(prefix_id="m00_", x0=20.0, base_oy=100.0, base_fs=6.96, exp_fs=6.0)
        mat_r0c1 = [_g("m01_a", "a", 46.0, 93.04, 50.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMMI7")]
        mat_r1c0 = [_g("m10_2", "2", 25.0, 110.0, 29.0, 117.0, baseline_y=117.0, font_size=6.96, font_name="CMR7")]
        mat_r1c1 = [_g("m11_3", "3", 46.0, 110.0, 50.0, 117.0, baseline_y=117.0, font_size=6.96, font_name="CMR7")]
        mat_delims = [
            _g("ml0", "[", 14.0, 90.0, 17.5, 119.0, baseline_y=118.0, font_size=6.96, font_name="CMEX10"),
            _g("mr0", "]", 53.0, 90.0, 56.5, 119.0, baseline_y=118.0, font_size=6.96, font_name="CMEX10"),
        ]
        res_mat = build_expression_for_region(_make_region([*mat_delims, *mat_r0c0, *mat_r0c1, *mat_r1c0, *mat_r1c1]), 6.96, 612.0)
        self.assertEqual(res_mat.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_mat.expression)
        self.assertIsNone(res_mat.typst_output)

        # 7. Raised U+002B hijack prevention: standalone 10^+7 and parenthesized y = (10^+4) -> AMBIGUOUS
        plus_solo = _ten_pow(prefix_id="ps_", base_fs=6.96, exp_fs=6.0, sign_char="\u002b", exp_str="7")
        res_ps = build_expression_for_region(_make_region(plus_solo), 6.96, 612.0)
        self.assertEqual(res_ps.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_ps.expression)

        plus_core = _ten_pow(prefix_id="pp_", x0=22.0, base_fs=10.0, exp_fs=8.0, sign_char="\u002b", exp_str="4", sign_rise_ratio=0.35)
        pprx = plus_core[-1].bbox[2] + 0.3
        plus_paren = [
            _g("pp_y", "y", 0.0, 90.0, 5.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPS-ItalicMT"),
            _g("pp_eq", "=", 6.5, 90.0, 12.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
            _g("pp_lp", "(", 16.0, 90.0, 19.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
            *plus_core,
            _g("pp_rp", ")", pprx, 90.0, pprx + 3.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
        ]
        res_pp = build_expression_for_region(_make_region(plus_paren), 10.0, 612.0)
        self.assertEqual(res_pp.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_pp.expression)

        # 8. Multi-item 3 x 10^-7 (6.96 / 6.0 pt): base baseline 100.0 retained (count=3) and Row 19 OD-4 Option B fires
        multi_items = [
            _LayoutItem("glyph", (0.0, 93.04, 4.0, 100.0), 100.0, 6.96, glyph_ids=("m0",), text="3"),
            _LayoutItem("glyph", (4.5, 93.04, 8.5, 100.0), 100.0, 6.96, glyph_ids=("m1",), text="\u00d7"),
            *cell_items,
        ]
        multi_ctx = build_baseline_context(multi_items, body_font_size=6.96, structural_context_kind="STANDALONE_INLINE")
        self.assertEqual(multi_ctx.state, "VALID_EXPLICIT")
        self.assertAlmostEqual(float(multi_ctx.baseline_y or 0.0), 100.0, places=4)
        self.assertEqual(multi_ctx.post_coalesce_main_item_count, 3)

        multi_gs = [
            _g("mu_3", "3", 0.0, 93.04, 4.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("mu_x", "\u00d7", 4.5, 93.04, 9.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMSY7"),
            *_ten_pow(prefix_id="mu_", x0=9.5, base_oy=100.0, base_fs=6.96, exp_fs=6.0),
        ]
        res_multi = build_expression_for_region(_make_region(multi_gs), 6.96, 612.0)
        self.assertEqual(res_multi.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_multi.uncertainty_reason, "c5a_intercepted_od4_option_b")
        self.assertIsNone(res_multi.expression)

    def test_12_gate_d_fix_end_to_end_regressions_and_coherence(self) -> None:
        # Area 1C unary regressions: (-3) and -x + 1 -> ACCEPTED
        neg3 = [
            _g("u_lp", "(", 0.0, 90.0, 3.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("u_m", "-", 3.5, 90.0, 7.5, 100.0, baseline_y=100.0, font_size=10.0),
            _g("u_3", "3", 8.0, 90.0, 13.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("u_rp", ")", 13.5, 90.0, 16.5, 100.0, baseline_y=100.0, font_size=10.0),
        ]
        r_neg3 = build_expression_for_region(_make_region(neg3), 10.0, 612.0)
        self.assertEqual(r_neg3.outcome, DecisionOutcome.ACCEPTED.value)

        negx_p1 = [
            _g("ux_m", "-", 0.0, 90.0, 4.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("ux_x", "x", 4.5, 90.0, 9.5, 100.0, baseline_y=100.0, font_size=10.0, font_name="CMMI10"),
            _g("ux_p", "+", 11.0, 90.0, 17.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("ux_1", "1", 18.5, 90.0, 23.5, 100.0, baseline_y=100.0, font_size=10.0),
        ]
        r_negx_p1 = build_expression_for_region(_make_region(negx_p1), 10.0, 612.0)
        self.assertEqual(r_negx_p1.outcome, DecisionOutcome.ACCEPTED.value)

        # NEG-UI08-SUBOP with 0.80-sized lowered subscript (G1C_082 style: K_p + P at 6.39 / 5.112 pt) -> ACCEPTED
        g1c_082 = [
            _g("k0", "K", 0.0, 93.61, 5.0, 100.0, baseline_y=100.0, font_size=6.39, font_name="CMMI7"),
            _g("p0", "p", 5.1, 97.9, 8.2, 103.067, baseline_y=103.067, font_size=5.112, font_name="CMMI5"),
            _g("op", "+", 9.5, 93.61, 14.0, 100.0, baseline_y=100.0, font_size=6.39, font_name="CMR7"),
            _g("P0", "P", 15.0, 93.61, 19.5, 100.0, baseline_y=100.0, font_size=6.39, font_name="CMMI7"),
        ]
        r_g1c082 = build_expression_for_region(_make_region(g1c_082), 6.39, 612.0)
        self.assertEqual(r_g1c082.outcome, DecisionOutcome.ACCEPTED.value)

        # Mutual baseline coherence: vertically displaced same-size items (full_span = 0.35 * med_fs > 0.06 * med_fs) -> UNRELIABLE
        it1 = _LayoutItem("glyph", (0.0, 90.0, 5.0, 100.0), 100.0, 10.0, glyph_ids=("a",), text="a")
        it2 = _LayoutItem("glyph", (6.0, 86.5, 11.0, 96.5), 96.5, 10.0, glyph_ids=("b",), text="b")
        bc_incoh = build_baseline_context([it1, it2], body_font_size=10.0, structural_context_kind="STANDALONE_INLINE")
        self.assertEqual(bc_incoh.state, "UNRELIABLE")
        self.assertEqual(bc_incoh.reason, "incoherent_main_item_baselines")
        self.assertIsNone(bc_incoh.baseline_y)

    def test_13_option_a_line_context_and_coherent_inheritance(self) -> None:
        # 1. Standalone inline 10^-7 with same-block prose line_context_glyphs -> reaches ROW_19 (OD-4 Option B)
        ten_gs = [
            _g("b0", "1", 120.0, 93.04, 124.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("b1", "0", 124.1, 93.04, 128.1, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("s0", "\u2212", 128.2, 91.36, 132.5, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMSY6"),
            _g("e0", "7", 132.6, 91.36, 135.9, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMR6"),
        ]
        prose_ctx = (
            _g("c0", "r", 20.0, 93.04, 23.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("c1", "a", 23.0, 93.04, 26.5, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("c2", "t", 26.5, 93.04, 29.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("c3", "e", 29.0, 93.04, 32.5, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("c4", "i", 40.0, 93.04, 42.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7", explicit_space_before=True),
            _g("c5", "s", 42.0, 93.04, 45.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
        )
        res_line = build_expression_for_region(_make_region(ten_gs, line_context_glyphs=prose_ctx), 6.96, 612.0)
        self.assertEqual(res_line.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_line.uncertainty_reason, "c5a_intercepted_od4_option_b")
        self.assertIsNone(res_line.expression)

        # 2. Full geometry.detect_math_regions -> build_expression_for_region on inline prose line "rate is 10^-4"
        page_gs: list[GlyphBox] = []
        x = 20.0
        for wi, word in enumerate(("The", "rate", "is")):
            for ci, ch in enumerate(word):
                page_gs.append(
                    _g(f"w{wi}_{ci}", ch, x, 93.04, x + 4.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7", explicit_space_before=(ci == 0 and wi > 0))
                )
                x += 4.0
            x += 5.0
        math_start = x
        for mi, (ch, fs, oy, fn) in enumerate([
            ("1", 6.96, 100.0, "CMR7"),
            ("0", 6.96, 100.0, "CMR7"),
            ("\u2212", 6.0, 97.36, "CMSY6"),
            ("4", 6.0, 97.36, "CMR6"),
        ]):
            page_gs.append(_g(f"m{mi}", ch, x, oy - fs, x + 4.0, oy, baseline_y=oy, font_size=fs, font_name=fn, explicit_space_before=(mi == 0)))
            x += 4.05
        meta = PageGeometryMetadata(1, 0, (0.0, 0.0, 612.0, 792.0), (0.0, 0.0, 612.0, 792.0), (0.0, 0.0, 612.0, 792.0), (0.0, 0.0), 0, 6.96)
        regions = detect_math_regions(NormalizedPageGeometry(meta, tuple(page_gs), ()))
        c5a_regs = [r for r in regions if any(g.text == "\u2212" for g in r.glyphs)]
        self.assertEqual(len(c5a_regs), 1)
        self.assertTrue(len(c5a_regs[0].line_context_glyphs) >= 2)
        self.assertGreaterEqual(min(g.bbox[0] for g in c5a_regs[0].glyphs), math_start - 1.0)
        res_e2e_page = build_expression_for_region(c5a_regs[0], 6.96, 612.0)
        self.assertEqual(res_e2e_page.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_e2e_page.uncertainty_reason, "c5a_intercepted_od4_option_b")

        # 3. Parenthesized y = (10^-7) (6.96/6.0 pt) & y = (10^-4) (10/8 pt) -> BRACKETED_GROUP coherent inheritance reaches ROW_19
        p7 = [
            _g("p7y", "y", 2.0, 93.04, 6.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMMI7"),
            _g("p7eq", "=", 7.5, 93.04, 12.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("p7lp", "(", 14.5, 93.04, 17.5, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("p7b0", "1", 18.0, 93.04, 22.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("p7b1", "0", 22.0, 93.04, 26.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("p7s0", "\u2212", 26.1, 91.36, 30.4, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMSY6"),
            _g("p7e0", "7", 30.5, 91.36, 33.8, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMR6"),
            _g("p7rp", ")", 34.0, 93.04, 37.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
        ]
        res_p7 = build_expression_for_region(_make_region(p7), 6.96, 612.0)
        self.assertEqual(res_p7.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_p7.uncertainty_reason, "c5a_intercepted_od4_option_b")

        p10 = [
            _g("p10y", "y", 0.0, 90.0, 5.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="TimesNewRomanPS-ItalicMT"),
            _g("p10eq", "=", 6.5, 90.0, 12.5, 100.0, baseline_y=100.0, font_size=10.0),
            _g("p10lp", "(", 16.0, 90.0, 19.5, 100.0, baseline_y=100.0, font_size=10.0),
            _g("p10b0", "1", 20.0, 90.0, 25.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("p10b1", "0", 25.0, 90.0, 30.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("p10s0", "\u2212", 30.1, 88.5, 35.6, 96.5, baseline_y=96.5, font_size=8.0, font_name="CMSY8"),
            _g("p10e0", "4", 35.7, 88.5, 40.1, 96.5, baseline_y=96.5, font_size=8.0),
            _g("p10rp", ")", 40.4, 90.0, 43.9, 100.0, baseline_y=100.0, font_size=10.0),
        ]
        res_p10 = build_expression_for_region(_make_region(p10), 10.0, 612.0)
        self.assertEqual(res_p10.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_p10.uncertainty_reason, "c5a_intercepted_od4_option_b")

        # 4. Off-baseline raised bracketed a + x^{(10^-7)} MUST refuse inheritance -> ROW_10 INCOMPLETE
        raised_paren = [
            _g("rpa", "a", 0.0, 90.0, 5.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="CMMI10"),
            _g("rpp", "+", 6.0, 90.0, 12.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("rpx", "x", 13.0, 90.0, 18.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="CMMI10"),
            _g("rpl", "(", 18.5, 86.0, 21.0, 94.0, baseline_y=94.0, font_size=6.96),
            _g("rpb0", "1", 21.2, 87.04, 25.0, 94.0, baseline_y=94.0, font_size=6.96),
            _g("rpb1", "0", 25.0, 87.04, 28.8, 94.0, baseline_y=94.0, font_size=6.96),
            _g("rps0", "\u2212", 28.9, 85.4, 33.2, 91.4, baseline_y=91.4, font_size=6.0, font_name="CMSY6"),
            _g("rpe0", "7", 33.3, 85.4, 36.6, 91.4, baseline_y=91.4, font_size=6.0),
            _g("rpr", ")", 36.8, 86.0, 39.3, 94.0, baseline_y=94.0, font_size=6.96),
        ]
        res_rp = build_expression_for_region(_make_region(raised_paren), 10.0, 612.0)
        self.assertEqual(res_rp.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_rp.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")

        # 5. Off-baseline fraction y = 1 / 10^-7 refuses parent baseline -> ROW_10 INCOMPLETE (0 leakage)
        frac_gs = [
            _g("fy", "y", 0.0, 85.0, 5.0, 92.0, baseline_y=92.0, font_size=6.96, font_name="CMMI7"),
            _g("feq", "=", 6.5, 85.0, 11.0, 92.0, baseline_y=92.0, font_size=6.96),
            _g("fnum", "1", 20.0, 81.0, 24.0, 88.0, baseline_y=88.0, font_size=6.96),
            _g("fd0", "1", 14.0, 95.04, 18.0, 102.0, baseline_y=102.0, font_size=6.96),
            _g("fd1", "0", 18.0, 95.04, 22.0, 102.0, baseline_y=102.0, font_size=6.96),
            _g("fds", "\u2212", 22.1, 93.36, 26.4, 99.36, baseline_y=99.36, font_size=6.0, font_name="CMSY6"),
            _g("fde", "7", 26.5, 93.36, 29.8, 99.36, baseline_y=99.36, font_size=6.0),
        ]
        fbar = VectorLine("fb0", (12.5, 91.2, 31.5, 91.9), stroke_width=0.7, page_number=1, orientation="horizontal")
        res_frac = build_expression_for_region(_make_region(frac_gs, vector_lines=(fbar,)), 6.96, 612.0)
        self.assertEqual(res_frac.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_frac.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")

        # 6. MATRIX_CELL coherent inheritance (when parent baseline matches cell baseline) vs off-baseline 2x2 matrix
        parent_eq = BaselineContext("VALID_EXPLICIT", 100.0, 6.96, 3, "STANDALONE_INLINE")
        mc_items = [
            _LayoutItem("number", (10.0, 93.04, 18.0, 100.0), 100.0, 6.96, glyph_ids=("mc0", "mc1"), text="10"),
            _LayoutItem("glyph", (18.1, 91.36, 22.4, 97.36), 97.36, 6.0, glyph_ids=("ms0",), text="\u2212"),
            _LayoutItem("glyph", (22.5, 91.36, 25.8, 97.36), 97.36, 6.0, glyph_ids=("me0",), text="7"),
        ]
        res_mc = resolve_baseline_context(mc_items, body_font_size=6.96, structural_context_kind="MATRIX_CELL", parent_baseline_context=parent_eq)
        self.assertEqual(res_mc.state, "VALID_EXPLICIT")
        self.assertAlmostEqual(float(res_mc.baseline_y or 0.0), 100.0, places=4)
        self.assertEqual(res_mc.structural_context_kind, "MATRIX_CELL")

    def test_14_option_a_guards_str_short_cross_block_and_hijack(self) -> None:
        # 1. STR-SHORT preserved: standalone 10^-7 with empty line_context_glyphs -> ROW_10 INCOMPLETE
        ten_gs = [
            _g("sb0", "1", 10.0, 93.04, 14.0, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("sb1", "0", 14.1, 93.04, 18.1, 100.0, baseline_y=100.0, font_size=6.96, font_name="CMR7"),
            _g("ss0", "\u2212", 18.2, 91.36, 22.5, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMSY6"),
            _g("se0", "7", 22.6, 91.36, 25.9, 97.36, baseline_y=97.36, font_size=6.0, font_name="CMR6"),
        ]
        res_sh = build_expression_for_region(_make_region(ten_gs, line_context_glyphs=()), 6.96, 612.0)
        self.assertEqual(res_sh.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_sh.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")

        # 2. Cross-block guard (UI-09): line_context_glyphs with different block_id -> ignored -> ROW_10 AMBIGUOUS
        other_blk_ctx = (
            _g("ob0", "T", 50.0, 93.04, 54.0, 100.0, baseline_y=100.0, font_size=6.96, block_id="blk_other"),
            _g("ob1", "a", 54.0, 93.04, 58.0, 100.0, baseline_y=100.0, font_size=6.96, block_id="blk_other"),
        )
        res_cb = build_expression_for_region(_make_region(ten_gs, line_context_glyphs=other_blk_ctx), 6.96, 612.0)
        self.assertEqual(res_cb.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_cb.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")

        # 3. Vertically incoherent (> 0.06 * med_fs) line_context_glyphs -> UNRELIABLE -> fail-closed AMBIGUOUS
        bad_y_ctx = (
            _g("by0", "x", 50.0, 92.04, 54.0, 99.0, baseline_y=99.0, font_size=6.96, block_id="blk_0"),
            _g("by1", "y", 60.0, 92.04, 64.0, 99.0, baseline_y=99.0, font_size=6.96, block_id="blk_0", explicit_space_before=True),
        )
        res_by = build_expression_for_region(_make_region(ten_gs, line_context_glyphs=bad_y_ctx), 6.96, 612.0)
        self.assertEqual(res_by.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_by.uncertainty_reason, "c5a_baseline_context_incomplete_or_unreliable")

        # 4. Adversarial Case 6 hijack safety: [1(6pt@103), −(8pt@96.5), 4(6pt@96.5)] stays fail-closed
        #    even if same_y_ctx exists at y=96.5 (sign_only_region_main_item prevents hijack!).
        clipped_sub = [
            _g("cs_1", "1", 5.0, 97.0, 8.5, 103.0, baseline_y=103.0, font_size=6.0, font_name="CMR6"),
            _g("cs_m", "\u2212", 10.0, 88.5, 14.0, 96.5, baseline_y=96.5, font_size=8.0, font_name="CMSY8"),
            _g("cs_4", "4", 14.2, 90.5, 17.5, 96.5, baseline_y=96.5, font_size=6.0, font_name="CMR6"),
        ]
        same_y_ctx = (
            _g("sy0", "a", 20.0, 86.5, 25.0, 96.5, baseline_y=96.5, font_size=10.0),
        )
        res_clip0 = build_expression_for_region(_make_region(clipped_sub, line_context_glyphs=()), 10.0, 612.0)
        res_clip1 = build_expression_for_region(_make_region(clipped_sub, line_context_glyphs=same_y_ctx), 10.0, 612.0)
        self.assertEqual(res_clip0.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_clip1.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_clip0.expression)
        self.assertIsNone(res_clip1.expression)

        # 5. Area 1C unary -x and G1C_082 K_p + P regressions remain ACCEPTED
        um = [
            _g("um0", "-", 0.0, 90.0, 4.0, 100.0, baseline_y=100.0, font_size=10.0),
            _g("umx", "x", 5.0, 90.0, 10.0, 100.0, baseline_y=100.0, font_size=10.0, font_name="CMMI10"),
        ]
        self.assertEqual(build_expression_for_region(_make_region(um), 10.0, 612.0).outcome, DecisionOutcome.ACCEPTED.value)


if __name__ == "__main__":
    unittest.main()

"""Stage 16 C1 unit tests: publisher-italic single-letter variable+script inline seeding."""

from __future__ import annotations

from pathlib import Path
import unittest

import pymupdf as fitz

from processors.math_extraction_poc.builder import (
    extract_math_from_normalized_page,
    extract_math_from_page,
)
from processors.math_extraction_poc.geometry import (
    _extract_inline_regions_from_band,
    detect_math_regions,
)
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
)
from processors.math_extraction_poc.publisher_italic_seed import (
    has_font_name_italic_evidence,
)
from processors.math_ir import ScriptNode, SymbolNode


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
    font_name: str = "Minion-Regular",
    font_flags: int = 0,
    block_id: str | None = "blk_1",
    explicit_space_before: bool = False,
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x1, y1),
        baseline_y=y1 if baseline_y is None else baseline_y,
        font_size=font_size,
        font_name=font_name,
        font_flags=font_flags,
        page_number=1,
        reading_order=0,
        line_dir=(1.0, 0.0),
        block_id=block_id,
        explicit_space_before=explicit_space_before,
    )


def _add_word(
    glyphs: list[GlyphBox],
    word: str,
    start_x: float,
    *,
    baseline_y: float = 100.0,
    font_size: float = 10.0,
    font_name: str = "Minion-Regular",
    font_flags: int = 0,
    first_space: bool = False,
    prefix: str = "w",
    block_id: str = "blk_1",
) -> float:
    x = start_x
    for i, ch in enumerate(word):
        glyphs.append(
            _g(
                f"{prefix}_{len(glyphs)}",
                ch,
                x,
                baseline_y - 0.8 * font_size,
                x + 0.48 * font_size,
                baseline_y + 0.2 * font_size,
                baseline_y=baseline_y,
                font_size=font_size,
                font_name=font_name,
                font_flags=font_flags,
                block_id=block_id,
                explicit_space_before=(first_space and i == 0),
            )
        )
        x += 0.50 * font_size
    return x


def _make_norm_page(glyphs: list[GlyphBox], *, body_fs: float = 10.0) -> NormalizedPageGeometry:
    ordered = []
    for idx, g in enumerate(glyphs):
        ordered.append(
            GlyphBox(
                glyph_id=f"p1_g{idx:05d}",
                text=g.text,
                bbox=g.bbox,
                baseline_y=g.baseline_y,
                font_size=g.font_size,
                font_name=g.font_name,
                font_flags=g.font_flags,
                page_number=1,
                reading_order=idx,
                line_dir=(1.0, 0.0),
                block_id=g.block_id,
                explicit_space_before=g.explicit_space_before,
            )
        )
    return NormalizedPageGeometry(
        metadata=PageGeometryMetadata(
            page_number=1,
            rotation=0,
            mediabox=(0.0, 0.0, 612.0, 792.0),
            cropbox=(0.0, 0.0, 612.0, 792.0),
            page_rect=(0.0, 0.0, 612.0, 792.0),
            cropbox_offset=(0.0, 0.0),
            normalized_angle=0,
            body_font_size=body_fs,
            column_gutter_x=None,
            column_count=1,
        ),
        glyphs=tuple(ordered),
        vector_lines=(),
    )


def _prose_wrapped_term(
    base_char: str,
    script_chars: list[tuple[str, str]],
    *,
    left_word: str = "Let",
    right_word: str = "be",
    left_punct: str = "",
    right_punct: str = "",
    base_font: str = "ABCDEF+Minion-Italic",
    script_font: str = "ABCDEF+Minion-Italic",
    base_flags: int = 0,
    left_word_font: str = "Minion-Regular",
    right_word_font: str = "Minion-Regular",
    left_space: bool = True,
    right_space: bool = True,
    script_kind: str = "sub",
    script_ratio: float = 0.72,
    omit_left: bool = False,
    omit_right: bool = False,
) -> list[GlyphBox]:
    glyphs: list[GlyphBox] = []
    x = 50.0
    if not omit_left and left_word:
        x = _add_word(glyphs, left_word, x, font_name=left_word_font, prefix="lw")
        if left_space and not left_punct:
            x += 3.2
    if left_punct:
        if left_space:
            x += 3.2
        glyphs.append(
            _g(
                f"lp_{len(glyphs)}",
                left_punct,
                x,
                91.0,
                x + 3.0,
                102.0,
                baseline_y=100.0,
                font_name="Minion-Regular",
                explicit_space_before=left_space,
            )
        )
        x += 3.2
        left_space = False

    bx = x
    glyphs.append(
        _g(
            "base",
            base_char,
            bx,
            91.5,
            bx + 5.0,
            101.0,
            baseline_y=100.0,
            font_size=10.0,
            font_name=base_font,
            font_flags=base_flags,
            explicit_space_before=(left_space and not omit_left),
        )
    )
    sx = bx + 5.1
    s_fs = 10.0 * script_ratio
    s_base = 102.2 if script_kind == "sub" else 96.5
    for idx, (sch, s_role) in enumerate(script_chars):
        cur_base = 102.2 if s_role == "sub" else 96.5
        if s_role != script_kind:
            # dual-script overlaps horizontally over base right edge
            sg_x = bx + 5.1
        else:
            sg_x = sx
        glyphs.append(
            _g(
                f"sg_{idx}",
                sch,
                sg_x,
                cur_base - 0.75 * s_fs,
                sg_x + 3.5,
                cur_base + 0.15 * s_fs,
                baseline_y=cur_base,
                font_size=s_fs,
                font_name=script_font,
            )
        )
        if s_role == script_kind:
            sx = sg_x + 3.6
            s_base = cur_base

    rx = sx
    if right_punct:
        for ch in right_punct:
            glyphs.append(
                _g(
                    f"rp_{len(glyphs)}",
                    ch,
                    rx,
                    92.0,
                    rx + 2.8,
                    102.0,
                    baseline_y=100.0,
                    font_name="Minion-Regular",
                )
            )
            rx += 3.0
    if not omit_right and right_word:
        if right_space:
            rx += 3.2
        _add_word(
            glyphs,
            right_word,
            rx,
            font_name=right_word_font,
            first_space=right_space,
            prefix="rw",
        )
    return glyphs


class Stage16C1PublisherItalicTests(unittest.TestCase):
    def test_01_font_name_italic_evidence_ignores_flags(self) -> None:
        for positive in (
            "Times-Italic",
            "ABCDEF+Minion-Italic",
            "FormataBQ-Italic",
            "Sabon-Italic",
            "XYZT+MinionPro-It",
            "AdvOT46d0f62d.I",
            "CMTI10",
            "NimbusRomNo9L-ReguItal",
            "Helvetica-Oblique",
            "TimesNewRomanPS-ItalicMT",
        ):
            self.assertTrue(has_font_name_italic_evidence(positive), positive)

        for negative in (
            "Times-Roman",
            "Calibri",
            "Calibri-Bold",
            "BitstreamVeraSans",
            "Cambria",
            "MinionPro-Regular",
            "FormataBQ-Regular",
            "ArialMT",
            "CMMI10",
            "CMSY10",
            "AdvPi2",
            "",
        ):
            self.assertFalse(has_font_name_italic_evidence(negative), negative)

    def test_02_standalone_and_bounded_positive_terms_exact(self) -> None:
        cases = [
            ("X", [("i", "sub")], "sub", "X_i", "", ""),
            ("t", [("0", "sub")], "sub", "t_0", "", ""),
            ("x", [("y", "sup")], "sup", "x^y", "", ""),
            ("S", [("1", "sub")], "sub", "S_1", "", ","),
            ("n", [("2", "sup")], "sup", "n^2", "O(", ")"),
        ]
        for base_ch, scripts, kind, expected_typst, l_punct, r_punct in cases:
            if l_punct == "O(":
                # Explicit O(n^2) bounded test
                glyphs: list[GlyphBox] = []
                x = _add_word(glyphs, "takes", 50.0)
                x += 3.2
                glyphs.append(_g("O", "O", x, 91.5, x + 6.0, 101.0, baseline_y=100.0, font_name="Times-Italic", explicit_space_before=True))
                x += 6.1
                glyphs.append(_g("op", "(", x, 91.0, x + 3.0, 102.0, baseline_y=100.0))
                x += 3.1
                glyphs.append(_g("n", "n", x, 92.0, x + 4.8, 100.5, baseline_y=100.0, font_name="Times-Italic"))
                x += 4.9
                glyphs.append(_g("2", "2", x, 90.5, x + 3.5, 97.5, baseline_y=96.5, font_size=7.2, font_name="Times-Roman"))
                x += 3.6
                glyphs.append(_g("cl", ")", x, 91.0, x + 3.0, 102.0, baseline_y=100.0))
                x += 6.2
                _add_word(glyphs, "time", x, first_space=True)
            else:
                glyphs = _prose_wrapped_term(
                    base_ch,
                    scripts,
                    left_punct=l_punct,
                    right_punct=r_punct,
                    script_kind=kind,
                )
            res = extract_math_from_normalized_page(_make_norm_page(glyphs))
            accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
            self.assertEqual(len(accepted), 1, f"{expected_typst}: {res.regions}")
            self.assertEqual(accepted[0].typst_output, expected_typst)
            self.assertIsNotNone(accepted[0].expression)
            self.assertIsInstance(accepted[0].expression.root, ScriptNode)
            self.assertIsInstance(accepted[0].expression.root.base, SymbolNode)

    def test_03_offband_script_glyph_reattached_and_built(self) -> None:
        # High superscript glyph displaced enough vertically to form a separate horizontal band
        glyphs: list[GlyphBox] = []
        x = _add_word(glyphs, "complexity", 50.0) + 3.2
        glyphs.append(_g("base", "x", x, 91.5, x + 5.0, 101.0, baseline_y=100.0, font_name="Minion-Italic", explicit_space_before=True))
        x += 5.1
        # Off-band high superscript (`cy` ~ 93.8 while band median `cy` ~ 96.5 -> separate horizontal band in some layouts; force high rise = 7.0pt)
        glyphs.append(_g("sup", "2", x, 87.5, x + 3.6, 94.5, baseline_y=93.0, font_size=7.0, font_name="Minion-Regular"))
        x += 6.8
        _add_word(glyphs, "holds", x, first_space=True)

        res = extract_math_from_normalized_page(_make_norm_page(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "x^2")

    def test_04_font_flags_only_and_bare_italic_rejected(self) -> None:
        # Font flags bit 2 set, upright font name -> MUST NOT seed
        g_flags_only = _prose_wrapped_term("X", [("i", "sub")], base_font="Minion-Regular", base_flags=2)
        res1 = extract_math_from_normalized_page(_make_norm_page(g_flags_only))
        self.assertEqual([r for r in res1.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Bare italic variable without script -> MUST NOT seed
        g_bare: list[GlyphBox] = []
        x = _add_word(g_bare, "value", 50.0) + 3.2
        g_bare.append(_g("x", "x", x, 91.5, x + 5.0, 101.0, baseline_y=100.0, font_name="Times-Italic", explicit_space_before=True))
        _add_word(g_bare, "is", x + 8.5, first_space=True)
        res2 = extract_math_from_normalized_page(_make_norm_page(g_bare))
        self.assertEqual([r for r in res2.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_05_multi_letter_base_and_ordinal_and_dual_script_and_signed_rejected(self) -> None:
        # Multi-letter italic variable ab_1 -> rejected
        g_multi = _prose_wrapped_term("b", [("1", "sub")], left_word="a", left_word_font="Times-Italic", left_space=False)
        res_m = extract_math_from_normalized_page(_make_norm_page(g_multi))
        self.assertEqual([r for r in res_m.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Ordinal n^th (multi-letter superscript) -> rejected
        g_ord = _prose_wrapped_term("n", [("t", "sup"), ("h", "sup")], script_kind="sup")
        res_o = extract_math_from_normalized_page(_make_norm_page(g_ord))
        self.assertEqual([r for r in res_o.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Dual script X_i^2 in publisher italic -> rejected (Spec Correction #3 single-script only)
        g_dual = _prose_wrapped_term("X", [("i", "sub"), ("2", "sup")], script_kind="sub")
        res_d = extract_math_from_normalized_page(_make_norm_page(g_dual))
        self.assertEqual([r for r in res_d.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Signed exponent x^-2 -> NOT seeded by C1 (Stage 15 C5a territory)
        g_signed = _prose_wrapped_term("x", [("\u2212", "sup"), ("2", "sup")], script_kind="sup")
        res_s = extract_math_from_normalized_page(_make_norm_page(g_signed))
        self.assertEqual([r for r in res_s.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_06_boundary_table_delimiters_punct_and_line_edges(self) -> None:
        # Unmatched delimiter `(x_1 is` -> no seed
        g_unmatched = _prose_wrapped_term("x", [("1", "sub")], left_punct="(")
        res_u = extract_math_from_normalized_page(_make_norm_page(g_unmatched))
        self.assertEqual([r for r in res_u.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Matched delimiters `(x_1)` -> seeded as x_1
        g_matched = _prose_wrapped_term("x", [("1", "sub")], left_punct="(", right_punct=")")
        res_m = extract_math_from_normalized_page(_make_norm_page(g_matched))
        acc_m = [r for r in res_m.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_m), 1)
        self.assertEqual(acc_m[0].typst_output, "x_1")

        # Glued comma `S_1,2` -> no seed
        g_glued_comma = _prose_wrapped_term("S", [("1", "sub")], right_punct=",", right_word="2", right_space=False)
        res_gc = extract_math_from_normalized_page(_make_norm_page(g_glued_comma))
        self.assertEqual([r for r in res_gc.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Prose-trailing period `We have t_0.` -> seeded as t_0
        g_trail_dot: list[GlyphBox] = []
        tx = _add_word(g_trail_dot, "We", 50.0) + 3.2
        tx = _add_word(g_trail_dot, "have", tx, first_space=True) + 3.2
        g_trail_dot.append(_g("t_b", "t", tx, 91.5, tx + 5.0, 101.0, baseline_y=100.0, font_name="ABCDEF+Minion-Italic", explicit_space_before=True))
        g_trail_dot.append(_g("t_s", "0", tx + 5.1, 96.8, tx + 8.6, 103.3, baseline_y=102.2, font_size=7.2, font_name="ABCDEF+Minion-Italic"))
        g_trail_dot.append(_g("t_p", ".", tx + 8.7, 92.0, tx + 11.5, 102.0, baseline_y=100.0, font_name="Minion-Regular"))
        res_td = extract_math_from_normalized_page(_make_norm_page(g_trail_dot))
        acc_td = [r for r in res_td.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_td), 1)
        self.assertEqual(acc_td[0].typst_output, "t_0")

        # Isolated single-term inline band (both line_start & line_end) -> no inline seed
        g_isolated = _prose_wrapped_term("X", [("i", "sub")], omit_left=True, omit_right=True)
        np_iso = _make_norm_page(g_isolated)
        inl_iso, _ = _extract_inline_regions_from_band(np_iso.glyphs, np_iso.glyphs, 10.0, 0, 1, 1)
        self.assertEqual(inl_iso, [])

        # Line-start with right prose -> seeded as X_i
        g_lstart = _prose_wrapped_term("X", [("i", "sub")], omit_left=True, right_word="denotes the vector")
        res_ls = extract_math_from_normalized_page(_make_norm_page(g_lstart))
        acc_ls = [r for r in res_ls.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_ls), 1)
        self.assertEqual(acc_ls[0].typst_output, "X_i")

        # Line-end with left prose -> seeded as X_i
        g_lend = _prose_wrapped_term("X", [("i", "sub")], left_word="denotes the vector", omit_right=True)
        res_le = extract_math_from_normalized_page(_make_norm_page(g_lend))
        acc_le = [r for r in res_le.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_le), 1)
        self.assertEqual(acc_le[0].typst_output, "X_i")

        # Line-start after prior-line trailing hyphen -> no seed
        g_hyphen_wrap: list[GlyphBox] = []
        hx = _add_word(g_hyphen_wrap, "inter", 50.0, baseline_y=84.0, font_name="Times-Italic")
        g_hyphen_wrap.append(_g("hyph", "-", hx, 76.0, hx + 3.0, 85.0, baseline_y=84.0, font_name="Times-Italic"))
        nx = 50.0
        g_hyphen_wrap.append(_g("base_x", "x", nx, 91.5, nx + 5.0, 101.0, baseline_y=100.0, font_name="Times-Italic"))
        g_hyphen_wrap.append(_g("sub_1", "1", nx + 5.1, 96.5, nx + 8.6, 103.5, baseline_y=102.2, font_size=7.2, font_name="Times-Italic"))
        _add_word(g_hyphen_wrap, "follows", nx + 12.0, baseline_y=100.0, first_space=True)
        res_hw = extract_math_from_normalized_page(_make_norm_page(g_hyphen_wrap))
        self.assertEqual([r for r in res_hw.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_07_guard_c_footnote_emphasis_caption_and_unit_rejected(self) -> None:
        # Single-letter prose word footnote `a^1`, `I^2` -> rejected
        for ch in ("a", "A", "I"):
            g_fn = _prose_wrapped_term(ch, [("1", "sup")], script_kind="sup")
            res_fn = extract_math_from_normalized_page(_make_norm_page(g_fn))
            self.assertEqual([r for r in res_fn.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [], ch)

        # All-italic prose sentence footnote (`emphasis y^1 word`) -> rejected
        g_emp = _prose_wrapped_term(
            "y",
            [("1", "sup")],
            left_word="emphasis",
            right_word="quote",
            left_word_font="Times-Italic",
            right_word_font="Times-Italic",
            script_kind="sup",
        )
        res_emp = extract_math_from_normalized_page(_make_norm_page(g_emp))
        self.assertEqual([r for r in res_emp.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Caption label `Figure A_1` -> rejected
        g_cap = _prose_wrapped_term("A", [("1", "sub")], left_word="Figure", right_word="shows", script_kind="sub")
        res_cap = extract_math_from_normalized_page(_make_norm_page(g_cap))
        self.assertEqual([r for r in res_cap.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # Physical unit `10 m^2` in italic -> rejected
        g_unit = _prose_wrapped_term("m", [("2", "sup")], left_word="10", right_word="area", script_kind="sup")
        res_unit = extract_math_from_normalized_page(_make_norm_page(g_unit))
        self.assertEqual([r for r in res_unit.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_08_existing_math_font_region_on_same_line_untouched(self) -> None:
        glyphs: list[GlyphBox] = []
        x = _add_word(glyphs, "For", 50.0) + 3.2
        glyphs.append(_g("x_it", "x", x, 91.5, x + 5.0, 101.0, baseline_y=100.0, font_name="Times-Italic", explicit_space_before=True))
        x += 5.1
        glyphs.append(_g("i_sub", "i", x, 96.5, x + 3.0, 103.5, baseline_y=102.2, font_size=7.0, font_name="Times-Italic"))
        x += 6.5
        x = _add_word(glyphs, "and", x, first_space=True) + 3.2
        # Existing math-font expression y = z
        glyphs.append(_g("y_m", "y", x, 91.5, x + 5.0, 101.0, baseline_y=100.0, font_name="CMMI10", explicit_space_before=True))
        x += 7.0
        glyphs.append(_g("eq_m", "=", x, 93.0, x + 6.0, 99.0, baseline_y=100.0, font_name="CMR10"))
        x += 8.0
        glyphs.append(_g("z_m", "z", x, 91.5, x + 5.0, 101.0, baseline_y=100.0, font_name="CMMI10"))
        res = extract_math_from_normalized_page(_make_norm_page(glyphs))
        accepted = sorted(r.typst_output or "" for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value)
        self.assertEqual(accepted, ["x_i", "y = z"])

    def test_09_raw_dual_script_across_blocks_and_owned_bands_rejected(self) -> None:
        # Cross-block / different-band subscript `k` under superscript `H` or `T` (BM_C1_CAND_001/002 pattern)
        for sup_ch in ("H", "T"):
            glyphs: list[GlyphBox] = []
            x = _add_word(glyphs, "term", 50.0, baseline_y=100.0) + 3.2
            bx = x
            glyphs.append(_g("A", "A", bx, 91.5, bx + 7.2, 101.0, baseline_y=100.0, font_size=10.0, font_name="URWPalladioL-Ital", block_id="blk_top", explicit_space_before=True))
            # Superscript H/T in same band, upright publisher font
            glyphs.append(_g("sup", sup_ch, bx + 7.3, 89.5, bx + 13.5, 97.0, baseline_y=96.0, font_size=7.5, font_name="URWPalladioL-Roma", block_id="blk_top"))
            # Subscript k in DIFFERENT block and vertically separated enough to simulate different band/ownership
            glyphs.append(_g("sub", "k", bx + 7.3, 97.5, bx + 10.6, 105.0, baseline_y=104.0, font_size=7.5, font_name="URWPalladioL-Ital", block_id="blk_other"))
            _add_word(glyphs, "note", bx + 17.0, baseline_y=100.0, first_space=True)

            np = _make_norm_page(glyphs)
            # Test directly with is_owned_other_fn hiding `sub` k from normal candidate list!
            sub_gid = [g.glyph_id for g in np.glyphs if g.text == "k"][0]
            band_top = [g for g in np.glyphs if g.glyph_id != sub_gid]
            from processors.math_extraction_poc.publisher_italic_seed import extract_publisher_italic_inline_candidates
            from processors.math_extraction_poc.geometry import _select_same_line_context_glyphs
            cands, _ = extract_publisher_italic_inline_candidates(
                band_top,
                np.glyphs,
                barriers=set(),
                all_prose_barrier_ids=set(),
                consumed_ids={sub_gid},
                band_fs=10.0,
                line_word_space=3.2,
                page_number=1,
                column_index=0,
                start_seq=1,
                is_owned_other_fn=lambda g: g.glyph_id == sub_gid,
                select_line_context_fn=_select_same_line_context_glyphs,
            )
            self.assertEqual(cands, [], f"Silent subscript drop for A_k^{sup_ch} must fail-closed")

    def test_10_display_fraction_numerator_partial_split_blocked_while_prose_preserved(self) -> None:
        from processors.math_extraction_poc.publisher_italic_seed import extract_publisher_italic_inline_candidates
        from processors.math_extraction_poc.geometry import _select_same_line_context_glyphs

        # Simulated numerator band [A_k, +, A_k^H] directly above display fraction bars
        glyphs: list[GlyphBox] = []
        bx = 248.0
        glyphs.append(_g("A1", "A", bx, 603.4, bx + 7.2, 613.4, baseline_y=610.7, font_size=10.0, font_name="URWPalladioL-Ital", explicit_space_before=True))
        glyphs.append(_g("k1", "k", bx + 7.3, 607.2, bx + 10.6, 614.8, baseline_y=612.8, font_size=7.5, font_name="URWPalladioL-Ital"))
        bx2 = 293.0
        glyphs.append(_g("A2", "A", bx2, 601.1, bx2 + 7.2, 611.1, baseline_y=608.4, font_size=10.0, font_name="URWPalladioL-Ital", explicit_space_before=True))
        glyphs.append(_g("H2", "H", bx2 + 7.3, 599.4, bx2 + 13.5, 607.0, baseline_y=604.8, font_size=7.5, font_name="URWPalladioL-Roma"))
        np = _make_norm_page(glyphs)
        vl1 = VectorLine(line_id="vl1", bbox=(238.0, 614.8, 270.0, 614.8), stroke_width=0.5, page_number=1, orientation="horizontal")
        vl2 = VectorLine(line_id="vl2", bbox=(284.0, 614.8, 316.0, 614.8), stroke_width=0.5, page_number=1, orientation="horizontal")
        active_bars = {"vl1": (vl1, 35, (np.glyphs[0],)), "vl2": (vl2, 35, (np.glyphs[2],))}
        cands, _ = extract_publisher_italic_inline_candidates(
            np.glyphs,
            np.glyphs,
            barriers=set(),
            all_prose_barrier_ids=set(),
            consumed_ids=set(),
            band_fs=10.0,
            line_word_space=3.2,
            page_number=1,
            column_index=0,
            start_seq=1,
            is_owned_other_fn=lambda g: False,
            select_line_context_fn=_select_same_line_context_glyphs,
            active_frac_bars=active_bars,
            band_is_prose={34: True, 35: False},
        )
        self.assertEqual(cands, [])

        # Clean prose terms r_k and A_k away from display fraction bars remain preserved
        prose_g = _prose_wrapped_term("r", [("k", "sub")], left_word="where", right_word="denotes", font_name="URWPalladioL-Ital") if False else None
        pg: list[GlyphBox] = []
        px = _add_word(pg, "where", 50.0) + 3.2
        pg.append(_g("r_b", "r", px, 91.5, px + 5.0, 101.0, baseline_y=100.0, font_name="URWPalladioL-Ital", explicit_space_before=True))
        pg.append(_g("k_s", "k", px + 5.1, 96.5, px + 8.5, 103.5, baseline_y=102.2, font_size=7.4, font_name="URWPalladioL-Ital"))
        _add_word(pg, "denotes", px + 12.0, first_space=True)
        res_clean = extract_math_from_normalized_page(_make_norm_page(pg))
        acc_clean = [r for r in res_clean.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in acc_clean], ["r_k"])

    def test_11_bm_loc03_p17_real_page_dual_script_and_fraction_guard(self) -> None:
        pdf_path = Path("/data/data/com.termux/files/home/storage/downloads/sensors-20-04799.pdf")
        if not pdf_path.exists():
            self.skipTest("Benchmark PDF sensors-20-04799.pdf not available locally")
        with fitz.open(str(pdf_path)) as doc:
            res = extract_math_from_page(doc[16], page_number=17)
        c1_accepted = [
            r.typst_output
            for r in res.regions
            if r.outcome == DecisionOutcome.ACCEPTED.value
            and any(d.candidate_type == "publisher_italic_inline_seed" for d in r.decisions)
        ]
        # BM_C1_CAND_001 (A^H), BM_C1_CAND_002 (A^T), and BM_C1_CAND_003 (numerator A_k) MUST NOT seed;
        # Clean prose r_k and A_k MUST both remain accepted.
        self.assertEqual(c1_accepted, ["r_k", "A_k"])
        all_accepted_typst = {r.typst_output for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value}
        self.assertIn("d_k = r_k^T dot.op C dot.op r_k", all_accepted_typst)
        self.assertNotIn("A^H", all_accepted_typst)
        self.assertNotIn("A^T", all_accepted_typst)


if __name__ == "__main__":
    unittest.main()

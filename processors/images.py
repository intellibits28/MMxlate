"""Image and vector figure extraction for PDF pages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF


_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Diagram|Chart|Scheme|Plate|Illustration)\s+\d+",
    re.IGNORECASE,
)

# Extensions natively and reliably supported by Typst without colorspace issues
_TYPST_SAFE_RASTER_EXTS = {"png", "jpg", "jpeg"}


@dataclass
class ExtractedImage:
    """Represents a raster or cropped vector visual asset extracted from a PDF page."""

    asset_path: str
    page_number: int
    bbox: list[float]
    width: int
    height: int
    aspect_ratio: float
    source_type: str  # "raster" | "vector_crop"
    xref: int | None = None
    linked_caption_text: str | None = None
    linked_caption_bbox: list[float] | None = None
    composited_xrefs: list[int] | None = None


@dataclass
class ExtractedIcon:
    """Represents a small inline UI icon (12–26pt) aligned next to text/card lines."""

    asset_path: str
    page_number: int
    bbox: list[float]
    width: int
    height: int
    pt_width: float
    pt_height: float
    xref: int | None = None


def _rect_iou(a: list[float], b: list[float]) -> float:
    """Compute intersection-over-union of two `[x0, y0, x1, y1]` bboxes."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _bbox_overlap_ratio(a: list[float], b: list[float]) -> float:
    """Compute intersection area divided by area of bbox `a`."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _is_uniform_pixmap(pix: fitz.Pixmap) -> bool:
    """Detect solid-color single-tone rectangles (e.g. decorative background fills)."""
    samples = pix.samples
    if not samples or pix.width <= 0 or pix.height <= 0:
        return True
    stride = pix.n
    if stride <= 0 or len(samples) < stride:
        return True
    # Sample up to 64 evenly distributed pixels for fast uniformity detection
    total_pixels = pix.width * pix.height
    step = max(1, total_pixels // 64)
    first = samples[:stride]
    for p_idx in range(0, total_pixels, step):
        off = p_idx * stride
        if samples[off : off + stride] != first:
            return False
    return True


def _save_raster_xref(
    doc: fitz.Document,
    xref: int,
    out_stem: Path,
) -> tuple[Path, int, int] | None:
    """Extract a raster image xref cleanly into a Typst-compatible PNG or JPEG."""
    try:
        info = doc.extract_image(xref)
    except Exception:
        info = None

    if info and info.get("image"):
        ext = str(info.get("ext", "")).lower()
        smask = int(info.get("smask", 0) or 0)
        colorspace = int(info.get("colorspace", 0) or 0)
        width = int(info.get("width", 0) or 0)
        height = int(info.get("height", 0) or 0)

        # Direct copy only if RGB/Gray PNG/JPEG with no separate soft-mask (alpha) xref
        # colorspace: 1=Gray, 3=RGB, 4=CMYK (CMYK JPEGs can invert/fail in Typst)
        if ext in _TYPST_SAFE_RASTER_EXTS and smask == 0 and colorspace in (1, 3):
            out_path = out_stem.with_suffix(f".{ext}")
            out_path.write_bytes(info["image"])
            # Quickly verify it is not a solid uniform decoration via Pixmap if tiny
            if width * height <= 250_000:
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if _is_uniform_pixmap(pix):
                        out_path.unlink(missing_ok=True)
                        return None
                except Exception:
                    pass
            return out_path, width, height

    # Fallback / conversion via fitz.Pixmap (handles CMYK, JPX, JBIG2, SMask alpha)
    try:
        base_pix = fitz.Pixmap(doc, xref)
        smask_xref = 0
        if info:
            smask_xref = int(info.get("smask", 0) or 0)

        if smask_xref > 0:
            try:
                mask_pix = fitz.Pixmap(doc, smask_xref)
                if base_pix.n - base_pix.alpha > 3:
                    base_pix = fitz.Pixmap(fitz.csRGB, base_pix)
                pix = fitz.Pixmap(base_pix, mask_pix)
            except Exception:
                pix = fitz.Pixmap(fitz.csRGB, base_pix) if base_pix.n - base_pix.alpha > 3 else base_pix
        else:
            if base_pix.colorspace is None or base_pix.n - base_pix.alpha > 3:
                pix = fitz.Pixmap(fitz.csRGB, base_pix)
            else:
                pix = base_pix

        if _is_uniform_pixmap(pix):
            return None

        out_path = out_stem.with_suffix(".png")
        pix.save(str(out_path))
        return out_path, pix.width, pix.height
    except Exception:
        return None


def _pixmap_for_xref_rgba(doc: fitz.Document, xref: int) -> Any | None:
    """Load an image xref (with its SMask alpha channel if present) as a Pillow RGBA Image."""
    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        info = doc.extract_image(xref)
    except Exception:
        info = None

    try:
        base_pix = fitz.Pixmap(doc, xref)
        smask_xref = int(info.get("smask", 0) or 0) if info else 0
        if smask_xref > 0:
            try:
                mask_pix = fitz.Pixmap(doc, smask_xref)
                if base_pix.colorspace is None or base_pix.n - base_pix.alpha > 3:
                    base_pix = fitz.Pixmap(fitz.csRGB, base_pix)
                elif base_pix.alpha:
                    base_pix = fitz.Pixmap(base_pix, 0)
                pix = fitz.Pixmap(base_pix, mask_pix)
            except Exception:
                pix = fitz.Pixmap(fitz.csRGB, base_pix) if (base_pix.n - base_pix.alpha > 3) else base_pix
        else:
            if base_pix.colorspace is None or base_pix.n - base_pix.alpha > 3:
                pix = fitz.Pixmap(fitz.csRGB, base_pix)
            else:
                pix = base_pix

        if pix.alpha:
            if pix.n >= 4:
                return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
            return Image.frombytes("LA", (pix.width, pix.height), pix.samples).convert("RGBA")
        if pix.n == 3:
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("RGBA")
        if pix.n == 1:
            return Image.frombytes("L", (pix.width, pix.height), pix.samples).convert("RGBA")
        rgb_pix = fitz.Pixmap(fitz.csRGB, pix)
        return Image.frombytes("RGB", (rgb_pix.width, rgb_pix.height), rgb_pix.samples).convert("RGBA")
    except Exception:
        return None


def _composite_raster_stack(
    doc: fitz.Document,
    stack: list[dict[str, Any]],
    out_stem: Path,
) -> tuple[Path, int, int, list[int]] | None:
    """Alpha-composite overlapping raster + translucent scrim layers into one clean PNG."""
    try:
        from PIL import Image
    except ImportError:
        saved = _save_raster_xref(doc, int(stack[0]["xref"]), out_stem)
        if saved is None:
            return None
        p, w, h = saved
        return p, w, h, [int(it["xref"]) for it in stack]

    base_xref = int(stack[0]["xref"])
    canvas = _pixmap_for_xref_rgba(doc, base_xref)
    if canvas is None:
        return None

    xrefs = [base_xref]
    for overlay_item in stack[1:]:
        oxref = int(overlay_item["xref"])
        xrefs.append(oxref)
        ov = _pixmap_for_xref_rgba(doc, oxref)
        if ov is None:
            continue
        # Only composite layers carrying transparency (translucent gradient/scrim overlays);
        # opaque same-bbox duplicates would erase the underlying hero photo.
        alpha_extrema = ov.getchannel("A").getextrema()
        if alpha_extrema[0] >= 255:
            continue
        if ov.size != canvas.size:
            ov = ov.resize(canvas.size, Image.Resampling.LANCZOS)
        canvas = Image.alpha_composite(canvas, ov)

    # Check non-uniformity before saving (sample up to 64 evenly distributed pixels)
    rgb = Image.new("RGB", canvas.size, (255, 255, 255))
    rgb.paste(canvas, mask=canvas.getchannel("A"))
    w, h = rgb.size
    first_px = rgb.getpixel((0, 0))
    cols = min(w, 8)
    rows = min(h, 8)
    is_uniform = True
    for r_i in range(rows):
        py = (r_i * h) // rows
        for c_i in range(cols):
            px = (c_i * w) // cols
            if rgb.getpixel((px, py)) != first_px:
                is_uniform = False
                break
        if not is_uniform:
            break
    if is_uniform:
        return None

    out_path = out_stem.with_suffix(".png")
    rgb.save(str(out_path), format="PNG")
    return out_path, w, h, xrefs


def _is_unstroked_white_fill(drawing: dict[str, Any]) -> bool:
    """Return True for pure/near-white unstroked fill rectangles (e.g. Slide/Figma canvases)."""
    if drawing.get("color") is not None:
        return False
    if drawing.get("type") != "f":
        return False
    fill_opacity = drawing.get("fill_opacity")
    if fill_opacity is not None and float(fill_opacity) <= 0.01:
        return True
    fill = drawing.get("fill")
    if fill is None:
        return True
    if isinstance(fill, (int, float)):
        return float(fill) >= 0.98
    if isinstance(fill, (tuple, list)) and len(fill) > 0:
        try:
            return all(float(c) >= 0.98 for c in fill)
        except (TypeError, ValueError):
            return False
    return False


def _intersect_rects(a: list[float], b: list[float]) -> list[float] | None:
    """Return closed intersection of two `[x0, y0, x1, y1]` rects, or None if disjoint."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 < x0 or y1 < y0:
        return None
    return [x0, y0, x1, y1]


def _is_diagram_container(
    cont: dict[str, Any],
    all_drawings: list[dict[str, Any]],
) -> tuple[bool, float]:
    """Classify a vector panel/card container as diagram/mockup vs plain text card.

    Returns `(is_diagram, max_internal_graphic_y1)`.
    """
    cb = cont["bbox"]
    cw, ch = cont["w"], cont["h"]
    plot_strokes = 0
    dots_or_rings = 0
    bars_or_subboxes = 0
    non_edge_internals = 0
    max_gfx_y1 = cb[1]

    for d in all_drawings:
        if d is cont:
            continue
        db = d["bbox"]
        dw, dh = d["w"], d["h"]
        if _rect_iou(cb, db) >= 0.85:
            continue
        cx = (db[0] + db[2]) / 2.0
        cy = (db[1] + db[3]) / 2.0
        if not ((cb[0] - 2.0 <= cx <= cb[2] + 2.0) and (cb[1] - 2.0 <= cy <= cb[3] + 2.0)):
            continue
        # Ignore thin edge accent bars (e.g. Slide 6 column headers) and full-width horizontal divider rules
        is_edge_stripe = (
            (dh <= 8.0 and dw >= cw * 0.70 and (db[1] - cb[1] <= 8.0 or cb[3] - db[3] <= 8.0))
            or (dw <= 8.0 and dh >= ch * 0.70 and (db[0] - cb[0] <= 8.0 or cb[2] - db[2] <= 8.0))
        )
        if is_edge_stripe:
            continue
        max_gfx_y1 = max(max_gfx_y1, db[3])
        is_divider_rule = dh <= 2.0 and len(d.get("items") or []) <= 1 and dw >= cw * 0.70
        if is_divider_rule:
            continue

        non_edge_internals += 1
        items = d.get("items") or []
        dtype = str(d.get("type") or "")
        has_curves = any(
            isinstance(it, (list, tuple)) and it and str(it[0]) == "c"
            for it in items
        )
        if dtype in ("s", "fs") and (
            (len(items) >= 2 and (dw >= 18.0 or dh >= 18.0))
            or (dw >= 18.0 and dh >= 18.0)
        ):
            plot_strokes += 1
        elif 4.0 <= dw <= 65.0 and 4.0 <= dh <= 65.0 and (len(items) >= 8 or (len(items) >= 4 and has_curves)):
            dots_or_rings += 1
        elif dw >= 12.0 and dh >= 6.0:
            bars_or_subboxes += 1

    is_diagram = (
        plot_strokes >= 1
        or dots_or_rings >= 2
        or bars_or_subboxes >= 3
        or (bars_or_subboxes >= 1 and non_edge_internals >= 3)
    )
    return is_diagram, max_gfx_y1


def _trim_diagram_prose_tail(
    page: fitz.Page,
    bbox: list[float],
    max_gfx_y1: float,
) -> list[float]:
    """Trim bottom prose legend lines out of a confirmed diagram container bbox."""
    if max_gfx_y1 <= bbox[1]:
        return list(bbox)
    keep_y1 = max_gfx_y1
    prose_starts: list[float] = []
    try:
        pdict = page.get_text("dict")
    except Exception:
        return list(bbox)

    lines_in_box: list[tuple[list[float], str]] = []
    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lbb = ln.get("bbox")
            if not lbb or len(lbb) != 4:
                continue
            lx = (float(lbb[0]) + float(lbb[2])) / 2.0
            ly = (float(lbb[1]) + float(lbb[3])) / 2.0
            if (bbox[0] - 2.0 <= lx <= bbox[2] + 2.0) and (bbox[1] - 2.0 <= ly <= bbox[3] + 2.0):
                txt = "".join(str(sp.get("text", "")) for sp in ln.get("spans", [])).strip()
                if txt:
                    lines_in_box.append(([float(lbb[0]), float(lbb[1]), float(lbb[2]), float(lbb[3])], txt))

    lines_in_box.sort(key=lambda item: (item[0][1], item[0][0]))
    for lb, txt in lines_in_box:
        if lb[1] < max_gfx_y1 - 4.0:
            continue
        is_short_tick = len(txt) <= 24 and lb[1] <= max_gfx_y1 + 42.0 and not txt.endswith((".", "။"))
        if is_short_tick:
            keep_y1 = max(keep_y1, lb[3])
        elif len(txt) >= 26 or len(txt.split()) >= 5:
            prose_starts.append(lb[1])

    if prose_starts:
        first_prose_y0 = min(prose_starts)
        if first_prose_y0 >= keep_y1 + 10.0:
            trimmed_y1 = min(bbox[3], keep_y1 + 12.0)
            if trimmed_y1 - bbox[1] >= 50.0:
                return [bbox[0], bbox[1], bbox[2], trimmed_y1]
    return list(bbox)


def _cluster_vector_drawings(
    page: fitz.Page,
    exclude_bboxes: list[list[float]],
    min_width_pt: float = 60.0,
    min_height_pt: float = 50.0,
    min_primitives: int = 8,
    merge_pad_pt: float = 8.0,
) -> list[list[float]]:
    """Cluster visible, clipped vector drawing primitives into candidate diagram/chart bboxes."""
    try:
        drawings = page.get_drawings(extended=True)
    except TypeError:
        try:
            drawings = page.get_drawings()
        except Exception:
            return []
    except Exception:
        return []
    if not drawings:
        return []

    page_rect = page.rect
    page_box = [float(page_rect.x0), float(page_rect.y0), float(page_rect.x1), float(page_rect.y1)]
    page_w = float(page_rect.width)
    page_h = float(page_rect.height)
    page_area = max(1.0, page_w * page_h)

    # Track nested PDF clipping paths (`type == "clip"`) by level so off-canvas / cropped
    # vector primitives never bleed outside their visible clip region, WITHOUT isolating nested
    # Form XObjects (such as Slide 9's shaded band `Tr58`) from their parent diagram container.
    clip_stack: list[tuple[int, list[float]]] = []
    visible_drawings: list[dict[str, Any]] = []
    clip_groups: dict[tuple[float, float, float, float], dict[str, Any]] = {}

    for d in drawings:
        dtype = d.get("type")
        lvl = int(d.get("level", 0) or 0)
        while clip_stack and clip_stack[-1][0] >= lvl:
            clip_stack.pop()

        if dtype == "clip":
            sc = d.get("scissor")
            if sc is not None:
                sc_box = [float(sc.x0), float(sc.y0), float(sc.x1), float(sc.y1)]
                parent_box = clip_stack[-1][1] if clip_stack else page_box
                eff = _intersect_rects(parent_box, sc_box)
                if eff is None:
                    eff = [0.0, 0.0, -1.0, -1.0]
                clip_stack.append((lvl, eff))
            continue
        if dtype == "group":
            continue

        # Skip pure/near-white unstroked canvas background rectangles
        if _is_unstroked_white_fill(d):
            continue

        rect = d.get("rect")
        if rect is None:
            continue
        r: list[float] | None = [float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)]

        # Intersect with per-drawing scissor (if present), active clip stack, and page.rect
        d_sc = d.get("scissor")
        if d_sc is not None and r is not None:
            r = _intersect_rects(r, [float(d_sc.x0), float(d_sc.y0), float(d_sc.x1), float(d_sc.y1)])
        active_clip = clip_stack[-1][1] if clip_stack else None
        if active_clip is not None and r is not None:
            r = _intersect_rects(r, active_clip)
        if r is not None:
            r = _intersect_rects(r, page_box)
        if r is None:
            continue

        w = r[2] - r[0]
        h = r[3] - r[1]
        if (w * h) / page_area > 0.85 or (w > page_w * 0.94 and h > page_h * 0.90):
            continue
        if w <= 0.2 and h <= 0.2:
            continue
        if h < 2.0 and w > page_w * 0.45 and (r[1] < page_h * 0.14 or r[3] > page_h * 0.86):
            continue
        if h < 2.0 and w > page_w * 0.65:
            continue

        ckey: tuple[float, float, float, float] | None = None
        if active_clip is not None:
            cw = active_clip[2] - active_clip[0]
            ch = active_clip[3] - active_clip[1]
            if min_width_pt <= cw <= page_w * 0.92 and min_height_pt <= ch <= page_h * 0.78:
                ckey = (
                    round(active_clip[0], 1),
                    round(active_clip[1], 1),
                    round(active_clip[2], 1),
                    round(active_clip[3], 1),
                )
                grp = clip_groups.get(ckey)
                if grp is None:
                    clip_groups[ckey] = {"clip_bbox": list(active_clip), "count": 1}
                else:
                    grp["count"] += 1

        visible_drawings.append(
            {
                "bbox": r,
                "w": w,
                "h": h,
                "type": str(dtype or ""),
                "items": d.get("items") or [],
                "fill": d.get("fill"),
                "color": d.get("color"),
                "clip_key": ckey,
            }
        )

    # 1. Container-level Diagram-vs-Text-Card classification
    raw_containers = [
        vd
        for vd in visible_drawings
        if vd["w"] >= 100.0
        and vd["h"] >= 80.0
        and (vd["fill"] is not None or vd["color"] is not None)
        and not any(_bbox_overlap_ratio(vd["bbox"], ex) > 0.55 for ex in exclude_bboxes)
    ]
    containers: list[dict[str, Any]] = []
    for cont in raw_containers:
        if any(_rect_iou(cont["bbox"], kept["bbox"]) >= 0.85 for kept in containers):
            continue
        containers.append(cont)

    diagram_container_boxes: list[list[float]] = []
    text_card_boxes: list[list[float]] = []
    for cont in containers:
        is_diag, max_gfx_y1 = _is_diagram_container(cont, visible_drawings)
        if is_diag:
            trimmed = _trim_diagram_prose_tail(page, cont["bbox"], max_gfx_y1)
            diagram_container_boxes.append(trimmed)
        else:
            text_card_boxes.append(list(cont["bbox"]))

    # Merge horizontal showcase strips of >= 2 confirmed diagram containers (e.g. Slide 7 5-mockup row)
    if len(diagram_container_boxes) >= 2:
        diagram_container_boxes.sort(key=lambda b: (round(b[1] / 8.0), b[0]))
        merged_strips: list[list[float]] = []
        for box in diagram_container_boxes:
            if merged_strips:
                prev = merged_strips[-1]
                if (
                    abs(prev[1] - box[1]) <= 12.0
                    and abs(prev[3] - box[3]) <= 12.0
                    and 0.0 <= (box[0] - prev[2]) <= 45.0
                ):
                    prev[2] = max(prev[2], box[2])
                    prev[1] = min(prev[1], box[1])
                    prev[3] = max(prev[3], box[3])
                    continue
            merged_strips.append(list(box))
        diagram_container_boxes = merged_strips

    # 2. Fallback connected-component clustering on remaining unboxed primitives
    skip_rects = diagram_container_boxes + text_card_boxes
    consumed_clip_keys = {
        vd["clip_key"]
        for vd in visible_drawings
        if vd["clip_key"] is not None
        and any(_bbox_overlap_ratio(vd["bbox"], sb) > 0.30 for sb in skip_rects)
    }
    remaining_rects = [
        vd["bbox"]
        for vd in visible_drawings
        if not any(_bbox_overlap_ratio(vd["bbox"], sb) > 0.30 for sb in skip_rects)
    ]

    clusters: list[dict[str, Any]] = [
        {"bbox": list(b), "count": min_primitives, "confirmed_container": True}
        for b in diagram_container_boxes
    ]
    standalone_rects: list[list[float]] = []
    for ckey, grp in clip_groups.items():
        if ckey in consumed_clip_keys:
            continue
        if grp["count"] >= min_primitives:
            clusters.append({"bbox": list(grp["clip_bbox"]), "count": grp["count"]})
        else:
            # Small clip-group children not owned by any container fall through into unboxed clustering
            for vd in visible_drawings:
                if vd["clip_key"] == ckey and not any(_bbox_overlap_ratio(vd["bbox"], sb) > 0.30 for sb in skip_rects):
                    standalone_rects.append(vd["bbox"])

    for vd in visible_drawings:
        if vd["clip_key"] is None and not any(_bbox_overlap_ratio(vd["bbox"], sb) > 0.30 for sb in skip_rects):
            standalone_rects.append(vd["bbox"])
    _ = remaining_rects  # kept clear via standalone_rects

    if len(standalone_rects) >= min_primitives or any(cl.get("confirmed_container") or cl["count"] >= min_primitives for cl in clusters):
        for r in standalone_rects:
            rx0, ry0, rx1, ry1 = r[0] - merge_pad_pt, r[1] - merge_pad_pt, r[2] + merge_pad_pt, r[3] + merge_pad_pt
            matching_indices: list[int] = []
            for idx, cl in enumerate(clusters):
                if cl.get("confirmed_container"):
                    continue
                cb = cl["bbox"]
                if not (rx1 < cb[0] or rx0 > cb[2] or ry1 < cb[1] or ry0 > cb[3]):
                    matching_indices.append(idx)

            if not matching_indices:
                clusters.append({"bbox": list(r), "count": 1})
            else:
                first_idx = matching_indices[0]
                merged_bbox = [
                    min(clusters[first_idx]["bbox"][0], r[0]),
                    min(clusters[first_idx]["bbox"][1], r[1]),
                    max(clusters[first_idx]["bbox"][2], r[2]),
                    max(clusters[first_idx]["bbox"][3], r[3]),
                ]
                merged_count = clusters[first_idx]["count"] + 1
                for extra_idx in reversed(matching_indices[1:]):
                    if clusters[extra_idx].get("confirmed_container"):
                        continue
                    eb = clusters[extra_idx]["bbox"]
                    merged_bbox[0] = min(merged_bbox[0], eb[0])
                    merged_bbox[1] = min(merged_bbox[1], eb[1])
                    merged_bbox[2] = max(merged_bbox[2], eb[2])
                    merged_bbox[3] = max(merged_bbox[3], eb[3])
                    merged_count += clusters[extra_idx]["count"]
                    clusters.pop(extra_idx)
                clusters[first_idx]["bbox"] = merged_bbox
                clusters[first_idx]["count"] = merged_count

    # Filter meaningful diagram/chart clusters
    valid: list[list[float]] = []
    for cl in clusters:
        b = cl["bbox"]
        w = b[2] - b[0]
        h = b[3] - b[1]
        if not cl.get("confirmed_container") and cl["count"] < min_primitives:
            continue
        if w < min_width_pt or h < min_height_pt:
            continue
        if w > page_w * 0.94 and h > page_h * 0.85:
            continue
        if any(_bbox_overlap_ratio(b, ex) > 0.55 for ex in exclude_bboxes):
            continue
        if not cl.get("confirmed_container"):
            clip_rect = fitz.Rect(b[0], b[1], b[2], b[3])
            clipped_text = page.get_text("text", clip=clip_rect).strip()
            area_sq_in = max(0.1, (w / 72.0) * (h / 72.0))
            if len(clipped_text) > 500 and (len(clipped_text) / area_sq_in) > 120:
                continue
        valid.append(b)

    return valid


def extract_page_images(
    doc: fitz.Document,
    page: fitz.Page,
    page_num: int,
    assets_dir: Path,
    exclude_bboxes: list[list[float]] | None = None,
    min_width_px: int = 40,
    min_height_px: int = 40,
    min_pt_dim: float = 24.0,
    extract_vectors: bool = True,
) -> list[ExtractedImage]:
    """Extract raster and vector figures from a single PDF page.

    Filters decorative 1px/line/border artifacts while preserving real figures,
    diagrams, and charts with exact aspect ratio.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    page_rect = page.rect
    page_area = max(1.0, page_rect.width * page_rect.height)
    page_text_len = len(page.get_text("text").strip())

    results: list[ExtractedImage] = []
    occupied_bboxes: list[list[float]] = list(exclude_bboxes or [])

    # 1. Positioned raster images via get_image_info(xrefs=True), grouping overlapping stacks (IoU >= 0.90)
    try:
        image_infos = page.get_image_info(xrefs=True)
    except Exception:
        image_infos = []

    raster_stacks: list[list[dict[str, Any]]] = []
    for info in image_infos:
        xref = int(info.get("xref", 0) or 0)
        if xref <= 0:
            continue
        bbox_raw = info.get("bbox")
        if not bbox_raw or len(bbox_raw) != 4:
            continue
        bbox = [
            max(float(page_rect.x0), float(bbox_raw[0])),
            max(float(page_rect.y0), float(bbox_raw[1])),
            min(float(page_rect.x1), float(bbox_raw[2])),
            min(float(page_rect.y1), float(bbox_raw[3])),
        ]
        pt_w = bbox[2] - bbox[0]
        pt_h = bbox[3] - bbox[1]
        if pt_w < min_pt_dim or pt_h < min_pt_dim:
            continue

        px_w = int(info.get("width", 0) or 0)
        px_h = int(info.get("height", 0) or 0)
        if (px_w > 0 and px_w < min_width_px) or (px_h > 0 and px_h < min_height_px):
            continue

        # Filter thin decorative rules/lines/borders
        aspect = pt_w / max(1e-6, pt_h)
        if (aspect > 18.0 and pt_h < 22.0) or (aspect < (1.0 / 18.0) and pt_w < 22.0):
            continue

        # Skip full-page background watermark/paper textures on text-heavy digital pages
        area_ratio = (pt_w * pt_h) / page_area
        if area_ratio > 0.92 and page_text_len > 250:
            continue

        entry = {"xref": xref, "bbox": bbox, "px_w": px_w, "px_h": px_h}
        matched_stack: list[dict[str, Any]] | None = None
        for st in raster_stacks:
            if _rect_iou(bbox, st[0]["bbox"]) >= 0.90:
                matched_stack = st
                break
        if matched_stack is not None:
            matched_stack.append(entry)
        else:
            raster_stacks.append([entry])

    raster_idx = 0
    for stack in raster_stacks:
        raster_idx += 1
        stem = assets_dir / f"fig_p{page_num:04d}_{raster_idx:02d}"
        bbox = list(stack[0]["bbox"])
        comp_xrefs: list[int] | None = None

        if len(stack) == 1:
            saved = _save_raster_xref(doc, int(stack[0]["xref"]), stem)
            if saved is None:
                continue
            saved_path, saved_w, saved_h = saved
        else:
            comp = _composite_raster_stack(doc, stack, stem)
            if comp is None:
                saved = _save_raster_xref(doc, int(stack[0]["xref"]), stem)
                if saved is None:
                    continue
                saved_path, saved_w, saved_h = saved
            else:
                saved_path, saved_w, saved_h, comp_xrefs = comp

        if saved_w < min_width_px or saved_h < min_height_px:
            saved_path.unlink(missing_ok=True)
            continue

        results.append(
            ExtractedImage(
                asset_path=str(saved_path),
                page_number=page_num,
                bbox=bbox,
                width=saved_w,
                height=saved_h,
                aspect_ratio=round(saved_w / max(1, saved_h), 4),
                source_type="raster",
                xref=int(stack[0]["xref"]),
                composited_xrefs=comp_xrefs,
            )
        )
        occupied_bboxes.append(bbox)

    # 2. Vector figures / diagrams rendered cleanly as tight 300 DPI crops
    if extract_vectors:
        vector_bboxes = _cluster_vector_drawings(page, occupied_bboxes)
        for v_idx, vbbox in enumerate(vector_bboxes, start=1):
            pad = 4.0
            clip = fitz.Rect(
                max(page_rect.x0, vbbox[0] - pad),
                max(page_rect.y0, vbbox[1] - pad),
                min(page_rect.x1, vbbox[2] + pad),
                min(page_rect.y1, vbbox[3] + pad),
            )
            try:
                pix = page.get_pixmap(clip=clip, dpi=300, alpha=False)
            except Exception:
                continue
            if pix.width < min_width_px or pix.height < min_height_px or _is_uniform_pixmap(pix):
                continue
            out_path = assets_dir / f"vec_p{page_num:04d}_{v_idx:02d}.png"
            pix.save(str(out_path))
            results.append(
                ExtractedImage(
                    asset_path=str(out_path),
                    page_number=page_num,
                    bbox=[float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1)],
                    width=pix.width,
                    height=pix.height,
                    aspect_ratio=round(pix.width / max(1, pix.height), 4),
                    source_type="vector_crop",
                    xref=None,
                )
            )
            occupied_bboxes.append([float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1)])

    results.sort(key=lambda img: (round(img.bbox[1] / 6.0), img.bbox[0]))
    return results


def extract_page_icons(
    doc: fitz.Document,
    page: fitz.Page,
    page_num: int,
    assets_dir: Path,
    exclude_bboxes: list[list[float]] | None = None,
    min_pt_dim: float = 12.0,
    max_pt_dim: float = 26.0,
    min_px_dim: int = 32,
) -> list[ExtractedIcon]:
    """Extract small UI icons (12–24pt class, e.g. 20x20pt @ 96x96px) from a PDF page."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    page_rect = page.rect
    ex_boxes = list(exclude_bboxes or [])
    try:
        image_infos = page.get_image_info(xrefs=True)
    except Exception:
        image_infos = []

    icons: list[ExtractedIcon] = []
    seen_boxes: list[list[float]] = []
    icon_idx = 0

    for info in image_infos:
        xref = int(info.get("xref", 0) or 0)
        if xref <= 0:
            continue
        bbox_raw = info.get("bbox")
        if not bbox_raw or len(bbox_raw) != 4:
            continue
        bbox = [
            max(float(page_rect.x0), float(bbox_raw[0])),
            max(float(page_rect.y0), float(bbox_raw[1])),
            min(float(page_rect.x1), float(bbox_raw[2])),
            min(float(page_rect.y1), float(bbox_raw[3])),
        ]
        pt_w = bbox[2] - bbox[0]
        pt_h = bbox[3] - bbox[1]
        if pt_w < min_pt_dim or pt_h < min_pt_dim or pt_w > max_pt_dim or pt_h > max_pt_dim:
            continue
        if not (pt_w < 24.0 or pt_h < 24.0):
            continue

        px_w = int(info.get("width", 0) or 0)
        px_h = int(info.get("height", 0) or 0)
        if (px_w > 0 and px_w < min_px_dim) or (px_h > 0 and px_h < min_px_dim):
            continue

        if any(_rect_iou(bbox, sb) >= 0.90 for sb in seen_boxes):
            continue
        if any(_bbox_overlap_ratio(bbox, ex) >= 0.55 for ex in ex_boxes):
            continue

        seen_boxes.append(bbox)
        icon_idx += 1
        stem = assets_dir / f"ico_p{page_num:04d}_{icon_idx:02d}"
        saved = _save_raster_xref(doc, xref, stem)
        if saved is None:
            continue
        saved_path, saved_w, saved_h = saved
        if saved_w < min_px_dim or saved_h < min_px_dim:
            saved_path.unlink(missing_ok=True)
            continue

        icons.append(
            ExtractedIcon(
                asset_path=str(saved_path),
                page_number=page_num,
                bbox=bbox,
                width=saved_w,
                height=saved_h,
                pt_width=round(pt_w, 2),
                pt_height=round(pt_h, 2),
                xref=xref,
            )
        )

    icons.sort(key=lambda ic: (round(ic.bbox[1] / 6.0), ic.bbox[0]))
    return icons


def link_images_to_captions(
    images: list[ExtractedImage],
    caption_candidates: list[dict[str, Any]],
    max_vertical_distance_pt: float = 95.0,
) -> dict[int, int]:
    """Link extracted images to adjacent figure captions via bbox proximity.

    Args:
        images: ExtractedImage instances on a single page.
        caption_candidates: List of dicts with keys 'text' and 'bbox' ([x0,y0,x1,y1]).
        max_vertical_distance_pt: Max vertical gap allowed between image and caption.

    Returns:
        Mapping of image_index -> caption_candidate_index.
    """
    if not images or not caption_candidates:
        return {}

    links: dict[int, int] = {}
    used_captions: set[int] = set()

    for img_idx, img in enumerate(images):
        ix0, iy0, ix1, iy1 = img.bbox
        best_cap_idx: int | None = None
        best_score = float("inf")

        for cap_idx, cap in enumerate(caption_candidates):
            if cap_idx in used_captions:
                continue
            text = str(cap.get("text", "")).strip()
            cb = cap.get("bbox")
            if not text or not cb or len(cb) != 4:
                continue
            if not _CAPTION_RE.match(text):
                continue

            cx0, cy0, cx1, cy1 = cb
            # Horizontal overlap or horizontal center alignment
            h_overlap = max(0.0, min(ix1, cx1) - max(ix0, cx0))
            min_w = max(1.0, min(ix1 - ix0, cx1 - cx0))
            h_aligned = (h_overlap / min_w) >= 0.20 or abs(((ix0 + ix1) / 2.0) - ((cx0 + cx1) / 2.0)) <= 80.0
            if not h_aligned:
                continue

            # Prefer captions immediately below the image; allow immediately above with slight penalty
            if cy0 >= iy1 - 10.0:
                v_dist = max(0.0, cy0 - iy1)
                penalty = 0.0
            elif iy0 >= cy1 - 10.0:
                v_dist = max(0.0, iy0 - cy1)
                penalty = 18.0
            else:
                continue

            if v_dist > max_vertical_distance_pt:
                continue

            score = v_dist + penalty
            if score < best_score:
                best_score = score
                best_cap_idx = cap_idx

        if best_cap_idx is not None:
            used_captions.add(best_cap_idx)
            links[img_idx] = best_cap_idx
            img.linked_caption_text = str(caption_candidates[best_cap_idx].get("text", "")).strip()
            img.linked_caption_bbox = list(caption_candidates[best_cap_idx]["bbox"])

    return links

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

    # Track nested PDF clipping paths (`type == "clip"`) by level so off-canvas / cropped
    # vector primitives (e.g. Google Slides/Figma/Keynote PDF exports) never bleed outside
    # their visible clip region onto adjacent columns or text.
    clip_stack: list[tuple[int, list[float]]] = []
    rects: list[list[float]] = []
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
        # Skip page-wide borders/backgrounds or degenerate zero-size marks
        if w > page_w * 0.94 and h > page_h * 0.90:
            continue
        if w <= 0.2 and h <= 0.2:
            continue
        # Skip thin full-width header/footer divider rules and horizontal separator lines
        if h < 2.0 and w > page_w * 0.45 and (r[1] < page_h * 0.14 or r[3] > page_h * 0.86):
            continue
        if h < 2.0 and w > page_w * 0.65:
            continue

        # If this primitive belongs to a tight embedded-figure PDF clip box (e.g. an included
        # PDF/Slides/Figma figure XObject), group all visible primitives of that figure together
        # under its exact clip bounds so internal sub-blocks and edge labels aren't split apart.
        if active_clip is not None:
            cw = active_clip[2] - active_clip[0]
            ch = active_clip[3] - active_clip[1]
            if (
                min_width_pt <= cw <= page_w * 0.92
                and min_height_pt <= ch <= page_h * 0.78
            ):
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
                continue

        rects.append(r)

    if len(rects) < min_primitives and not any(g["count"] >= min_primitives for g in clip_groups.values()):
        return []

    # Connected-component clustering for unclipped / page-level drawings
    clusters: list[dict[str, Any]] = []
    for grp in clip_groups.values():
        if grp["count"] >= min_primitives:
            clusters.append({"bbox": list(grp["clip_bbox"]), "count": grp["count"]})
    for r in rects:
        rx0, ry0, rx1, ry1 = r[0] - merge_pad_pt, r[1] - merge_pad_pt, r[2] + merge_pad_pt, r[3] + merge_pad_pt
        matching_indices: list[int] = []
        for idx, cl in enumerate(clusters):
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
        if cl["count"] < min_primitives:
            continue
        if w < min_width_pt or h < min_height_pt:
            continue
        # Reject clusters that are just page-covering frames
        if w > page_w * 0.94 and h > page_h * 0.85:
            continue
        # Reject clusters mostly covered by an already-extracted raster image or genuine full table
        if any(_bbox_overlap_ratio(b, ex) > 0.55 for ex in exclude_bboxes):
            continue
        # Reject pure prose-highlight clusters: check if cluster is dominated by body text
        clip_rect = fitz.Rect(b[0], b[1], b[2], b[3])
        clipped_text = page.get_text("text", clip=clip_rect).strip()
        # A chart/diagram can have axis labels, but a dense multi-sentence text box with
        # just underlines/boxes (> 450 chars inside small area) is usually styled prose/table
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
    seen_bbox_keys: set[tuple[int, int, int, int]] = set()

    # 1. Positioned raster images via get_image_info(xrefs=True)
    try:
        image_infos = page.get_image_info(xrefs=True)
    except Exception:
        image_infos = []

    raster_idx = 0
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

        bbox_key = (round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3]))
        if bbox_key in seen_bbox_keys:
            continue
        seen_bbox_keys.add(bbox_key)

        raster_idx += 1
        stem = assets_dir / f"fig_p{page_num:04d}_{raster_idx:02d}"
        saved = _save_raster_xref(doc, xref, stem)
        if saved is None:
            continue
        saved_path, saved_w, saved_h = saved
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
                xref=xref,
            )
        )
        occupied_bboxes.append(bbox)

    # 2. Vector figures / diagrams rendered cleanly as tight 250 DPI crops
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
                pix = page.get_pixmap(clip=clip, dpi=250, alpha=False)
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

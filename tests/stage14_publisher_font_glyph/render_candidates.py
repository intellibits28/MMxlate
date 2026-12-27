"""Stage 14 Phase 2: render candidate unused PDF pages & dump rawdict spans (NO PoC extractor calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf as fitz

from tests.stage10_reliability.harness import render_page_png, sha256_file
from tests.stage14_publisher_font_glyph.harness import STAGE14_HOLDOUT_DIR, write_json_exclusive

CANDIDATE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout14_fphy_2018",
        "title": "Frontiers in Physics 2018 (fphy-06-00025)",
        "local_path": "/sdcard/Download/fphy-06-00025.pdf",
        "pages": [3],
    },
    {
        "doc_id": "holdout14_pccp_tunnelling",
        "title": "RSC PCCP Tunnelling (AdvOT fonts)",
        "local_path": "/sdcard/Download/PCCP_tunnelling_final.pdf",
        "pages": [3],
    },
    {
        "doc_id": "holdout14_kumar_jbuildeng",
        "title": "Kumar et al. JBuildEng 2025 (CharisSIL fonts)",
        "local_path": "/sdcard/Download/Kumar-MyShakeSHM-SF-JBuildEng-2025.pdf",
        "pages": [4, 5],
    },
    {
        "doc_id": "holdout14_arxiv_2310",
        "title": "arXiv 2310.08560v2 (CMSY6/CMMI math asterisk)",
        "local_path": "/sdcard/Download/2310.08560v2.pdf",
        "pages": [4],
    },
    {
        "doc_id": "holdout14_main_tex",
        "title": "main.pdf (CMSY10/CMMI10 math asterisk and subscripts)",
        "local_path": "/sdcard/Download/main.pdf",
        "pages": [10, 22, 23],
    },
)


def main() -> None:
    pages_dir = STAGE14_HOLDOUT_DIR / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    dump: dict[str, Any] = {"stage": "stage14_candidate_scan", "documents": []}

    for spec in CANDIDATE_SPECS:
        pdf_path = Path(spec["local_path"])
        if not pdf_path.exists():
            continue
        doc = fitz.open(str(pdf_path))
        doc_rec: dict[str, Any] = {
            "doc_id": spec["doc_id"],
            "title": spec["title"],
            "local_path": spec["local_path"],
            "sha256": sha256_file(pdf_path),
            "page_count": len(doc),
            "pages": [],
        }
        for pno in spec["pages"]:
            if pno > len(doc):
                continue
            page = doc[pno - 1]
            out_png = pages_dir / f"{spec['doc_id']}_p{pno:02d}.png"
            render_page_png(pdf_path, pno, out_png, dpi=160)
            raw = page.get_text("rawdict")
            lines_out: list[dict[str, Any]] = []
            for bi, blk in enumerate(raw.get("blocks", [])):
                if blk.get("type") != 0:
                    continue
                for li, ln in enumerate(blk.get("lines", [])):
                    spans_out = []
                    full_txt_parts = []
                    for sp in ln.get("spans", []):
                        chars = sp.get("chars") or []
                        stext = "".join(c.get("c", "") for c in chars)
                        full_txt_parts.append(stext)
                        spans_out.append(
                            {
                                "font": sp.get("font"),
                                "size": round(float(sp.get("size") or 0.0), 2),
                                "flags": int(sp.get("flags") or 0),
                                "bbox": [round(float(v), 2) for v in sp.get("bbox", (0, 0, 0, 0))],
                                "text": stext,
                            }
                        )
                    line_text = "".join(full_txt_parts)
                    if line_text.strip():
                        lines_out.append(
                            {
                                "block": bi,
                                "line": li,
                                "bbox": [round(float(v), 2) for v in ln.get("bbox", (0, 0, 0, 0))],
                                "text": line_text,
                                "spans": spans_out,
                            }
                        )
            doc_rec["pages"].append(
                {
                    "page_number": pno,
                    "rendered_png": str(out_png),
                    "rotation": int(page.rotation),
                    "rect": [round(float(v), 2) for v in page.rect],
                    "lines": lines_out,
                }
            )
        doc.close()
        dump["documents"].append(doc_rec)

    write_json_exclusive(STAGE14_HOLDOUT_DIR / "candidate_lines_dump.json", dump)
    print("Rendered docs:", len(dump["documents"]))


if __name__ == "__main__":
    main()

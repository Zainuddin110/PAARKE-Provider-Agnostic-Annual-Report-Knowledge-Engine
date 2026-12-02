"""100% local chart extraction engine (vector PDF geometry + OCR-calibrated raster parsing).

Never sends images or raw PDFs to any external LLM. Vector bar/pie charts are
reconstructed mathematically from PyMuPDF drawing coordinates and text labels.
Embedded raster chart images are parsed locally using RapidOCR + NumPy pixel-axis
calibration.
"""

from __future__ import annotations

import re
from io import BytesIO
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from app.models import ExtractedTable

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover - optional fallback if rapidocr is unavailable
    RapidOCR = None  # type: ignore[assignment,misc]

_OCR_INSTANCE: Any = None
_OCR_INIT_FAILED = False

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NUM_TICK_RE = re.compile(r"^[\$₹€£¥]?\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*%?$")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$|^FY\s*\d{2,4}$", re.IGNORECASE)
_PERCENT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*%")
_CHART_KEYWORD_RE = re.compile(
    r"\b(?:sales|revenue|dividend|dividends|return|shareholder|index|growth|margin|"
    r"profit|earnings|income|cash|ebitda|segment|region|geography|total|comparison|"
    r"fiscal|year|billion|million|crore|percent|%)\b",
    re.IGNORECASE,
)


def _get_ocr_engine() -> Any:
    global _OCR_INSTANCE, _OCR_INIT_FAILED
    if _OCR_INIT_FAILED or RapidOCR is None:
        return None
    if _OCR_INSTANCE is None:
        try:
            _OCR_INSTANCE = RapidOCR()
        except Exception:
            _OCR_INIT_FAILED = True
            return None
    return _OCR_INSTANCE


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _CTRL_RE.sub("", text)).strip()


def _parse_numeric(text: str) -> float | None:
    cleaned = _clean_text(text).replace(",", "")
    m = _NUM_TICK_RE.match(cleaned)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _is_non_white_fill(fill: Any) -> bool:
    if not fill or not isinstance(fill, (tuple, list)) or len(fill) < 3:
        return False
    r, g, b = float(fill[0]), float(fill[1]), float(fill[2])
    return not (r > 0.94 and g > 0.94 and b > 0.94)


def _rows_to_md(headers: list[str], rows: list[list[str]]) -> str:
    col_count = max([len(headers)] + [len(r) for r in rows] + [0])
    if col_count == 0:
        return ""
    norm_h = [(headers[i] if i < len(headers) else "").strip() or f"Col {i + 1}" for i in range(col_count)]
    lines = [
        "| " + " | ".join(norm_h) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in rows:
        padded = [(r[i] if i < len(r) else "").strip() or " " for i in range(col_count)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 4.0) -> bool:
    return not (a[2] < b[0] - pad or a[0] > b[2] + pad or a[3] < b[1] - pad or a[1] > b[3] + pad)


class LocalChartExtractor:
    """Extracts structured data tables from vector and raster financial charts locally."""

    def extract_charts(
        self,
        doc: Any,
        page: Any,
        words: list,
        page_number: int,
        section_header: str,
        existing_bboxes: list[tuple[float, float, float, float]],
        start_table_index: int = 1,
    ) -> list[ExtractedTable]:
        charts: list[ExtractedTable] = []
        used_bboxes = list(existing_bboxes)

        # 1. Vector Bar / Column Charts (exact PDF coordinate geometry)
        vector_charts = self._extract_vector_bar_charts(
            page=page,
            words=words,
            page_number=page_number,
            section_header=section_header,
            existing_bboxes=used_bboxes,
            start_idx=start_table_index + len(charts),
        )
        for ch in vector_charts:
            charts.append(ch)
            used_bboxes.append(ch.bbox)

        # 2. Embedded Raster Charts (RapidOCR + NumPy pixel-calibrated axis/series)
        raster_charts = self._extract_raster_charts(
            doc=doc,
            page=page,
            page_number=page_number,
            section_header=section_header,
            existing_bboxes=used_bboxes,
            start_idx=start_table_index + len(charts),
        )
        charts.extend(raster_charts)
        return charts

    # ------------------------------------------------------------------
    # Vector Bar Chart Extraction (Sub-pixel PDF Geometry)
    # ------------------------------------------------------------------

    def _extract_vector_bar_charts(
        self,
        page: Any,
        words: list,
        page_number: int,
        section_header: str,
        existing_bboxes: list[tuple[float, float, float, float]],
        start_idx: int,
    ) -> list[ExtractedTable]:
        try:
            drawings = page.get_drawings() or []
        except Exception:
            return []

        # Ignore drawings sitting inside raster chart images so raster charts are handled cleanly
        raster_bboxes: list[tuple[float, float, float, float]] = []
        try:
            for im in page.get_images(full=True) or []:
                if int(im[2]) >= 120 and int(im[3]) >= 120:
                    r = page.get_image_bbox(im)
                    raster_bboxes.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
        except Exception:
            pass

        bar_rects: list[tuple[float, float, float, float, tuple[float, ...]]] = []
        for d in drawings:
            fill = d.get("fill")
            if not _is_non_white_fill(fill):
                continue
            rect = d.get("rect")
            if rect is None:
                continue
            x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
            w, h = x1 - x0, y1 - y0
            if not (3.0 <= w <= 58.0 and 5.0 <= h <= 340.0):
                continue
            if any(_bbox_overlaps((x0, y0, x1, y1), rb, pad=2.0) for rb in raster_bboxes):
                continue
            if any(_bbox_overlaps((x0, y0, x1, y1), eb, pad=2.0) for eb in existing_bboxes):
                continue
            bar_rects.append((x0, y0, x1, y1, tuple(round(float(c), 2) for c in fill[:3])))

        if len(bar_rects) < 3:
            return []

        # Group bars sharing a horizontal baseline y1 (tolerance 3pt)
        bar_rects.sort(key=lambda b: (b[3], b[0]))
        groups: list[list[tuple[float, float, float, float, tuple[float, ...]]]] = []
        for bar in bar_rects:
            placed = False
            for g in groups:
                if abs(bar[3] - g[0][3]) <= 3.0:
                    g.append(bar)
                    placed = True
                    break
            if not placed:
                groups.append([bar])

        extracted: list[ExtractedTable] = []
        clean_words = [
            (float(w[0]), float(w[1]), float(w[2]), float(w[3]), _clean_text(str(w[4])))
            for w in words
            if _clean_text(str(w[4]))
        ]

        for group in groups:
            if len(group) < 3:
                continue
            group.sort(key=lambda b: b[0])
            # Real bar charts have varying bar heights and distinct x positions (reject uniform table header boxes)
            heights = [b[3] - b[1] for b in group]
            if (max(heights) - min(heights)) < 6.0:
                continue
            distinct_xs = len({round((b[0] + b[2]) / 2.0, 0) for b in group})
            if distinct_xs < 3:
                continue

            gx0 = min(b[0] for b in group)
            gy0 = min(b[1] for b in group)
            gx1 = max(b[2] for b in group)
            gy1 = max(b[3] for b in group)
            if any(_bbox_overlaps((gx0, gy0, gx1, gy1), rb, pad=6.0) for rb in raster_bboxes):
                continue

            # Fit y-axis calibration from numeric ticks immediately left of the bars
            y_ticks = [
                (w[0], w[1], w[2], w[3], _parse_numeric(w[4]))
                for w in clean_words
                if w[2] <= gx0 + 18.0
                and w[0] >= gx0 - 90.0
                and (gy0 - 25.0) <= ((w[1] + w[3]) / 2.0) <= (gy1 + 15.0)
                and _parse_numeric(w[4]) is not None
            ]
            slope, intercept = self._fit_linear_axis(
                [((t[1] + t[3]) / 2.0) for t in y_ticks],
                [float(t[4]) for t in y_ticks if t[4] is not None],
            )

            # Match x-axis category labels below each bar and direct printed value labels above
            rows: list[list[str]] = []
            for idx_b, (bx0, by0, bx1, by1, _) in enumerate(group):
                bxc = (bx0 + bx1) / 2.0
                cat_cands = [
                    w for w in clean_words
                    if (gy1 - 2.0) <= w[1] <= (gy1 + 32.0) and abs(((w[0] + w[2]) / 2.0) - bxc) <= max(28.0, (bx1 - bx0) * 1.3)
                ]
                cat_cands.sort(key=lambda w: abs(((w[0] + w[2]) / 2.0) - bxc))
                cat_label = cat_cands[0][4] if cat_cands else f"Bar {idx_b + 1}"

                val_cands = [
                    w for w in clean_words
                    if (by0 - 22.0) <= w[3] <= (by0 + 14.0)
                    and w[3] < (gy1 - 4.0)
                    and abs(((w[0] + w[2]) / 2.0) - bxc) <= max(22.0, (bx1 - bx0) * 1.1)
                    and _parse_numeric(w[4]) is not None
                ]
                val_cands.sort(key=lambda w: abs(((w[0] + w[2]) / 2.0) - bxc))

                if val_cands:
                    val_str = val_cands[0][4]
                elif slope is not None and intercept is not None:
                    est = slope * by0 + intercept
                    val_str = f"{est:.2f}"
                else:
                    val_str = ""

                if val_str:
                    rows.append([cat_label, val_str])

            if len(rows) < 3:
                continue

            # Find chart title above gy0
            title_lines = [
                w for w in clean_words
                if (gy0 - 45.0) <= w[3] <= gy0 - 2.0 and (gx0 - 60.0) <= w[0] <= (gx1 + 40.0)
            ]
            title_lines.sort(key=lambda w: (round(w[1], 1), w[0]))
            title = " ".join(w[4] for w in title_lines[:12]).strip() or "Vector Bar Chart"

            headers = ["Category / Period", "Value"]
            md = _rows_to_md(headers, rows)
            chart_bbox = (max(0.0, gx0 - 50.0), max(0.0, gy0 - 20.0), gx1 + 15.0, gy1 + 28.0)

            extracted.append(
                ExtractedTable(
                    table_id=f"p{page_number}_c{start_idx + len(extracted)}",
                    page_number=page_number,
                    section_header=section_header,
                    title=f"[Vector Chart] {title}",
                    headers=headers,
                    rows=rows,
                    markdown=md,
                    bbox=chart_bbox,
                    detection_method="vector_chart",
                )
            )

        return extracted

    # ------------------------------------------------------------------
    # Raster Chart Extraction (RapidOCR + Calibrated Pixel Geometry)
    # ------------------------------------------------------------------

    def _extract_raster_charts(
        self,
        doc: Any,
        page: Any,
        page_number: int,
        section_header: str,
        existing_bboxes: list[tuple[float, float, float, float]],
        start_idx: int,
    ) -> list[ExtractedTable]:
        ocr = _get_ocr_engine()
        if ocr is None:
            return []

        try:
            images = page.get_images(full=True) or []
        except Exception:
            return []

        # Skip dense photo/logo collage pages (e.g., product/brand showcase pages with 6+ images)
        large_unique_xrefs = {
            int(im[0]) for im in images if int(im[2]) >= 200 and int(im[3]) >= 150
        }
        if len(large_unique_xrefs) >= 6:
            return []

        results: list[ExtractedTable] = []
        seen_xrefs: set[int] = set()

        for im in images:
            xref = int(im[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            img_w, img_h = int(im[2]), int(im[3])
            if img_w < 200 or img_h < 150:
                continue

            try:
                bbox_rect = page.get_image_bbox(im)
                bbox = (float(bbox_rect.x0), float(bbox_rect.y0), float(bbox_rect.x1), float(bbox_rect.y1))
            except Exception:
                continue

            if (bbox[2] - bbox[0]) < 120.0 or (bbox[3] - bbox[1]) < 80.0:
                continue
            if any(_bbox_overlaps(bbox, eb, pad=2.0) for eb in existing_bboxes):
                continue

            try:
                base = doc.extract_image(xref)
                pil_img = Image.open(BytesIO(base["image"])).convert("RGB")
                img_np = np.array(pil_img)
            except Exception:
                continue

            if not self._has_chart_background(img_np):
                continue

            try:
                ocr_raw, _ = ocr(img_np)
            except Exception:
                continue

            if not ocr_raw or len(ocr_raw) < 4:
                continue

            ocr_items = self._normalize_ocr_items(ocr_raw)
            if not self._looks_like_financial_chart(ocr_items):
                continue

            parsed_table = self._parse_calibrated_raster_chart(
                img_np=img_np,
                ocr_items=ocr_items,
                page_number=page_number,
                section_header=section_header,
                bbox=bbox,
                table_id=f"p{page_number}_c{start_idx + len(results)}",
            )
            if parsed_table is not None:
                results.append(parsed_table)

        return results

    def _has_chart_background(self, img_np: np.ndarray) -> bool:
        """Charts have substantial uniform light/solid background; photos do not."""
        # Sample evenly for speed
        sample = img_np[::4, ::4].reshape(-1, 3)
        white_frac = float(np.mean(np.all(sample > 230, axis=1)))
        if white_frac >= 0.42:
            return True
        # Also support clean dark-background charts by checking mode color dominance
        quantized = (sample // 16) * 16
        vals, counts = np.unique(quantized, axis=0, return_counts=True)
        if len(counts) and (float(counts.max()) / len(sample)) >= 0.48:
            return True
        return False

    def _normalize_ocr_items(self, ocr_raw: list) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for box, txt, score in ocr_raw:
            clean = _clean_text(str(txt))
            if not clean or float(score) < 0.5:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            items.append(
                {
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "xc": (x0 + x1) / 2.0,
                    "yc": (y0 + y1) / 2.0,
                    "text": clean,
                    "num": _parse_numeric(clean),
                }
            )
        return items

    def _looks_like_financial_chart(self, items: list[dict[str, Any]]) -> bool:
        num_count = sum(1 for it in items if it["num"] is not None or _PERCENT_RE.search(it["text"]))
        kw_hits = sum(1 for it in items if _CHART_KEYWORD_RE.search(it["text"]))
        return num_count >= 3 and (num_count >= 5 or kw_hits >= 1)

    def _fit_linear_axis(self, pix_coords: list[float], values: list[float]) -> tuple[float | None, float | None]:
        """Fit monotonic linear value(y) = slope * y + intercept via least squares."""
        if len(pix_coords) < 3 or len(pix_coords) != len(values):
            return None, None
        pairs = sorted(zip(pix_coords, values), key=lambda p: p[0])
        ys = np.array([p[0] for p in pairs], dtype=float)
        vs = np.array([p[1] for p in pairs], dtype=float)

        # Ensure values decrease monotonically as pixel y increases (top -> bottom)
        if not np.all(np.diff(vs) < 0):
            return None, None

        slope, intercept = np.polyfit(ys, vs, 1)
        preds = slope * ys + intercept
        ss_res = float(np.sum((vs - preds) ** 2))
        ss_tot = float(np.sum((vs - np.mean(vs)) ** 2)) or 1.0
        r2 = 1.0 - (ss_res / ss_tot)
        if r2 < 0.985:
            return None, None
        return float(slope), float(intercept)

    def _parse_calibrated_raster_chart(
        self,
        img_np: np.ndarray,
        ocr_items: list[dict[str, Any]],
        page_number: int,
        section_header: str,
        bbox: tuple[float, float, float, float],
        table_id: str,
    ) -> ExtractedTable | None:
        img_h, img_w = img_np.shape[:2]

        # 1. Identify Y-axis ticks (right-aligned vertically on left 25% of image)
        left_nums = [
            it for it in ocr_items
            if it["num"] is not None and it["xc"] < img_w * 0.25 and it["y0"] > img_h * 0.05
        ]
        # Cluster left_nums by tight x1 alignment (axis labels align within ~2.5% of image width)
        y_tick_group: list[dict[str, Any]] = []
        if left_nums:
            # Prefer the x1 cluster with the most vertically aligned ticks (ignoring bottom-left x-axis year)
            best_cluster: list[dict[str, Any]] = []
            tol = max(14.0, img_w * 0.025)
            for anchor in left_nums:
                cand = [it for it in left_nums if abs(it["x1"] - anchor["x1"]) <= tol]
                if len(cand) > len(best_cluster):
                    best_cluster = cand
            y_tick_group = sorted(best_cluster, key=lambda it: it["yc"])
            # Trim a stray bottom-left x-axis label if it breaks monotonic descending order
            while len(y_tick_group) >= 4 and float(y_tick_group[-1]["num"]) >= float(y_tick_group[-2]["num"]):
                y_tick_group.pop()

        slope, intercept = self._fit_linear_axis(
            [it["yc"] for it in y_tick_group],
            [float(it["num"]) for it in y_tick_group],
        )

        # 2. Identify X-axis ticks (horizontally aligned near bottom of plot)
        y_axis_bottom = y_tick_group[-1]["y1"] if y_tick_group else img_h * 0.85
        y_axis_top = y_tick_group[0]["y0"] if y_tick_group else img_h * 0.12
        x_tick_cands = [
            it for it in ocr_items
            if (y_axis_bottom - 15.0) <= it["yc"] <= (y_axis_bottom + img_h * 0.10)
            and it["xc"] > (y_tick_group[0]["x1"] if y_tick_group else img_w * 0.05)
            and (_YEAR_RE.match(it["text"]) or len(it["text"]) <= 18)
        ]
        # Keep items sharing the dominant x-axis row y-center
        x_ticks: list[dict[str, Any]] = []
        if x_tick_cands:
            row_y = median([it["yc"] for it in x_tick_cands])
            x_ticks = sorted(
                [it for it in x_tick_cands if abs(it["yc"] - row_y) <= 14.0],
                key=lambda it: it["xc"],
            )

        # 3. Title lines at top of chart
        title_items = sorted(
            [it for it in ocr_items if it["y1"] <= y_axis_top + 8.0 and it["num"] is None],
            key=lambda it: (round(it["yc"], 1), it["x0"]),
        )
        title = " ".join(it["text"] for it in title_items).strip() or "Financial Chart"

        # 4. Build foreground mask excluding OCR text boxes
        fg_img = img_np.copy()
        for it in ocr_items:
            x0 = max(0, int(it["x0"]) - 3)
            y0 = max(0, int(it["y0"]) - 2)
            x1 = min(img_w, int(it["x1"]) + 3)
            y1 = min(img_h, int(it["y1"]) + 2)
            fg_img[y0:y1, x0:x1] = 255

        # 5. Detect Legend Series below x-axis (if present)
        legend_y_min = (x_ticks[0]["y1"] + 6.0) if x_ticks else (y_axis_bottom + 20.0)
        legend_items = sorted(
            [it for it in ocr_items if it["y0"] >= legend_y_min and len(it["text"]) >= 2],
            key=lambda it: it["x0"],
        )

        series_specs: list[tuple[str, np.ndarray]] = []
        for leg in legend_items:
            # Legend symbols (+, —, --) may be either just left of leg["x0"] or included inside its left edge
            swatch_x0 = max(0, int(leg["x0"]) - 48)
            swatch_x1 = min(img_w, int(leg["x0"]) + 52)
            swatch_y0 = max(0, int(leg["y0"]) - 4)
            swatch_y1 = min(img_h, int(leg["y1"]) + 4)
            patch = img_np[swatch_y0:swatch_y1, swatch_x0:swatch_x1]
            if patch.size == 0:
                continue
            sat = patch.max(axis=2).astype(int) - patch.min(axis=2).astype(int)
            bright = patch.mean(axis=2)
            # Prefer saturated colored markers/lines; fall back to medium-grey series lines (exclude black text & white bg)
            sat_mask = sat > 24
            grey_mask = (bright < 215) & (bright > 55) & (sat <= 24)
            cols = patch[sat_mask] if int(np.sum(sat_mask)) >= 8 else patch[grey_mask]
            if len(cols) >= 8:
                med_rgb = np.median(cols, axis=0).astype(float)
                clean_leg = re.sub(r"^[\+\-—–•·\s]+", "", leg["text"]).strip() or leg["text"]
                series_specs.append((clean_leg, med_rgb))

        # Determine currency/unit formatting from y-ticks
        unit_prefix = "$" if any("$" in t["text"] for t in y_tick_group) else ""
        is_pct = any("%" in t["text"] for t in y_tick_group)
        decimals = 2 if (y_tick_group and any("." in t["text"] for t in y_tick_group)) else 1

        def fmt_val(v: float) -> str:
            if is_pct:
                return f"{v:.{decimals}f}%"
            return f"{unit_prefix}{v:.{decimals}f}"

        plot_y0 = max(0, int(y_axis_top) - 5)
        plot_y1 = min(img_h, int(y_tick_group[-1]["yc"]) + 4 if y_tick_group else int(img_h * 0.85))

        # 6. Extract calibrated values if both axis calibration and x-ticks succeeded
        if slope is not None and intercept is not None and len(x_ticks) >= 3:
            # Case A: Multi-series legend-colored line/bar chart
            if len(series_specs) >= 2:
                headers = ["Period / Category"] + [name for name, _ in series_specs]
                rows: list[list[str]] = []
                for xt in x_ticks:
                    xc = int(xt["xc"])
                    row_vals = [xt["text"]]
                    for _, rgb in series_specs:
                        val = self._sample_series_y(fg_img, xc, plot_y0, plot_y1, rgb, slope, intercept)
                        row_vals.append(f"~{fmt_val(val)}" if val is not None else "N/A")
                    rows.append(row_vals)
                return ExtractedTable(
                    table_id=table_id,
                    page_number=page_number,
                    section_header=section_header,
                    title=f"[Raster Chart - Calibrated Pixel Extraction] {title}",
                    headers=headers,
                    rows=rows,
                    markdown=_rows_to_md(headers, rows),
                    bbox=bbox,
                    detection_method="raster_chart_ocr",
                )

            # Case B: Single-series line or bar chart
            headers = ["Period / Category", "Value"]
            rows = []
            # Check for printed callout labels inside the plot (e.g., "$4.08" near 2025)
            callouts = [
                it for it in ocr_items
                if it["num"] is not None
                and it not in y_tick_group
                and it not in x_ticks
                and (plot_y0 - 20) <= it["yc"] <= plot_y1
                and it["xc"] > (y_tick_group[0]["x1"] if y_tick_group else img_w * 0.08)
            ]
            for xt in x_ticks:
                xc = int(xt["xc"])
                # Check direct callout near xc
                matched_callout = next(
                    (c for c in callouts if abs(c["xc"] - xc) <= 45.0),
                    None,
                )
                val = self._sample_single_series_y(fg_img, xc, plot_y0, plot_y1, slope, intercept)
                if matched_callout is not None:
                    val_str = matched_callout["text"]
                elif val is not None:
                    val_str = f"~{fmt_val(val)}"
                else:
                    val_str = "N/A"
                rows.append([xt["text"], val_str])

            return ExtractedTable(
                table_id=table_id,
                page_number=page_number,
                section_header=section_header,
                title=f"[Raster Chart - Calibrated Pixel Extraction] {title}",
                headers=headers,
                rows=rows,
                markdown=_rows_to_md(headers, rows),
                bbox=bbox,
                detection_method="raster_chart_ocr",
            )

        # Fallback: OCR-only structured chart summary (e.g., pie/uncalibrated chart)
        ocr_rows = [[it["text"]] for it in ocr_items if it not in title_items]
        if not ocr_rows:
            return None
        headers = ["Chart Label / Figure"]
        return ExtractedTable(
            table_id=table_id,
            page_number=page_number,
            section_header=section_header,
            title=f"[Raster Chart - OCR Labels] {title}",
            headers=headers,
            rows=ocr_rows,
            markdown=_rows_to_md(headers, ocr_rows),
            bbox=bbox,
            detection_method="raster_chart_ocr",
        )

    def _sample_series_y(
        self,
        fg_img: np.ndarray,
        xc: int,
        y0: int,
        y1: int,
        target_rgb: np.ndarray,
        slope: float,
        intercept: float,
    ) -> float | None:
        img_w = fg_img.shape[1]
        for half_w in (8, 16, 26):
            strip = fg_img[y0:y1, max(0, xc - half_w) : min(img_w, xc + half_w)].astype(float)
            if strip.size == 0:
                continue
            bright = strip.mean(axis=2)
            dist = np.linalg.norm(strip - target_rgb, axis=2)
            mask = (dist < 48.0) & (bright < 235.0)
            ys = np.where(mask)[0] + y0
            if len(ys) >= 2:
                return float(slope * float(np.median(ys)) + intercept)
        return None

    def _sample_single_series_y(
        self,
        fg_img: np.ndarray,
        xc: int,
        y0: int,
        y1: int,
        slope: float,
        intercept: float,
    ) -> float | None:
        img_w = fg_img.shape[1]
        strip = fg_img[y0:y1, max(0, xc - 12) : min(img_w, xc + 12)]
        if strip.size == 0:
            return None
        sat = strip.max(axis=2).astype(int) - strip.min(axis=2).astype(int)
        bright = strip.mean(axis=2)
        # Prefer saturated colored bars/curves; fall back to dark foreground pixels
        mask = sat > 35
        if np.sum(mask) < 3:
            mask = bright < 150
        ys = np.where(mask)[0] + y0
        if len(ys) < 2:
            return None
        # If vertical span looks like a filled bar (tall contiguous height), use top edge; else median for line
        if (int(ys.max()) - int(ys.min())) > 22 and int(ys.max()) >= (y1 - 25):
            y_pos = float(np.percentile(ys, 2))
        else:
            y_pos = float(np.median(ys))
        return float(slope * y_pos + intercept)

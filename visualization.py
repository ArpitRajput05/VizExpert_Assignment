"""
visualization.py
----------------
Creates industrial-grade visual overlays on CAD and Real images:
- GREEN  : Present components
- RED    : Absent (missing) components
- YELLOW : Uncertain components
"""

from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np


# BGR color palette matching the industrial dashboard theme
STATUS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Present": (74, 197, 34),     # Green (#22C55E)
    "Absent": (38, 38, 220),      # Red   (#DC2626)
    "Uncertain": (8, 179, 234),   # Amber (#EAB308)
}


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    anchor_xy: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    font_scale: float = 0.65,
    occupied_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> None:
    """
    Draw a high-contrast label pill near anchor_xy, nudging vertically to avoid overlap.
    """
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 6
    box_w = tw + 2 * pad_x
    box_h = th + 2 * pad_y

    x = max(6, min(anchor_xy[0], w - box_w - 6))
    y = max(box_h + 6, min(anchor_xy[1], h - 6))

    if occupied_boxes is not None:
        for _ in range(6):
            cand = (x, y - box_h, x + box_w, y)
            overlap = any(
                not (cand[2] < ob[0] or cand[0] > ob[2] or cand[3] < ob[1] or cand[1] > ob[3])
                for ob in occupied_boxes
            )
            if not overlap:
                break
            y = max(box_h + 6, y - (box_h + 8))
        occupied_boxes.append((x, y - box_h, x + box_w, y))

    cv2.rectangle(img, (x, y - box_h), (x + box_w, y), color_bgr, thickness=-1)
    cv2.rectangle(img, (x, y - box_h), (x + box_w, y), (255, 255, 255), thickness=1)
    text_color = (15, 23, 42) if color_bgr == STATUS_COLORS_BGR["Uncertain"] else (255, 255, 255)
    cv2.putText(img, text, (x + pad_x, y - pad_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def render_highlighted_image(
    base_bgr: np.ndarray,
    label_map: np.ndarray,
    results: List[Dict[str, Any]],
    show_present_labels: bool = False,
) -> np.ndarray:
    """
    Overlay green/red/yellow component highlights onto an image (CAD or Real).

    Large chassis/panel parts (>15% of foreground) receive a clean perimeter
    contour and subtle tint so smaller fasteners on top remain clearly visible.
    Absent and Uncertain components receive stronger fills, dashed/bold boxes,
    and explicit name + confidence badges.
    """
    canvas = base_bgr.copy()
    overlay = base_bgr.copy()
    h, w = canvas.shape[:2]
    total_fg = max(1, int((label_map > 0).sum()))
    scale_factor = max(0.5, min(1.5, w / 2500.0))
    contour_thick = max(2, int(round(4 * scale_factor)))
    font_scale = max(0.55, 0.9 * scale_factor)

    # First pass: apply translucent fills sorted largest-to-smallest so fasteners sit on top
    sorted_results = sorted(
        results,
        key=lambda r: int((label_map == r["pixel_value"]).sum()),
        reverse=True,
    )

    for res in sorted_results:
        sv = res["pixel_value"]
        status = res["status"]
        color = STATUS_COLORS_BGR.get(status, STATUS_COLORS_BGR["Uncertain"])
        comp_mask = (label_map == sv)
        area = int(comp_mask.sum())
        if area == 0:
            continue

        is_large_body = (area / total_fg) > 0.15
        if is_large_body and status == "Present":
            # Keep structural chassis subtle so attached fasteners stay crisp
            overlay[comp_mask] = (
                0.88 * overlay[comp_mask] + 0.12 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)
        elif status == "Present":
            overlay[comp_mask] = (
                0.65 * overlay[comp_mask] + 0.35 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)
        else:
            # Stronger highlight for Absent or Uncertain parts
            overlay[comp_mask] = (
                0.45 * overlay[comp_mask] + 0.55 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)

    canvas = overlay

    # Second pass: draw sharp contours and bounding boxes for non-present parts
    pending_labels: List[Tuple[str, Tuple[int, int], Tuple[int, int, int], float]] = []
    for res in sorted_results:
        sv = res["pixel_value"]
        status = res["status"]
        color = STATUS_COLORS_BGR.get(status, STATUS_COLORS_BGR["Uncertain"])
        comp_bin = (label_map == sv).astype(np.uint8)
        if int(comp_bin.sum()) == 0:
            continue

        contours, _ = cv2.findContours(comp_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = contour_thick + (2 if status != "Present" else 0)
        cv2.drawContours(canvas, contours, -1, color, thick, cv2.LINE_AA)

        ys, xs = np.where(comp_bin > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

        if status != "Present":
            pad = max(6, int(10 * scale_factor))
            cv2.rectangle(
                canvas,
                (max(0, x1 - pad), max(0, y1 - pad)),
                (min(w - 1, x2 + pad), min(h - 1, y2 + pad)),
                color,
                thick,
            )
            tag = f"{status.upper()}: {res['name']} ({res['confidence']:.0f}%)"
            pending_labels.append((tag, (x1 - pad, y1 - pad - 6), color, font_scale))
        elif show_present_labels:
            tag = f"{res['name']} ({res['confidence']:.0f}%)"
            pending_labels.append((tag, (x1, y1 - 4), color, font_scale * 0.85))

    # Third pass: draw all label pills on top so boxes never cross over text
    occupied_boxes: List[Tuple[int, int, int, int]] = []
    for tag, anchor_xy, color, fscale in pending_labels:
        _draw_pill_label(
            canvas, tag, anchor_xy, color,
            font_scale=fscale, occupied_boxes=occupied_boxes,
        )

    return canvas


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR array to RGB for Streamlit / Pillow display."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

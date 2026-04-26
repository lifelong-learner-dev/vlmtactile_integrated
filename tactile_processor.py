"""Post-processing pipeline: halftone + dot extraction + coordinate mapping.

Consolidated from tactile_flux_gcode:
  - tactile_converter.py  (image_to_halftone, image_to_lines)
  - image_to_dots.py      (extract_dots, extract_lines)
  - coordinate_mapper.py  (map_pixels_to_mm)
"""

from __future__ import annotations

import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# orinu_slice for coordinate mapping
sys.path.insert(0, "/home/kgh/tactile_printer/orinu_slice")

from orinu_slice.config.paper import A4, PaperSize
from orinu_slice.slicer.graphics_rasterizer import GraphicPoint


# ── Halftone / Line conversion ────────────────────────────────────


def image_to_halftone(image: np.ndarray, dot_spacing: int = 7,
                      dot_radius: int = 1) -> np.ndarray:
    """Tactile image -> halftone dot pattern.

    Black regions -> dots, white regions -> empty.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    result = np.ones((h, w), dtype=np.uint8) * 255

    for y in range(0, h, dot_spacing):
        for x in range(0, w, dot_spacing):
            y2 = min(y + dot_spacing, h)
            x2 = min(x + dot_spacing, w)
            region = gray[y:y2, x:x2]
            avg = region.mean()

            if avg < 180:
                cx, cy = x + dot_spacing // 2, y + dot_spacing // 2
                if 0 <= cx < w and 0 <= cy < h:
                    cv2.circle(result, (cx, cy), dot_radius, 0, -1)

    return result


def image_to_halftone_enhanced(
    image: np.ndarray,
    *,
    dot_spacing: int = 7,
    dot_radius: int = 1,
    stroke_style: str = "single",
    fill_dot_spacing: int = 14,
    scale: float = 1.0,
) -> dict:
    """Enhanced halftone: separates outline dots from fill dots.

    Key difference from basic: outline dots are LARGER (radius * 2) and denser,
    fill dots are SMALLER (radius 1) and sparser → tactile distinction.

    stroke_style controls outline thickness:
      - "single": one row of dots along contour
      - "double": contour + 1 offset row (normal direction)
      - "triple": contour + 2 offset rows (both normal directions)

    Returns {"image": np.ndarray, "outline_count": int, "fill_count": int}.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Scale if needed
    if scale != 1.0 and scale > 0:
        h0, w0 = gray.shape
        new_w = max(1, int(w0 * scale))
        new_h = max(1, int(h0 * scale))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    h, w = gray.shape
    result = np.ones((h, w), dtype=np.uint8) * 255

    # Outline dots are bigger, fill dots are smaller
    outline_radius = max(dot_radius * 2, 2)
    fill_radius = max(dot_radius, 1)

    # Binarize
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)

    # Edge detection -> outline mask (thicker dilation for better outline capture)
    edges = cv2.Canny(binary, 50, 150)
    dilate_kernel = np.ones((5, 5), np.uint8)
    outline_mask = cv2.dilate(edges, dilate_kernel, iterations=1)

    # Fill mask = dark pixels AND NOT outline
    fill_mask = cv2.bitwise_and(binary, cv2.bitwise_not(outline_mask))

    # --- Outline rendering: place dots along contours ---
    contours, _ = cv2.findContours(outline_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    outline_count = 0
    for contour in contours:
        if len(contour) < 2:
            continue
        pts = contour.reshape(-1, 2)
        # Sample points along contour at dot_spacing intervals
        accumulated = 0.0
        sampled_pts = [pts[0]]
        for i in range(1, len(pts)):
            d = np.linalg.norm(pts[i].astype(float) - pts[i - 1].astype(float))
            accumulated += d
            if accumulated >= dot_spacing:
                sampled_pts.append(pts[i])
                accumulated = 0.0

        for pt in sampled_pts:
            cx, cy = int(pt[0]), int(pt[1])
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(result, (cx, cy), outline_radius, 0, -1)
                outline_count += 1

        # Double/triple: offset rows along normal direction
        if stroke_style in ("double", "triple") and len(sampled_pts) >= 2:
            for idx, pt in enumerate(sampled_pts):
                # Compute local normal from neighbors
                if idx == 0:
                    tangent = sampled_pts[1].astype(float) - pt.astype(float)
                elif idx == len(sampled_pts) - 1:
                    tangent = pt.astype(float) - sampled_pts[idx - 1].astype(float)
                else:
                    tangent = sampled_pts[idx + 1].astype(float) - sampled_pts[idx - 1].astype(float)
                norm = np.linalg.norm(tangent)
                if norm < 1e-6:
                    continue
                tangent /= norm
                normal = np.array([-tangent[1], tangent[0]])

                offset = float(dot_spacing)
                # One side offset
                ox1 = int(pt[0] + normal[0] * offset)
                oy1 = int(pt[1] + normal[1] * offset)
                if 0 <= ox1 < w and 0 <= oy1 < h:
                    cv2.circle(result, (ox1, oy1), outline_radius, 0, -1)
                    outline_count += 1

                if stroke_style == "triple":
                    # Other side offset
                    ox2 = int(pt[0] - normal[0] * offset)
                    oy2 = int(pt[1] - normal[1] * offset)
                    if 0 <= ox2 < w and 0 <= oy2 < h:
                        cv2.circle(result, (ox2, oy2), outline_radius, 0, -1)
                        outline_count += 1

    # --- Fill rendering: grid sampling within fill mask (smaller dots, sparser) ---
    fill_count = 0
    for y in range(0, h, fill_dot_spacing):
        for x in range(0, w, fill_dot_spacing):
            cy = y + fill_dot_spacing // 2
            cx = x + fill_dot_spacing // 2
            if 0 <= cx < w and 0 <= cy < h and fill_mask[cy, cx] > 0:
                cv2.circle(result, (cx, cy), fill_radius, 0, -1)
                fill_count += 1

    return {"image": result, "outline_count": outline_count, "fill_count": fill_count}


def image_to_lines(image: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Tactile image -> clean line drawing (edge extraction)."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(binary, 50, 150)

    if thickness > 1:
        kernel = np.ones((thickness, thickness), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

    return 255 - edges


# ── Dot extraction ────────────────────────────────────────────────


def extract_dots(
    image: np.ndarray,
    *,
    threshold: int = 128,
    min_area: int = 3,
    max_area: int = 10000,
) -> List[Tuple[float, float]]:
    """Extract dot centroids from a processed dot-art image."""
    gray = _to_grayscale(image)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    points: List[Tuple[float, float]] = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            cx, cy = centroids[i]
            points.append((float(cx), float(cy)))

    return points


def extract_lines(
    image: np.ndarray,
    *,
    threshold: int = 128,
    spacing: int = 3,
) -> List[Tuple[float, float]]:
    """Extract subsampled black pixels from a line-art image."""
    gray = _to_grayscale(image)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    sampled = binary[::spacing, ::spacing]
    ys, xs = np.nonzero(sampled)

    points: List[Tuple[float, float]] = [
        (float(x * spacing), float(y * spacing)) for x, y in zip(xs, ys)
    ]
    return points


# ── Coordinate mapping ────────────────────────────────────────────


def map_pixels_to_mm(
    pixel_coords: List[Tuple[float, float]],
    image_width: int,
    image_height: int,
    paper: PaperSize = A4,
    side: str = "front",
) -> List[GraphicPoint]:
    """Convert pixel coordinates to absolute mm positions on paper.

    Image is scaled uniformly to fit within printable area and centred.
    """
    if not pixel_coords or image_width <= 0 or image_height <= 0:
        return []

    pw = paper.printable_width
    ph = paper.printable_height

    scale = min(pw / image_width, ph / image_height)

    mapped_width = image_width * scale
    mapped_height = image_height * scale

    offset_x = (pw - mapped_width) / 2.0
    offset_y = (ph - mapped_height) / 2.0

    points: List[GraphicPoint] = []
    for px_x, px_y in pixel_coords:
        mm_x = paper.margin_left + offset_x + px_x * scale
        mm_y = paper.margin_top + offset_y + px_y * scale
        points.append(GraphicPoint(x=mm_x, y=mm_y, side=side))

    return points


# ── Utility functions ─────────────────────────────────────────────


def numpy_to_png_bytes(image: np.ndarray) -> bytes:
    """numpy array -> PNG bytes."""
    success, buf = cv2.imencode(".png", image)
    if not success:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def load_image_bytes(data: bytes) -> np.ndarray:
    """Decode an image from raw bytes."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image from bytes")
    return img


def get_image_dimensions(img: np.ndarray) -> Tuple[int, int]:
    """Return (width, height) from numpy image."""
    h, w = img.shape[:2]
    return w, h


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ── Full post-processing pipeline ────────────────────────────────


def process_tactile_to_gcode_data(
    tactile_png_bytes: bytes,
    *,
    mode: str = "dots",
    dot_spacing: int = 7,
    dot_radius: int = 1,
    threshold: int = 128,
    min_area: int = 3,
    max_area: int = 10000,
    line_spacing: int = 3,
    paper: PaperSize = A4,
    side: str = "front",
    halftone_mode: str = "basic",
    stroke_style: str = "single",
    fill_dot_spacing: int = 14,
    scale: float = 1.0,
) -> Dict:
    """Full post-processing: tactile image -> halftone -> dots -> coordinates.

    halftone_mode:
      - "basic": original pipeline (unchanged)
      - "enhanced": outline/fill separation with stroke styles

    Returns dict with step images and extracted data for G-code generation.
    When halftone_mode=="enhanced", also returns enhanced_dots_bytes and enhanced stats.
    """
    img = load_image_bytes(tactile_png_bytes)
    w, h = get_image_dimensions(img)

    # Step 1: Line drawing
    lines_img = image_to_lines(img)
    halftone_bytes = numpy_to_png_bytes(lines_img)

    # Step 2: Basic dot pattern (always generated)
    dots_img = image_to_halftone(img, dot_spacing=dot_spacing, dot_radius=dot_radius)
    dots_bytes = numpy_to_png_bytes(dots_img)

    # Step 2b: Enhanced dot pattern (if requested)
    enhanced_dots_bytes = None
    enhanced_info = None
    if halftone_mode == "enhanced":
        enhanced_result = image_to_halftone_enhanced(
            img,
            dot_spacing=dot_spacing,
            dot_radius=dot_radius,
            stroke_style=stroke_style,
            fill_dot_spacing=fill_dot_spacing,
            scale=scale,
        )
        enhanced_dots_bytes = numpy_to_png_bytes(enhanced_result["image"])
        enhanced_info = {
            "outline_count": enhanced_result["outline_count"],
            "fill_count": enhanced_result["fill_count"],
        }

    # Step 3: Extract points from the selected halftone
    if halftone_mode == "enhanced" and enhanced_dots_bytes is not None:
        source_bytes = enhanced_dots_bytes
    else:
        source_bytes = dots_bytes

    source_img = load_image_bytes(source_bytes)
    if mode == "lines":
        pixels = extract_lines(source_img, threshold=threshold, spacing=line_spacing)
    else:
        pixels = extract_dots(source_img, threshold=threshold, min_area=min_area, max_area=max_area)

    src_w, src_h = get_image_dimensions(source_img)

    # Step 4: Map to mm coordinates
    graphic_points = map_pixels_to_mm(pixels, src_w, src_h, paper=paper, side=side)

    result = {
        "halftone_bytes": halftone_bytes,
        "dots_bytes": dots_bytes,
        "pixels": pixels,
        "graphic_points": graphic_points,
        "image_size": {"width": w, "height": h},
        "dot_count": len(pixels),
    }

    if enhanced_dots_bytes is not None:
        result["enhanced_dots_bytes"] = enhanced_dots_bytes
        result["enhanced_info"] = enhanced_info

    return result

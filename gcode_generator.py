"""G-code (M-code) and BRF generation via orinu_slice.

Consolidated from tactile_flux_gcode:
  - gcode_generator.py  (generate_mcode, parse_solenoid_mode)
  - brf_generator.py    (generate_brf, generate_unicode_brf)
"""

from __future__ import annotations

import math
import sys
from typing import List

# orinu_slice for G-code/BRF generation
sys.path.insert(0, "/home/kgh/tactile_printer/orinu_slice")

from orinu_slice.config.braille_standards import ORINU, BrailleStandard
from orinu_slice.config.machine import SolenoidMode
from orinu_slice.config.paper import A4, PaperSize, get_paper
from orinu_slice.slicer.graphics_rasterizer import GraphicPoint
from orinu_slice.slicer.page_composer import PageComposer


# ── G-code (M-code) generation ────────────────────────────────────


def generate_mcode(
    graphic_points: List[GraphicPoint],
    *,
    paper: PaperSize = A4,
    standard: BrailleStandard = ORINU,
    solenoid_mode: SolenoidMode | None = None,
    speed_multiplier: float = 1.0,
    interpoint: bool = False,
) -> List[List[str]]:
    """Run orinu_slice pipeline for graphic dots.

    Returns list of pages, each page a list of M-code command strings.
    """
    composer = PageComposer(
        standard=standard,
        paper=paper,
        solenoid_mode=solenoid_mode,
        speed_multiplier=speed_multiplier,
        interpoint=interpoint,
    )
    return composer.compose(text="", graphic_points=graphic_points)


def parse_solenoid_mode(mode_str: str) -> SolenoidMode | None:
    """Parse solenoid mode string to enum."""
    mode_map = {
        "single": SolenoidMode.SINGLE,
        "dual": SolenoidMode.DUAL,
        "quad": SolenoidMode.QUAD,
    }
    return mode_map.get(mode_str.lower())


def mcode_pages_to_string(pages: List[List[str]], page_separator: str = "\n; --- PAGE BREAK ---\n") -> str:
    """Flatten M-code pages into a single string."""
    return page_separator.join("\n".join(page) for page in pages)


# ── BRF generation ────────────────────────────────────────────────

_BRF_ASCII: str = (
    " A1B'K2L"
    "@CIF/MSP"
    '"E3H9O6R'
    "^DJG>NTQ"
    ",*5<-U8V"
    ".%[$+X!&"
    ";:4\\0Z7("
    "_?W]#Y)="
)

assert len(_BRF_ASCII) == 64


def _dots_to_brf(bits: int) -> str:
    return _BRF_ASCII[bits & 0x3F]


def _dots_to_unicode(bits: int) -> str:
    return chr(0x2800 | (bits & 0x3F))


def _build_braille_grid(
    graphic_points: List[GraphicPoint],
    paper: PaperSize,
    standard: BrailleStandard,
    snap_radius: float,
) -> List[List[int]]:
    """Snap graphic dots onto a braille cell grid."""
    max_cols = paper.max_columns(standard.cell_width)
    max_rows = paper.max_rows(standard.line_spacing)

    grid = [[0] * max_cols for _ in range(max_rows)]

    ds = standard.dot_spacing
    dot_offsets = [
        (0.0, 0.0),
        (0.0, ds),
        (0.0, 2.0 * ds),
        (ds, 0.0),
        (ds, ds),
        (ds, 2.0 * ds),
    ]

    snap_r2 = snap_radius * snap_radius

    for pt in graphic_points:
        col_f = (pt.x - paper.margin_left) / standard.cell_width
        row_f = (pt.y - paper.margin_top) / standard.line_spacing

        best_dist2 = float("inf")
        best_row = -1
        best_col = -1
        best_dot = -1

        for dr in range(max(0, int(row_f) - 1), min(max_rows, int(row_f) + 2)):
            for dc in range(max(0, int(col_f) - 1), min(max_cols, int(col_f) + 2)):
                cx = paper.margin_left + dc * standard.cell_width
                cy = paper.margin_top + dr * standard.line_spacing
                for d_idx, (dx, dy) in enumerate(dot_offsets):
                    ddx = pt.x - (cx + dx)
                    ddy = pt.y - (cy + dy)
                    dist2 = ddx * ddx + ddy * ddy
                    if dist2 < best_dist2:
                        best_dist2 = dist2
                        best_row = dr
                        best_col = dc
                        best_dot = d_idx

        if best_dot >= 0 and best_dist2 <= snap_r2:
            grid[best_row][best_col] |= (1 << best_dot)

    return grid


def _grid_to_text(grid: List[List[int]], encoder) -> str:
    lines: List[str] = []
    for row in grid:
        line = "".join(encoder(bits) for bits in row)
        lines.append(line.rstrip())

    while lines and not lines[-1]:
        lines.pop()

    return "\r\n".join(lines) + "\r\n"


def generate_brf(
    graphic_points: List[GraphicPoint],
    *,
    paper: PaperSize = A4,
    standard: BrailleStandard = ORINU,
    snap_radius: float = 3.5,
) -> str:
    """Convert graphic dots (mm) into BRF ASCII text."""
    if not graphic_points:
        return ""
    grid = _build_braille_grid(graphic_points, paper, standard, snap_radius)
    return _grid_to_text(grid, _dots_to_brf)


def generate_unicode_brf(
    graphic_points: List[GraphicPoint],
    *,
    paper: PaperSize = A4,
    standard: BrailleStandard = ORINU,
    snap_radius: float = 3.5,
) -> str:
    """Convert graphic dots (mm) into Unicode braille text."""
    if not graphic_points:
        return ""
    grid = _build_braille_grid(graphic_points, paper, standard, snap_radius)
    return _grid_to_text(grid, _dots_to_unicode)


# ── SVG preview ───────────────────────────────────────────────────


def generate_dot_preview_svg(
    graphic_points: List[GraphicPoint],
    paper: PaperSize = A4,
) -> str:
    """Generate SVG preview of dot positions on paper."""
    if not graphic_points:
        return ""

    dot_r = 0.7
    svg_w = paper.width
    svg_h = paper.height
    dots_svg = [f'<circle cx="{pt.x:.2f}" cy="{pt.y:.2f}" r="{dot_r}"/>'
                for pt in graphic_points]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}"'
        f' style="background:#fff;width:100%;height:auto;">'
        f'<rect width="{svg_w}" height="{svg_h}" fill="#fff" stroke="#ccc" stroke-width="0.5"/>'
        f'<g fill="#222">{"".join(dots_svg)}</g>'
        f'</svg>'
    )


# ── Free-text coordinate export ───────────────────────────────────


def generate_free_txt(
    graphic_points: List[GraphicPoint],
    paper: PaperSize = A4,
) -> str:
    """Export dot coordinates as plain text (mm)."""
    lines = [f"# Tactile Dot Coordinates (mm) - {paper.name} {paper.width}x{paper.height}mm"]
    lines.append(f"# Total dots: {len(graphic_points)}")
    lines.append("# Format: x_mm y_mm side")
    for pt in graphic_points:
        lines.append(f"{pt.x:.2f} {pt.y:.2f} {pt.side}")
    return "\n".join(lines)

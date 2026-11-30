#!/usr/bin/env python3
"""Printable black-and-white calibration sheets for data plan D2 (no red, no stain patterns).

    python scripts/make_calibration_sheet.py        # -> real_robot/print/calibration_sheets.pdf

Two A4 landscape pages, drawn to true size:
1. Checkerboard: 10 x 7 squares of 25 mm (9 x 6 inner corners) -> camera intrinsics.
2. Scale card: a 100 mm ruler with 1 mm ticks, bars and dots 1-10 mm wide -> mm per pixel at each distance.
Print at 100 % ("actual size", no "fit to page") and check the 100 mm bar with a ruler.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H = 297.0, 210.0                       # A4 landscape, mm
MM = 1 / 25.4                             # inches per mm


def page():
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=9, **kw):
    ax.text(x, y, s, fontsize=size, family="DejaVu Sans", va="center", **kw)


def checkerboard(pdf):
    fig, ax = page()
    sq, nx, ny = 25.0, 10, 7
    x0, y0 = (W - nx * sq) / 2, 20.0
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((x0 + i * sq, y0 + j * sq), sq, sq, color="black", lw=0))
    ax.add_patch(Rectangle((x0, y0), nx * sq, ny * sq, fill=False, lw=0.3, color="black"))
    text(ax, x0, 10, "CAL-CHECKER  |  10 x 7 squares, 25.0 mm (9 x 6 inner corners)  |  print at 100 %, "
         "measure: 10 squares = 250 mm", size=8)
    text(ax, x0, H - 8, "Phase 2 data plan D2: camera calibration. Tape flat on stiff card.", size=8)
    pdf.savefig(fig)
    plt.close(fig)


def scale_card(pdf):
    fig, ax = page()
    x0, y = 20.0, 170.0
    ax.add_patch(Rectangle((x0, y), 100, 4, color="black", lw=0))          # the 100 mm check bar
    text(ax, x0 + 105, y + 2, "100 mm: check this bar with a ruler after printing", size=9)
    y = 150.0                                                               # ruler with 1 mm ticks
    ax.plot([x0, x0 + 200], [y, y], color="black", lw=0.6)
    for k in range(201):
        h = 8 if k % 10 == 0 else (5 if k % 5 == 0 else 3)
        ax.plot([x0 + k, x0 + k], [y, y + h], color="black", lw=0.35)
        if k % 10 == 0:
            text(ax, x0 + k, y - 4, str(k // 10), size=6, ha="center")
    text(ax, x0, y + 13, "Ruler: 1 mm ticks, numbers in cm", size=8)
    y = 105.0                                                               # bar groups: line = gap = width
    text(ax, x0, y + 28, "Bar groups (line width = gap): which ones still separate at each distance?", size=8)
    x = x0
    for wmm in (1, 2, 3, 5, 10):
        for b in range(3):
            ax.add_patch(Rectangle((x + 2 * b * wmm, y), wmm, 20, color="black", lw=0))
        text(ax, x, y - 5, f"{wmm} mm", size=8)
        x += 6 * wmm + 12
    y = 55.0                                                                # dots: droplet-sized stains
    text(ax, x0, y + 18, "Dots (droplet sizes): diameter in mm", size=8)
    x = x0 + 3
    for dmm in (1, 2, 3, 4, 5, 7, 10, 15):
        ax.add_patch(Circle((x + dmm / 2, y), dmm / 2, color="black", lw=0))
        text(ax, x + dmm / 2, y - 12, f"{dmm}", size=8, ha="center")
        x += dmm + 16
    text(ax, x0, 15, "CAL-SCALE  |  Phase 2 data plan D2: resolution. Tape flat on a wall at camera height, "
         "and on the floor. Print at 100 %.", size=8)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out = ROOT / "real_robot" / "print" / "calibration_sheets.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        checkerboard(pdf)
        scale_card(pdf)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

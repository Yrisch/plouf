# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Scientific figures: a rendered picture (render/frame.py, without overlays) with its axes in
simulation coordinates, a colorbar per layer drawn, a title and the time, written by matplotlib
as PNG, PDF or SVG. What they say comes from the Legend, as for the overlays. Orthographic
cameras only: in perspective a position on screen has no coordinates.
"""

import math

import numpy as np

from .colormaps import lut

FORMATS = ("png", "pdf", "svg")
PICTURE_IN = 6.0  # longest side of the picture in the figure [inch]: font sizes [pt] are relative to it
DEFAULT_FIGURE = {
    "title": "",
    "time_opacity": 1.0,  # of the time, on the picture (0: not written)
    "font_size": 12.0,  # pt
    "dark": False,  # white on black instead of black on white
}
ZERO = 1e-4  # a coordinate weighing less than this in an axis is not in it


def axis_name(v):
    """
    (name, sign) of the figure axis along the unit vector v: ("x", 1) along x, ("x", -1)
    against it (its x decreases along the axis), else the combination of coordinates it
    measures, ("0.71 x + 0.71 y", 1), with the decimals its smallest weight needs ("−": the minus sign of the ticks).
    """
    terms = [(float(c), n) for c, n in zip(v, "xyz") if abs(c) > ZERO]
    if len(terms) == 1:
        c, n = terms[0]
        return n, 1 if c > 0 else -1
    digits = max(2, math.ceil(-math.log10(min(abs(c) for c, _ in terms))))
    text = " ".join(f"{'−' if c < 0 else '+'} {abs(c):.{digits}f} {n}" for c, n in terms)
    return (text[2:] if text[0] == "+" else "−" + text[2:]), 1


def axes_of(state, legend, nx, ny):
    """
    ((label, first, last) of the horizontal axis, left to right, and of the vertical one,
    bottom to top): the simulation coordinates of the picture's edges, in the display unit.
    """
    _, right, up = state.basis()
    unit = legend.height / state.frame_height  # display units per code length
    out = []
    for v, size in ((right, legend.height * nx / ny), (up, legend.height)):
        name, sign = axis_name(v)
        centre = float(state.target @ v) * unit
        out.append((f"{name} [{legend.length_unit}]", sign * (centre - size / 2), sign * (centre + size / 2)))
    return out


def _is_math(text):
    """The text is valid with matplotlib's $math$ (else it is written as it is)."""
    from matplotlib.mathtext import MathTextParser

    try:
        MathTextParser("path").parse(text)
        return True
    except ValueError:
        return False


def make_figure(img, state, legend, options=None):
    """
    The matplotlib Figure of a picture (RGB uint8) of an orthographic camera; options: see
    DEFAULT_FIGURE. Laid out in pixels: at its own dpi every pixel of the picture is one of the figure.
    """
    from matplotlib import patheffects
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.figure import Figure

    if not state.ortho:
        raise ValueError("a scientific figure needs an orthographic camera")
    opts = {**DEFAULT_FIGURE, **(options or {})}
    size = float(opts["font_size"])
    paper, ink = ("black", "white") if opts["dark"] else ("white", "black")
    ny, nx = img.shape[:2]
    dpi = max(nx, ny) / PICTURE_IN
    em = size * dpi / 72  # px
    fig = Figure(figsize=(nx / dpi, ny / dpi), dpi=dpi, facecolor=paper)
    renderer = FigureCanvasAgg(fig).get_renderer()

    def styled(ax):
        ax.tick_params(colors=ink, labelsize=size)
        for text in (ax.xaxis.label, ax.yaxis.label, ax.title, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
            text.set(color=ink, fontsize=size)
        for spine in ax.spines.values():
            spine.set_color(ink)

    boxes = []  # (axes, its x, width [px]); all start at the picture's bottom and have its height

    def add(x, width):
        ax = fig.add_axes((x / nx, 0, width / nx, 1), label=f"axes {len(boxes)}")
        boxes.append((ax, x, width))
        return ax

    ax = add(0, nx)
    (xlabel, x0, x1), (ylabel, y0, y1) = axes_of(state, legend, nx, ny)
    ax.imshow(img, extent=(x0, x1, y0, y1), aspect="auto", interpolation="none")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.ticklabel_format(useOffset=False)
    if opts["title"]:
        ax.set_title(opts["title"], parse_math=_is_math(opts["title"]))
    styled(ax)
    if legend.time and opts["time_opacity"] > 0:
        ax.annotate(legend.time, (0, 1), (0.6 * size, -0.6 * size), xycoords="axes fraction", textcoords="offset points", va="top",
                    fontsize=size, color="white", alpha=opts["time_opacity"],
                    path_effects=[patheffects.withStroke(linewidth=0.15 * size, foreground="black")])  # fmt: skip
    outer = [ax.get_tightbbox(renderer)]
    for bar in legend.colorbars:
        cax = add(math.ceil(outer[-1].x1 + 0.8 * em), round(1.2 * em))
        cb = fig.colorbar(ScalarMappable(Normalize(bar.lo, bar.hi), ListedColormap(np.asarray(lut(bar.cmap)))), cax=cax)
        cb.set_label(bar.label)
        cb.ax.ticklabel_format(useOffset=False)
        cb.outline.set_edgecolor(ink)
        styled(cax)
        outer.append(cax.get_tightbbox(renderer))

    # the figure's size, now that the size of the texts is known: the axes only move by whole pixels
    pad = 0.5 * em
    left, bottom = (math.ceil(pad - min(getattr(b, k) for b in outer)) for k in ("x0", "y0"))
    w, h = (o + math.ceil(pad + max(getattr(b, k) for b in outer)) for o, k in ((left, "x1"), (bottom, "y1")))
    fig.set_size_inches((w + 1e-3) / dpi, (h + 1e-3) / dpi)  # (not rounded down to a pixel less)
    for a, x, width in boxes:
        a.set_position(((left + x) / w, bottom / h, width / w, ny / h))
    return fig


def save_figure(filename, img, state, legend, options=None):
    """Write the figure of a picture (make_figure); the extension of filename (FORMATS) gives its format."""
    from matplotlib import style

    # matplotlib's own defaults: the same figure whatever the user's matplotlibrc; the texts of a PDF stay texts
    with style.context(["default", {"pdf.fonttype": 42}]):
        fig = make_figure(img, state, legend, options)
        fig.savefig(filename, dpi=fig.dpi, facecolor=fig.get_facecolor())

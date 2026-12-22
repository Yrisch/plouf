# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The marks drawn over a picture (the time, a watermark, a scale bar, colorbars), the same in the renders (compose) and in the
instant views (gui/viewfinder.py, at the view's resolution).

An overlay is a function (options, legend, scale) -> Mark or None (nothing to draw), in
OVERLAYS under the name of its options in look["overlays"] (campath.DEFAULT_OVERLAYS; every
overlay has "show", "size", "anchor" and "opacity"). It only says how large the mark is and how
to paint it; the placing, the outline, the opacity and the blending are done here for all of them. What it
writes comes from the legend (render/legend.py). Sizes are in px of a REF_HEIGHT tall frame,
scale converts them to the frame's: the same look at any resolution.
"""

import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..constants import REF_HEIGHT
from ..data.units import length_label, number
from ..path.campath import normalize_look
from .colormaps import lut, quantize

ANCHORS = ("top left", "top", "top right", "left", "right", "bottom left", "bottom", "bottom right")
WHITE = (255, 255, 255)
SCALE_BAR_MAX = 0.3  # the scale bar is the longest round length below this fraction of the frame height
COLORBAR_HEIGHT = 0.4  # of the frame height
OUTLINE_WIDTH = 0.05  # dark outline of the marks (readable over bright gas), × their size
OUTLINE_OPACITY = 0.8


@dataclass
class Mark:
    w: float  # its box [px]
    h: float
    margin: float  # between the box and the frame's edges [px]: the size of the mark's text
    paint: Callable  # paint(im, x, y): draws it on a transparent RGBA image, its box's top left corner at (x, y)


@functools.lru_cache(maxsize=32)
def text_font(size):
    """The font of the marks, size px high: matplotlib's DejaVu Sans, the same on every machine (it has ☉, ⊕, Σ, ⁻²)."""
    import matplotlib

    try:
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)
    except OSError:
        try:
            return ImageFont.load_default(size)  # Pillow's embedded scalable font (Pillow >= 10.1, FreeType)
        except (TypeError, ImportError, OSError):
            return ImageFont.load_default()  # fixed bitmap font, last resort


def text_mark(text, size):
    """A line of white text, size px high."""
    font = text_font(size)
    return Mark(font.getlength(text), size, size, lambda im, x, y: ImageDraw.Draw(im).text((x, y), text, fill=WHITE, font=font))


def text_size(opts, scale):
    """The size option in px of the frame."""
    return max(4, round(opts["size"] * scale))


def round_below(x):
    """The largest of 1, 2, 5 x 10^n not above x."""
    p = 10.0 ** math.floor(math.log10(x) + 1e-9)
    return float(f"{max(m for m in (1, 2, 5) if m == 1 or m * p <= x * (1 + 1e-9)) * p:.0e}")


def ticks(lo, hi):
    """[(value, text)]: the round values of a range, 3 to 8 of them."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return []
    step = round_below((hi - lo) / 3)
    ks = range(math.ceil(lo / step - 1e-6), math.floor(hi / step + 1e-6) + 1)
    if max(abs(lo), abs(hi)) >= 1e5 or step < 1e-4:
        return [(k * step, number(float(f"{k * step:.6g}"))) for k in ks]
    digits = max(0, -math.floor(math.log10(step) + 1e-9))
    return [(k * step, f"{k * step + 0.0:.{digits}f}") for k in ks]


def time_mark(opts, legend, scale):
    """The simulation time."""
    return text_mark(legend.time, text_size(opts, scale)) if legend.time else None


def watermark_mark(opts, legend, scale):
    """Who made the picture: a text, then a ©."""
    name = opts["text"].strip()
    if not name:
        return None
    return text_mark(name if name.endswith("©") else f"{name} ©", text_size(opts, scale))


def scale_bar_mark(opts, legend, scale):
    """A round length at the camera's target, written above its bar."""
    if not legend.height or not math.isfinite(legend.height):
        return None
    length = round_below(SCALE_BAR_MAX * legend.height)
    w = length / legend.height * scale * REF_HEIGHT  # px
    size = text_size(opts, scale)
    text = text_mark(length_label(length, legend.length_unit), size)
    width, tick, line = max(w, text.w), size / 2, max(1, round(size / 12))

    def paint(im, x, y):
        text.paint(im, x + (width - text.w) / 2, y)
        dr = ImageDraw.Draw(im)
        x0, y1 = round(x + (width - w) / 2), round(y + 1.4 * size + tick)
        x1, y0 = x0 + round(w), y1 - round(tick)
        ym = (y0 + y1 - line) // 2
        dr.rectangle((x0, ym, x1 - 1, ym + line - 1), fill=WHITE)
        for xe in (x0, x1 - line):  # its ends: the length is between their outer edges
            dr.rectangle((xe, y0, xe + line - 1, y1 - 1), fill=WHITE)

    return Mark(width, 1.4 * size + tick, size, paint)


def colorbar_mark(opts, legend, scale):
    """The colour ranges of the layers drawn: upright bars side by side, round values and the label on their right."""
    if not legend.colorbars:
        return None
    size = text_size(opts, scale)
    font = text_font(size)
    height, bar, gap, line = round(COLORBAR_HEIGHT * scale * REF_HEIGHT), max(2, round(0.7 * size)), 0.4 * size, max(1, round(size / 16))
    parts = []  # (colorbar, its ticks, width of their texts, offset)
    w = 0.0
    for cb in legend.colorbars:
        tk = ticks(cb.lo, cb.hi)
        tw = max((font.getlength(t) for _, t in tk), default=0.0)
        parts.append((cb, tk, tw, w))
        w += bar + gap + tw + gap + size + 2 * gap
    width = w - 2 * gap

    def paint(im, x, y):
        dr = ImageDraw.Draw(im)
        y = round(y)
        for cb, tk, tw, off in parts:
            x0 = round(x + off)
            rows = np.minimum((np.arange(height)[::-1] + 0.5) / height * 256, 255).astype(int)
            strip = np.repeat(quantize(lut(cb.cmap)[rows])[:, None], bar, axis=1)
            im.paste(Image.fromarray(strip), (x0, y))
            dr.rectangle((x0 - line, y - line, x0 + bar + line - 1, y + height + line - 1), outline=WHITE, width=line)
            for v, t in tk:
                yt = y + height * (1 - (v - cb.lo) / (cb.hi - cb.lo))
                yl = min(max(round(yt - line / 2), y), y + height - line)
                dr.rectangle((x0 + bar - bar // 3, yl, x0 + bar - 1, yl + line - 1), fill=WHITE)
                dr.text((x0 + bar + gap, yt), t, fill=WHITE, font=font, anchor="lm")
            n = math.ceil(font.getlength(cb.label))
            mask = Image.new("L", (n, 2 * size))  # the label, reading upwards
            ImageDraw.Draw(mask).text((0, size), cb.label, fill=255, font=font, anchor="lm")
            mask = mask.rotate(90, expand=True)
            im.paste((*WHITE, 255), (round(x0 + bar + 2 * gap + tw - size / 2), round(y + (height - n) / 2)), mask)

    return Mark(width, height, size, paint)


OVERLAYS = {"time": time_mark, "watermark": watermark_mark, "scale_bar": scale_bar_mark, "colorbar": colorbar_mark}


def place(mark, anchor, nx, ny, used=0.0):
    """
    Top left corner of a mark's box on an nx x ny frame. used: px already taken at this anchor
    by other marks, from the edge inwards.
    """
    x, y = _corner(mark, anchor, nx, ny)
    if "top" in anchor:
        return x, y + used
    if "bottom" in anchor:
        return x, y - used
    return (x + used if anchor == "left" else x - used), y


def _corner(mark, anchor, nx, ny):
    """Where a mark alone at its anchor goes."""
    x = mark.margin if "left" in anchor else nx - mark.w - mark.margin if "right" in anchor else (nx - mark.w) / 2
    y = mark.margin if "top" in anchor else ny - mark.h - mark.margin if "bottom" in anchor else (ny - mark.h) / 2
    return x, y


def outlined(im, width):
    """The RGBA pixels of a painted mark with a soft dark outline under it, about width px wide."""
    px = np.array(im).astype(np.float64)
    a = px[..., 3:] / 255
    around = np.asarray(im.getchannel("A").filter(ImageFilter.GaussianBlur(width)), dtype=np.float64)[..., None] / 255
    under = OUTLINE_OPACITY * np.minimum(4 * around, 1.0)  # x 4: full close to the mark, however thin it is
    alpha = a + under * (1 - a)
    px[..., :3] *= a / np.maximum(alpha, 1e-9)  # over black
    px[..., 3:] = 255 * alpha
    return np.round(px).astype(np.uint8)


def patches(look, legend, nx, ny):
    """
    The overlays a look shows on an nx x ny frame, as small images to blend over it: a list of
    (x, y, (h, w, 4) uint8 RGBA, alpha not premultiplied), x, y the pixel of its top left corner.
    """
    out = []
    if legend is None:
        return out
    options = normalize_look(look)["overlays"]
    used = {}  # anchor -> px taken there
    for name, make in OVERLAYS.items():
        opts = options[name]
        mark = make(opts, legend, ny / REF_HEIGHT) if opts["show"] else None
        if mark is None:
            continue
        anchor = opts["anchor"]
        x, y = place(mark, anchor, nx, ny, used.get(anchor, 0.0))
        used[anchor] = used.get(anchor, 0.0) + (mark.w if anchor in ("left", "right") else mark.h) + mark.margin
        pad = math.ceil(mark.margin)  # what a mark draws out of its box (descenders)
        x0, y0 = math.floor(x) - pad, math.floor(y) - pad
        im = Image.new("RGBA", (math.ceil(mark.w) + 2 * pad + 1, math.ceil(mark.h) + 2 * pad + 1), (*WHITE, 0))
        mark.paint(im, x - x0, y - y0)
        px = outlined(im, OUTLINE_WIDTH * mark.margin)
        if opts["opacity"] < 1:
            px[..., 3] = np.round(px[..., 3] * max(opts["opacity"], 0.0))
        out.append((x0, y0, px))
    return out


def draw_overlays(img, look, legend):
    """The overlays of a look blended over a uint8 RGB frame (a new image if there are any)."""
    ny, nx = img.shape[:2]
    todo = patches(look, legend, nx, ny)
    if not todo:
        return img
    im = Image.fromarray(img)
    for x, y, px in todo:
        patch = Image.fromarray(px)
        im.paste(patch, (x, y), patch)
    return np.asarray(im)

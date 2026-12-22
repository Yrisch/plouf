# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The marks drawn over a picture (the time, ...), the same in the renders (compose) and in the
instant views (gui/viewfinder.py, at the view's resolution).

An overlay is a function (options, legend, scale) -> Mark or None (nothing to draw), in
OVERLAYS under the name of its options in look["overlays"] (campath.DEFAULT_OVERLAYS; every
overlay has "show", "size", "anchor" and "opacity"). It only says how large the mark is and how
to paint it; the placing, the opacity and the blending are done here for all of them. What it
writes comes from the legend (render/legend.py). Sizes are in px of a REF_HEIGHT tall frame,
scale converts them to the frame's: the same look at any resolution.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..constants import REF_HEIGHT
from ..path.campath import normalize_look

ANCHORS = ("top left", "top", "top right", "left", "right", "bottom left", "bottom", "bottom right")
WHITE = (255, 255, 255)


@dataclass
class Mark:
    w: float  # its box [px]
    h: float
    margin: float  # between the box and the frame's edges [px]
    paint: Callable  # paint(draw, x, y): draws it on a transparent ImageDraw, its box's top left corner at (x, y)


def text_font(size):
    """The font of the marks, size px high."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size)  # Pillow's embedded scalable font (Pillow >= 10.1, FreeType)
        except (TypeError, ImportError, OSError):
            return ImageFont.load_default()  # fixed bitmap font, last resort


def text_mark(text, size):
    """A line of white text, size px high."""
    font = text_font(size)
    return Mark(font.getlength(text), size, size, lambda dr, x, y: dr.text((x, y), text, fill=WHITE, font=font))


def time_mark(opts, legend, scale):
    """The simulation time."""
    return text_mark(legend.time, max(4, round(opts["size"] * scale))) if legend.time else None


OVERLAYS = {"time": time_mark}


def place(mark, anchor, nx, ny):
    """Top left corner of a mark's box on an nx x ny frame."""
    x = mark.margin if "left" in anchor else nx - mark.w - mark.margin if "right" in anchor else (nx - mark.w) / 2
    y = mark.margin if "top" in anchor else ny - mark.h - mark.margin if "bottom" in anchor else (ny - mark.h) / 2
    return x, y


def patches(look, legend, nx, ny):
    """
    The overlays a look shows on an nx x ny frame, as small images to blend over it: a list of
    (x, y, (h, w, 4) uint8 RGBA, alpha not premultiplied), x, y the pixel of its top left corner.
    """
    out = []
    if legend is None:
        return out
    options = normalize_look(look)["overlays"]
    for name, make in OVERLAYS.items():
        opts = options[name]
        mark = make(opts, legend, ny / REF_HEIGHT) if opts["show"] else None
        if mark is None:
            continue
        x, y = place(mark, opts["anchor"], nx, ny)
        pad = math.ceil(mark.margin)  # what a mark draws out of its box (descenders)
        x0, y0 = math.floor(x) - pad, math.floor(y) - pad
        im = Image.new("RGBA", (math.ceil(mark.w) + 2 * pad + 1, math.ceil(mark.h) + 2 * pad + 1), (*WHITE, 0))
        mark.paint(ImageDraw.Draw(im), x - x0, y - y0)
        px = np.array(im)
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

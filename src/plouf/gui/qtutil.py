# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Small Qt helpers shared by the widgets."""

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QImage, QPen, QPolygonF

AXIS_COLORS = {"X": (240, 80, 80), "Y": (110, 220, 110), "Z": (90, 150, 255)}  # RGB of the simulation's axes, everywhere


def np_to_qimage(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def rgba_to_qimage(px):
    """(h, w, 4) uint8 RGBA, alpha not premultiplied (render/overlays.py patches) -> QImage."""
    px = np.ascontiguousarray(px, dtype=np.uint8)
    h, w, _ = px.shape
    return QImage(px.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def rgb32_to_qimage(px):
    """(h, w) uint32 0xffRRGGBB pixels (compose.proxy_frame) -> QImage, no per-channel repacking."""
    px = np.ascontiguousarray(px, dtype=np.uint32)
    h, w = px.shape
    return QImage(px.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()


def fit_rect(w, h, aspect):
    """Largest rect of the given aspect centred in (w, h)."""
    if w / max(h, 1) > aspect:
        rw, rh = h * aspect, h
    else:
        rw, rh = w, w / aspect
    return QRectF((w - rw) / 2, (h - rh) / 2, rw, rh)


def draw_dots(p, xs, ys, radius, color):
    """Round dots of one size and colour in a single drawPoints call (much faster than ellipses)."""
    if len(xs) == 0:
        return
    pen = QPen(color, 2 * radius)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawPoints(QPolygonF([QPointF(x, y) for x, y in zip(xs.tolist(), ys.tolist())]))


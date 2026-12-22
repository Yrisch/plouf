# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Colour tables of the colormaps (names, or fades between them), for the pictures and their colorbars."""

import numpy as np

_LUTS = {}
_LUTS8 = {}


def lut(spec):
    """
    (256, 3) colour table of a colormap spec: a name (float32, cached), or [(name, weight),
    ...], a fade between colormaps (float64, the weighted mean of their tables: the same
    as fading the colours of the pixels, which are looked up at the same index).
    """
    if not isinstance(spec, str):
        return sum(w * lut(name).astype(np.float64) for name, w in spec)
    if spec not in _LUTS:
        import matplotlib

        _LUTS[spec] = (matplotlib.colormaps[spec](np.linspace(0, 1, 256))[:, :3]).astype(np.float32)
    return _LUTS[spec]


def lut8(spec):
    """The colormap as the uint8 pixels compose() makes of it (same rounding)."""
    if not isinstance(spec, str):
        return quantize(lut(spec))  # a fade: a new table every frame, not kept
    if spec not in _LUTS8:
        _LUTS8[spec] = quantize(lut(spec).astype(np.float64))
    return _LUTS8[spec]


def quantize(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

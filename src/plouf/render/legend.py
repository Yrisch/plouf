# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What a frame says beside its picture, as plain data in the display units: written on it by
render/overlays.py. make_legend builds it for the renders (FrameRenderer) and for the instant
views (the editor), so both say the same.
"""

import math
from dataclasses import dataclass

from ..data.quantities import label as range_label
from ..data.units import time_label, unit_cgs, unit_label
from ..path.campath import layer_looks


@dataclass(frozen=True)
class Colorbar:
    """The colour range of a layer drawn."""

    label: str  # what is drawn and its unit, e.g. "log Σ [M☉/pc²]"
    lo: float  # its range in the display unit (log10 of the values on a log scale)
    hi: float
    cmap: object  # colormap spec (render/colormaps.py lut)


@dataclass(frozen=True)
class Legend:
    time: str = None  # the dump's time ("t = 5.24 Myr"), None: unknown
    # height of the frame on the plane through the camera's target (a length on screen is exact
    # there only in perspective, everywhere in an orthographic view), None: unknown
    height: float = None
    length_unit: str = ""  # its unit
    colorbars: tuple = ()  # a Colorbar per layer drawn, bottom first


def make_legend(state, look, code, time, display, names=None):
    """
    The legend of the view of a camera state with a look. code: the dump's code units
    ("udist", "umass", "utime" in cgs; None: unknown); time: its time [code] or None;
    display(layer, quantity, slice) -> (unit label, cgs value of the display unit) of what a
    layer is drawn as (data/quantities.py display); names: the layers there are (None: all).
    """
    units = look.get("units")
    shown = [(n, o) for n, o in layer_looks(look, state) if names is None or n in names]
    bars = []
    for name, opts in shown:
        quantity, scale = opts["quantity"], opts["scale"]
        unit, cgs = display(name, quantity, state.slice)
        text = range_label(quantity, unit, scale, state.slice)
        lo, hi = ((c / cgs if scale == "linear" else c - math.log10(cgs)) for c in opts["clim"])
        bars.append(Colorbar(text if len(shown) == 1 else f"{name}: {text}", lo, hi, opts["cmap"]))
    if code is None:
        return Legend(colorbars=tuple(bars))
    length = (1, 0, 0)
    return Legend(
        time=None if time is None else time_label(time, code, units),
        # (rounded: the same legend while the camera only turns, the instant views do not draw it again)
        height=float(f"{state.frame_height * code['udist'] / unit_cgs(units, length, code):.7g}"),
        length_unit=unit_label(units, length),
        colorbars=tuple(bars),
    )

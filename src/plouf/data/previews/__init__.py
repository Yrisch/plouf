# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Previews: what the instant views (viewfinder proxy, world view) draw of a dump while
the real render is not there, read in the background by the proxy cache
(data/proxycache.py) from each dump, so scrubbing and playing show the right dump at once.

A preview depends on the kind of the layer it shows, and a kind may have none: then
the viewfinder shows the real render once it is done, and meanwhile the sample the
render process's scene sends with the loaded dump, if it gives one (scenes gas_sample). One module per kind, registered in PREVIEWS,
with preview(dump, layer, n) -> dict or None. The dict has "type" (what the instant
views draw), "time", "load_time" (filled here) and:

    type "points"   "pos" (m, 3) float32 [code units], "size" (m,) float32 [code units]
                    or None (then a plain splat), "weight" [code mass per point, or (m,) one each],
                    "nalive": elements the sample stands for, "whole": True if every point must be
                    drawn (cells side by side; else the views may draw half of them, heavier)

SPH particles make one (previews/sph.py), and so do AMR grids, their small cells merged (previews/amr.py);
moving mesh cells could too.

The preview of a dump is that of its main (gas) layer; "layers" holds those of the other
layers asked for (the ticked ones), {name: preview} (only layers whose kind gives points).
A layer drawn as one of its quantities (data/quantities.py) has its elements' values of it
in its preview's "values" (physical unit), "quantity" naming it.
"""

import importlib
import time

import numpy as np

PREVIEWS = {  # layer kind -> module in this package
    "sph": "sph",
    "particles": "sph",
    "amr": "amr",
}


def point_weights(mass, n, total):
    """
    What each of the n points of a sample weighs, so that together they weigh total [code mass]
    (the splats, render/proxy.py, then give code columns and densities): one number for all, or
    one each (float32) in proportion to their masses if those differ (dark matter of several resolutions).
    """
    if np.ndim(mass) and n and np.ptp(mass) > 0:
        return (mass * (total / np.sum(mass, dtype=float))).astype(np.float32)
    return total / max(n, 1)


def preview_function(kind):
    """The preview function of a layer kind, None if the kind has none."""
    mod = PREVIEWS.get(kind)
    return None if mod is None else importlib.import_module(f".{mod}", __name__).preview


def make_preview(fmt, path, n, layers=(), quantities=None):
    """
    The preview of the main (gas) layer of a dump (None: its kind has no preview), with those of
    the layers named in layers in its "layers"; quantities: {layer name: quantity} of the
    layers drawn as a quantity, whose values the previews carry. Runs in worker processes.
    """
    quantities = quantities or {}
    make = lambda f, lay: f(dump, lay, n, quantities[lay.name]) if quantities.get(lay.name) else f(dump, lay, n)  # noqa: E731
    from ..readers import get_reader

    t0 = time.perf_counter()
    dump = get_reader(fmt, path).open(path)
    layer = dump.main
    fn = None if layer is None else preview_function(layer.kind)
    if fn is None:
        return None
    p = make(fn, layer)
    if p is None:
        return None
    p["layers"] = {}
    for name in layers:
        if name == layer.name or name not in dump:
            continue
        f = preview_function(dump[name].kind)
        e = None if f is None else make(f, dump[name])
        if e is not None and e["type"] == "points":
            p["layers"][name] = e
    p["load_time"] = time.perf_counter() - t0
    return p

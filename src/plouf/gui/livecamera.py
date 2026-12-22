# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What both modes do to their live camera (the view's, or the movie's at the playhead): LiveCamera,
which gives them the tools' actions, and the fit of the colour ranges on their samples.
"""

import math

import numpy as np

from ..data.quantities import default_scale
from ..path.campath import layer_looks
from ..render.proxy import sample_cgs, splat_layer
from .frame import AXIS_VIEWS


class LiveCamera:
    """
    The actions of the tools (frame.ViewTools) on a mode's live camera. The mode (Editor, ViewMode)
    has: live, look, sample (positions of the gas's, None without one), preview_size(cap),
    live_changed(), commit().
    """

    def axis_view(self, key):
        """Look at the target from an axis (frame.AXIS_VIEWS), at the same distance."""
        _, side, up, _ = AXIS_VIEWS[key]
        self.live.look_from(side, up)
        self.live_changed()
        self.commit()

    def recentre(self):
        """Target the centre of the gas, at a distance that shows most of it; nothing is followed any more."""
        if self.sample is None:
            return
        self.live.frame_sphere(*mass_sphere(self.sample, self.weight, 0.9))
        self.live.follow, self.live.ride = None, False
        self.live_changed()
        self.commit()

    def set_ortho(self, on):
        """Orthographic, or in perspective."""
        self.live.ortho = bool(on)
        self.live_changed()
        self.commit()

    def set_slice(self, on):
        """A slice, or whole columns: the ranges refitted (densities on a plane, not columns)."""
        self.live.slice = bool(on)
        refit_ranges(self, self.look, self.live, *self.preview_size(cap=320))
        self.live_changed()
        self.commit()


def mass_sphere(pos, weight, fraction):
    """(centre, radius) of a sample: its median point along each axis, and the distance within which this fraction of its mass is."""
    if np.ndim(weight) == 0:
        c = np.median(pos, axis=0).astype(float)
        return c, float(np.percentile(np.linalg.norm(pos - c, axis=1), 100 * fraction))

    def at(x, f):  # where a fraction f of the mass is below
        order = np.argsort(x)
        below = np.cumsum(weight[order], dtype=float)
        return float(x[order[np.searchsorted(below, f * below[-1])]])

    c = np.array([at(x, 0.5) for x in pos.T])
    return c, at(np.linalg.norm(pos - c, axis=1), fraction)


def sample_entries(e):
    """
    From a preview (type "points"): the extra of the gas sample ({"values", "quantity"} when
    it carries a quantity's, "whole"), and the samples of the other layers drawn ({name: {"pos",
    "weight", "size", ["values", "quantity"]}}, render/proxy.py splat_layer).
    """
    pick = lambda p: {k: p[k] for k in ("values", "quantity", "value_cgs", "code", "whole") if k in p}  # noqa: E731
    return pick(e), {k: {"pos": v["pos"], "weight": v["weight"], "size": v["size"], **pick(v)} for k, v in e.get("layers", {}).items()}


def fit_clim(owner, name, state, nx, ny, quantity=None):
    """
    (scale, range) fitting a layer in the view of state, from owner's samples (the
    Editor's or the ViewMode's: the gas's, or layer_samples), the range in cgs (log10 of
    it on a log scale, data/units.py): its column (on a slice its density) from the 20th
    to the 99.7th percentile of its splat; a quantity, its average along the rays from the
    2nd to the 98th percentile, log10 when it is positive everywhere (data/quantities.py
    default_scale). None without a sample of it (or one that does not carry the quantity yet).
    """
    if name == "gas":
        s = {"pos": owner.sample, "weight": owner.weight, "size": getattr(owner, "sample_size", None), **getattr(owner, "sample_values", {})}
    else:
        s = dict(owner.layer_samples.get(name, {"pos": None}))
    if s["pos"] is None:
        return None
    if not state.slice and not s.get("whole"):
        s["size"] = None  # plain splat: cheap, enough for percentiles
    plane = splat_layer(s, state, nx, ny, quantity=quantity, dtype=np.float64)
    if plane is None:
        return None
    unit = sample_cgs(s, quantity, state.slice)  # the map in code units: the range in cgs
    if quantity is None:
        nz = plane[plane > 0]
        if not nz.size:
            return None
        lo, hi = np.log10(np.percentile(nz, [20, 99.7])) + math.log10(unit)
        return "log", (float(lo), float(hi))
    scale = default_scale(s["values"])
    v = plane[np.isfinite(plane)]
    if scale == "log":
        v = np.log10(v[v > 0])
    if not v.size:
        return None
    lo, hi = np.percentile(v, [2, 98])
    if hi - lo < 1e-6 * max(abs(hi), 1):
        lo, hi = (lo - 0.5, hi + 0.5) if scale == "log" else (lo - 0.5 * max(abs(lo), 1e-30), hi + 0.5 * max(abs(hi), 1e-30))  # uniform: around it
    if scale == "log":
        return scale, (float(lo + math.log10(unit)), float(hi + math.log10(unit)))
    return scale, (float(lo * unit), float(hi * unit))


AUTO_CMAPS = {"log": "inferno", "linear": "coolwarm"}  # a layer's colormap by its scale, while it is one of these


def set_scale(opts, scale):
    """A layer's scale fitted (opts: its look options): its colormap follows it, unless the user chose another one than AUTO_CMAPS's."""
    if opts.get("cmap") in AUTO_CMAPS.values():
        opts["cmap"] = AUTO_CMAPS[scale]
    opts["scale"] = scale


def refit_ranges(owner, look, state, nx, ny):
    """Fit the range of every layer drawn on a camera state (its own value: a slice's ranges are of densities). The layers not fitted yet (no sample)."""
    missing = []
    for name, opts in layer_looks(look):
        f = fit_clim(owner, name, state, nx, ny, opts["quantity"])
        if f is None:
            missing.append(name)
        else:
            set_layer_clim(state, name, f[1])
    return missing


def set_layer_clim(state, name, clim):
    """A layer's Σ range on a camera state: the gas's is state.clim, the others' in state.layers."""
    if name == "gas":
        state.clim = clim
    else:
        state.layers.setdefault(name, {})["clim"] = clim

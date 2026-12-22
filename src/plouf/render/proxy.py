# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The instant views (viewfinder proxy, world view): column density estimates from a
sample of the gas and their colours, approximate on purpose for speed: float32
projection and grids, colours from tables indexed by the float32 bits of the column.
Never imported by a real render (render/frame.py, render/server.py, render_movie: they
go through compose's exact path; tested).
"""

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from ..constants import QUANTITY_EMPTY_BELOW
from ..data.quantities import COLUMN_DIMS, DENSITY_DIMS
from ..data.units import code_cgs
from ..kernels import image as kimage
from ..kernels import sph as ksph
from ..kernels import splat as ksplat
from ..kernels.sph import SUPPORT
from ..path.camera import ZNEAR, pixel_size, project, slice_feet
from ..path.campath import DEFAULT_LAYER_LOOK, layer_at, layer_looks, normalize_look
from .colormaps import lut, lut8, quantize
from .compose import disc_cover, display_plane, empty_pixels, gas_index, sink_discs



def splat_column(pts, weights, state, nx, ny, smooth=0.7):
    """
    Cheap column density estimate from a particle subsample: each particle deposits
    weight / (pixel area at its depth) in its pixel. Same units as the real render
    if weights are particle masses in Msun and positions in code units with the
    area converted by the caller.
    """
    sx, sy, z = project(state, pts, nx, ny)
    ok = (z > ZNEAR) & (sx >= 0) & (sx < nx) & (sy >= 0) & (sy < ny)
    ix = sx[ok].astype(np.int64)
    iy = sy[ok].astype(np.int64)
    area = pixel_size(state, z[ok], ny) ** 2
    w = weights[ok] if np.ndim(weights) else np.full(ix.shape, float(weights))
    img = np.bincount(iy * nx + ix, weights=w / area, minlength=nx * ny).reshape(ny, nx)
    if smooth:
        img = gaussian_filter(img, smooth)
    return img

SPLAT_SIGMA_H = 0.548  # Gaussian with the second moment of the M4 column kernel, in smoothing lengths
SPLAT_SIGMA_MIN = 0.7  # px: the smallest blur (unresolved particles)


def splat_sph(pts, h, weights, state, nx, ny, dtype=np.float64):
    """
    Column density estimate from a particle subsample with smoothing lengths (the proxy
    sample's, grown for the sampling): each particle is a Gaussian of its kernel's width
    on screen (at least SPLAT_SIGMA_MIN px), sharp where the gas is dense and smooth where
    it is diffuse, at any resolution. Particles are sorted by width into classes a factor
    sqrt(2) apart, each deposited (bilinear) on a grid where its width is 0.7-1.4 px
    (halving the resolution per factor 2) and blurred once per class; the grids are
    upsampled and summed. Much cheaper than the native renderer's kernel splatting (a few
    ms for 400k particles in a full HD frame), within ~0.1 dex of it. Units as splat_column.
    The per particle pass (projection in float32, as project() does with the lens shift,
    culling, classes, deposit) is kernels/splat.py; grids are float32, dtype the result's.
    """
    d, r, u = state.basis()
    z0 = 0.0
    if state.ortho:
        d, z0 = np.zeros(3), state.distance  # the same depth for all (project)
    nlev = max(0, int(math.log2(max(nx, ny) / 8)))
    grids = ksplat.class_grids(
        pts, h, weights, np.concatenate((d, r, u)), state.pos, z0, 0.5 * nx * (1.0 - state.shift), 0.5 * ny,
        ny / (2 * math.tan(math.radians(state.fov) / 2)), ZNEAR, nx, ny, nlev, SPLAT_SIGMA_H, SPLAT_SIGMA_MIN,
    )  # fmt: skip
    acc = grids[-1]  # the widest, on the coarsest grid
    for L in range(nlev, -1, -1):  # coarse to fine: upsample what is accumulated, add this level
        mx, my = -(-nx // 2**L), -(-ny // 2**L)
        if acc is not None and L < nlev:
            acc = _upsample2(acc)[:my, :mx]
        for k in (0, 1):
            img = grids[2 * L + k]
            if img is None:
                continue
            s_level = SPLAT_SIGMA_MIN * 2 ** ((k + 0.5) / 2) if L else SPLAT_SIGMA_MIN * 1.2
            gaussian_filter(img, math.sqrt(max(s_level**2 - 0.17, 0.0)), output=img, truncate=3.0)  # bilinear adds ~0.4 px
            if acc is None:
                acc = img
            else:
                acc += img
    return acc.astype(dtype, copy=False) if acc is not None else np.zeros((ny, nx), dtype)


def sample_cgs(s, quantity=None, slice=False):
    """cgs value of the unit of splat_layer's map of sample s (code units: its "code"; a quantity's: its "value_cgs"; 1 if unknown)."""
    if quantity is not None:
        return float(s.get("value_cgs", 1.0))
    code = s.get("code")
    return 1.0 if code is None else code_cgs(DENSITY_DIMS if slice else COLUMN_DIMS, code)


def thinned(weight, k):
    """The weights of every k-th point of a sample (one weight for all, or one each), k times heavier."""
    return (weight[::k] if np.ndim(weight) else weight) * k


def splat_layer(s, state, nx, ny, k=1, quantity=None, dtype=np.float32):
    """
    A layer's map in the instant views from its sample s ({"pos", "weight", "size" or None, "whole" if none of its points
    can be left out: k is then 1, and "values", "quantity" when it carries a quantity's values; previews/), every k-th
    point (k times heavier): its column [code units, sample_cgs], or a quantity averaged along the rays,
    density weighted like the real render (sum w A / sum w, NaN where empty). None when the
    sample does not carry that quantity (read again: nothing to show of it yet).
    """
    if s.get("whole"):
        k = 1
    pos, size, w = s["pos"][::k], s.get("size"), thinned(s["weight"], k)
    if quantity is not None and s.get("quantity") != quantity:
        return None
    if getattr(state, "slice", False):
        return _slice_layer(s, state, nx, ny, k, quantity, dtype)

    def splat(weights):
        if size is not None:  # kernels k^(1/3) wider for k times fewer points
            return splat_sph(pos, size[::k] * k ** (1 / 3), weights, state, nx, ny, dtype=dtype)
        return splat_column(pos, weights, state, nx, ny, smooth=max(0.7, nx / 640))  # points without sizes

    den = splat(w)
    if quantity is None:
        return den
    num = splat(w * s["values"][::k].astype(np.float64))
    return kimage.weighted_mean(num, den, QUANTITY_EMPTY_BELOW).astype(dtype)


def _slice_layer(s, state, nx, ny, k, quantity, dtype):
    """
    splat_layer on a slice plane: the SPH interpolation of the sample (its grown smoothing
    lengths) at the pixel centres, serial (the GUI process), like the real render's
    slice_render: density [code units] or the quantity density weighted. None without sizes.
    """
    size = s.get("size")
    if size is None:
        return None  # points without sizes: no slice of them (the real render shows it)
    pos, h = s["pos"][::k], size[::k] * k ** (1 / 3)
    cut = slice_feet(state, pos, h, nx, ny, SUPPORT)
    if cut is None:
        return np.zeros((ny, nx), dtype)
    idx, sx, sy, dz, ps = cut
    w = thinned(s["weight"], k)
    w = w[idx].astype(np.float64) if np.ndim(w) else np.full(len(idx), w)
    ws = [w] if quantity is None else [w, w * s["values"][::k][idx]]
    out = ksph.slice_deposit(sx, sy, dz, h[idx], np.array(ws), ps, nx, ny, parallel=False)
    if quantity is None:
        return out[0].astype(dtype)
    return kimage.weighted_mean(out[1], out[0], QUANTITY_EMPTY_BELOW).astype(dtype)


def _upsample2(a):
    """Linear upsampling by 2 of a pixel grid (pixel centres aligned as scipy zoom grid_mode), edges held."""
    p = np.pad(a, 1, mode="edge")
    rows = np.empty((2 * a.shape[0], p.shape[1]), a.dtype)
    rows[0::2] = 0.75 * p[1:-1] + 0.25 * p[:-2]
    rows[1::2] = 0.75 * p[1:-1] + 0.25 * p[2:]
    out = np.empty((rows.shape[0], 2 * a.shape[1]), a.dtype)
    out[:, 0::2] = 0.75 * rows[:, 1:-1] + 0.25 * rows[:, :-2]
    out[:, 1::2] = 0.75 * rows[:, 1:-1] + 0.25 * rows[:, 2:]
    return out


_LUTS32 = {}


def lut32(name):
    """The colormap of lut8 packed as 0xffRRGGBB uint32 (QImage Format_RGB32): one gather per pixel instead of three."""
    if not isinstance(name, str):  # a fade (compose.lut): not kept
        c = lut8(name).astype(np.uint32)
        return np.uint32(0xFF000000) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    if name not in _LUTS32:
        c = lut8(name).astype(np.uint32)
        _LUTS32[name] = np.uint32(0xFF000000) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    return _LUTS32[name]


# the instant views' colour index, without a log per pixel: a table indexed by the top
# FAST_BITS bits of the float32 column (sign, exponent, the first mantissa bits), each entry
# gas_index of the middle of its bucket. Buckets are 2^-(FAST_BITS - 9) wide in relative
# terms (~1e-4 dex): a pixel is at most one colormap step off, on a step boundary only.
FAST_BITS = 21
_FAST_SHIFT = 32 - FAST_BITS
_FAST_TABLES = {}  # (kind, clim[, cmap]) -> table, a few kept (rebuilt in ~30 ms when the colour range changes)


def _fast_table(key, build):
    t = _FAST_TABLES.get(key)
    if t is None:
        if len(_FAST_TABLES) >= 8:
            _FAST_TABLES.pop(next(iter(_FAST_TABLES)))
        t = _FAST_TABLES[key] = build()
    return t


def _index_table(clim):
    def build():
        mid = (np.arange(2**FAST_BITS, dtype=np.uint32) << _FAST_SHIFT) | np.uint32(1 << (_FAST_SHIFT - 1))
        with np.errstate(invalid="ignore"):
            return gas_index(mid.view(np.float32).astype(np.float64), clim)  # negative and NaN buckets: index 0

    return _fast_table(("index", tuple(clim)), build)


def _colour_table(clim, cmap):
    return _fast_table(("rgb32", tuple(clim), cmap), lambda: lut32(cmap)[_index_table(clim)])


def _fast_bits(sigma):
    """Bucket of each pixel in the fast tables: the top FAST_BITS bits of its float32 value."""
    return np.ascontiguousarray(sigma, dtype=np.float32).view(np.uint32) >> np.uint32(_FAST_SHIFT)


def gas_index_fast(sigma, clim):
    """
    gas_index for the instant views only (a table lookup, no log: ~10x faster on a full HD
    frame): a pixel can be one colormap step away from gas_index. Never for the renders.
    """
    return _index_table(clim)[_fast_bits(sigma)]


def _blended_frame(sigma, state, look, sinks, layers, shown):
    """proxy_frame of several layers: blend_layers with the fast colour index, then the discs, in float32."""
    ny, nx = sigma.shape
    out = None
    for name, opts in shown:
        sg = sigma if name == "gas" else layers.get(name)
        if sg is None:
            continue  # its preview not read yet
        empty = empty_pixels(sg, opts)
        sg, clim = display_plane(sg, opts, opts["clim"])
        idx = _index_table(clim)[_fast_bits(sg)]
        rgb = lut(_coarse_fade(opts["cmap"])).astype(np.float32)[idx]
        if out is None:
            out = rgb
            if empty is not None:
                out[empty] = 0
        else:
            a = (np.float32(opts["opacity"]) * idx.astype(np.float32) / np.float32(255))[..., None]
            if empty is not None:
                a[empty] = 0
            out = out * (1 - a) + rgb * a
    if out is None:
        out = np.zeros((ny, nx, 3), np.float32)
    if look.get("show_cores", True) and sinks is not None and len(sinks["core_pos"]):
        sx, sy, rad, col = sink_discs(state, look, sinks, nx, ny)
        pix, T = disc_cover(ny, nx, sx, sy, rad)
        flat = out.reshape(-1, 3)
        col = np.asarray(col, dtype=np.float32)
        flat[pix] = col + (flat[pix] - col) * T[:, None].astype(np.float32)
    c = quantize(out).astype(np.uint32)
    return np.uint32(0xFF000000) | (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]


def _coarse_fade(spec, steps=32):
    """A colormap fade with its weights rounded to 1/steps: the cached colour tables are reused along the fade."""
    if isinstance(spec, str):
        return spec
    w = [(n, round(x * steps) / steps) for n, x in spec]
    w = [(n, x) for n, x in w if x > 0]
    total = sum(x for _, x in w)
    return w[0][0] if len(w) == 1 else tuple((n, x / total) for n, x in w)


def proxy_frame(sigma, state, look, sinks=None, layers=None, units=None):
    """
    The viewfinder proxy's frame: (ny, nx) uint32 0xffRRGGBB pixels (QImage Format_RGB32).
    compose()'s instant path with the packed pixels read straight from a table indexed by
    the float32 bits of the column (gas_index_fast, no log per pixel): ~10x cheaper on a
    full HD frame. Pixels are those of compose except where the index is one step off (on a
    colormap step boundary). Approximate on purpose: never for a real render (compose).

    sigma: the gas column; layers: {name: column} of the other layers drawn (their
    previews' splats); units: {name: cgs value of the unit of its map} ("gas" too; sample_cgs;
    missing: 1, the map in cgs). With any of them shown, the layers are blended like compose's
    blend_layers, in float32.
    """
    units = units or {}
    shown = [(n, dict(o, unit=units.get(n, 1.0))) for n, o in layer_looks(look, state)]
    if (layers and any(name in layers for name, _ in shown)) or any(o["quantity"] is not None for _, o in shown):
        return _blended_frame(sigma, state, look, sinks, layers, shown)
    ny, nx = sigma.shape
    gas = layer_at(normalize_look(look)["layers"].get("gas", DEFAULT_LAYER_LOOK), "gas", state)  # the previews are of the gas
    gas["unit"] = units.get("gas", 1.0)
    show_gas, cmap = gas["show"], _coarse_fade(gas["cmap"])
    sigma, clim = display_plane(sigma, gas, gas["clim"])
    bits = _fast_bits(sigma) if show_gas else None
    out = _colour_table(clim, cmap)[bits] if show_gas else np.full((ny, nx), 0xFF000000, np.uint32)
    if look.get("show_cores", True) and sinks is not None and len(sinks["core_pos"]):
        sx, sy, rad, col = sink_discs(state, look, sinks, nx, ny)
        pix, T = disc_cover(ny, nx, sx, sy, rad)
        if show_gas:
            bg = lut(cmap)[_index_table(clim)[bits.reshape(-1)[pix]]].astype(np.float64)
        else:
            bg = np.zeros((len(pix), 3))
        c = quantize(np.asarray(col, dtype=float) + (bg - np.asarray(col, dtype=float)) * T[:, None]).astype(np.uint32)
        out.reshape(-1)[pix] = np.uint32(0xFF000000) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    return out

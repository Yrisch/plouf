# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Frame compositing: gas column density colormap, core / marker discs, star layer, label.
The exact path of every real render (float64 columns, render/frame.py); the instant
views use render/proxy.py, which builds on the colormaps and discs here.
"""

import math

import numpy as np

from ..kernels import image as kimage
from ..path.camera import ZNEAR, near_slice, pixel_size, project
from ..path.campath import DEFAULT_LAYER_LOOK, DEFAULT_LOOK, layer_at, normalize_look

LABEL_REF_HEIGHT = 1080  # label_size is in pixels of a 1080 px tall frame (same look at any resolution)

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
        return _quantize(lut(spec))  # a fade: a new table every frame, not kept
    if spec not in _LUTS8:
        _LUTS8[spec] = _quantize(lut(spec).astype(np.float64))
    return _LUTS8[spec]


def _quantize(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def gas_index(sigma, clim):
    """Colormap index (uint8) of each pixel of a column density map [Msun/pc^2], log scale between 10**clim."""
    return kimage.gas_index(sigma, clim)


def display_plane(plane, opts, clim):
    """
    (plane, clim) for gas_index from a layer's map and its options: a column density or a
    quantity on a log scale as they are (NaN, nothing seen: the bottom of the colormap); a
    quantity on a linear scale mapped to 10**t, t = 0 .. 1 across clim. clim is in cgs (log10
    of it on a log scale); opts["unit"]: the cgs value of the map's unit (the scenes' maps
    are in code units, data/quantities.py plane_cgs; default 1: a map in cgs).
    """
    unit = float(opts.get("unit", 1.0))
    if opts.get("scale", "log") != "linear":
        if unit != 1.0:
            shift = math.log10(unit)
            clim = (clim[0] - shift, clim[1] - shift)
        return plane, clim
    lo, hi = clim[0] / unit, clim[1] / unit
    t = np.clip((np.asarray(plane, dtype=np.float64) - lo) / max(hi - lo, 1e-12), -1.0, 2.0)
    return 10.0**t, (0.0, 1.0)


def empty_pixels(plane, opts):
    """Pixels of a layer drawn as a quantity where nothing is seen (NaN): drawn as nothing (black, or the layers under it). None: a column."""
    return ~np.isfinite(plane) if opts.get("quantity") is not None else None


def layer_index(plane, opts, state):
    """Colormap index (uint8) of a layer's map with its options (scale, clim; None: the key's)."""
    clim = opts["clim"] if opts["clim"] is not None else state.clim
    return gas_index(*display_plane(plane, opts, clim))


def gas_rgb(sigma, clim, cmap):
    """Column density [Msun/pc^2] -> float RGB in [0,1], log scale between 10**clim."""
    return lut(cmap)[gas_index(sigma, clim)]


def screen_blend(a, b):
    return 1.0 - (1.0 - a) * (1.0 - b)


# ---------------------------------------------------------------------- cores


def disc_cover(ny, nx, sx, sy, rad, alpha=1.0):
    """
    Anti-aliased filled discs of one colour on a (ny, nx) image: (flat pixel indices, T),
    T the fraction of the background left on each covered pixel (the product of 1 - coverage
    over the discs on it, so the result does not depend on the drawing order). Vectorised
    over the discs, grouped by window size (thousands of sink markers in a few ms).
    """
    ok = np.isfinite(sx) & np.isfinite(sy)
    sx, sy = np.asarray(sx, float)[ok], np.asarray(sy, float)[ok]
    r = np.maximum(np.broadcast_to(np.asarray(rad, float), ok.shape)[ok], 0.8)
    half = np.ceil(np.minimum(r, 1e9)).astype(np.int64) + 1  # window: the pixels within r + 1 of the centre
    # a disc wider than the frame (the camera next to or inside a core): its window clipped to
    # the frame, one disc at a time (a few at most), instead of a (2 half + 1)^2 window
    big = half > max(nx, ny)
    idx, keep = [], []

    def add(px, py, x, y, rr):  # px (n, w), py (n, h): pixel columns / rows of each disc's window
        dist = np.hypot((px + 0.5 - x[:, None])[:, None, :], (py + 0.5 - y[:, None])[:, :, None])
        cov = np.clip(rr[:, None, None] + 0.5 - dist, 0.0, 1.0) * alpha
        inside = (cov > 0) & ((px >= 0) & (px < nx))[:, None, :] & ((py >= 0) & (py < ny))[:, :, None]
        idx.append((py[:, :, None] * nx + px[:, None, :])[inside])
        keep.append(1.0 - cov[inside])

    for k in np.unique(half[~big]):
        g = (half == k) & ~big
        x, y = sx[g], sy[g]
        off = np.arange(-k, k + 1)
        add(np.floor(x).astype(np.int64)[:, None] + off, np.floor(y).astype(np.int64)[:, None] + off, x, y, r[g])
    for i in np.flatnonzero(big):
        x0, x1 = max(np.floor(sx[i] - r[i]) - 1, 0), min(np.floor(sx[i] + r[i]) + 2, nx)
        y0, y1 = max(np.floor(sy[i] - r[i]) - 1, 0), min(np.floor(sy[i] + r[i]) + 2, ny)
        if x0 < x1 and y0 < y1:
            add(np.arange(int(x0), int(x1))[None], np.arange(int(y0), int(y1))[None], sx[i : i + 1], sy[i : i + 1], r[i : i + 1])
    idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)
    keep = np.concatenate(keep) if keep else np.zeros(0)
    if not len(idx):  # no disc on the frame
        return idx.astype(np.int64), keep
    order = np.argsort(idx, kind="stable")
    idx, keep = idx[order], keep[order]
    first = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    return idx[first], np.multiply.reduceat(keep, first)


def draw_discs(img, sx, sy, rad, color, alpha=1.0):
    """Anti-aliased filled discs of one colour on a float RGB image, in place."""
    ny, nx, _ = img.shape
    pix, T = disc_cover(ny, nx, sx, sy, rad, alpha)
    flat = img.reshape(-1, 3)
    color = np.asarray(color, dtype=float)
    flat[pix] = color + (flat[pix] - color) * T[:, None]


def core_discs(state, pos, nx, ny, radius):
    """radius: scalar or one value per core (code units)."""
    sx, sy, z = project(state, pos, nx, ny)
    ok = z > ZNEAR
    rad = np.broadcast_to(radius, z.shape) / pixel_size(state, np.where(ok, z, 1.0), ny)
    return sx[ok], sy[ok], rad[ok]


def core_radius(look, sinks):
    """World radius of the core discs: look["core_radius"] if set, else the sink accretion radii."""
    r = look.get("core_radius")
    if r is None or r <= 0:
        return sinks.get("core_racc", 0.04)
    return r


def sink_discs(state, look, sinks, nx, ny):
    """
    Discs of the sinks drawn as discs (cores, or every sink with look["sinks"] == "markers"):
    (sx, sy, radius [px], colour). Markers are at least look["marker_size"] px in radius on a
    LABEL_REF_HEIGHT tall frame, so tiny accretion radii stay visible.
    """
    look = {**DEFAULT_LOOK, **look}
    sx, sy, rad = core_discs(state, sinks["core_pos"], nx, ny, core_radius(look, sinks))
    if look["sinks"] == "markers":
        return sx, sy, np.maximum(rad, look["marker_size"] * ny / LABEL_REF_HEIGHT), look["marker_color"]
    return sx, sy, rad, look["core_color"]


# ---------------------------------------------------------------------- full frame


def sinks_in_slice(sinks, state, look, ny):
    """
    The sinks a camera shows: all of them, or with a slice (state.slice) those near its
    plane (camera.near_slice, look["slice_sinks"] of the frame height). A new dict.
    """
    if sinks is None or not getattr(state, "slice", False):
        return sinks
    depth = look.get("slice_sinks", 0.05)
    out = dict(sinks)
    for kind in ("star", "core"):
        keep = near_slice(state, sinks[f"{kind}_pos"], ny, depth)
        for k, v in sinks.items():
            if k.startswith(kind + "_"):
                out[k] = v[keep]
    return out


def planes_of(sigma, look, state):
    """
    The column density maps to draw, [(sigma, layer options)], bottom first: sigma a list
    of them already, or one map drawn as the gas layer (hidden if the look hides it), with
    the state's per-key values.
    """
    if isinstance(sigma, np.ndarray):
        opts = layer_at(normalize_look(look)["layers"].get("gas", DEFAULT_LAYER_LOOK), "gas", state)
        return [(sigma, opts)] if opts["show"] else [], sigma.shape
    planes = list(sigma)
    return planes, (planes[0][0].shape if planes else None)


def blend_layers(planes, state):
    """
    float64 (ny, nx, 3) RGB of several layers: the first one opaque, each next one over it
    with alpha = opacity x its colormap position (its faint parts let the layers under it show).
    """
    out = None
    for sigma, opts in planes:
        idx = layer_index(sigma, opts, state)
        rgb = lut(opts["cmap"])[idx].astype(np.float64)
        empty = empty_pixels(sigma, opts)
        if out is None:
            out = rgb
            if empty is not None:
                out[empty] = 0.0
        else:
            a = (float(opts["opacity"]) * idx.astype(np.float64) / 255.0)[..., None]
            if empty is not None:
                a[empty] = 0.0
            out = out * (1 - a) + rgb * a
    return out


def compose(sigma, state, look, sinks=None, star_layer=None, label=None, shape=None):
    """
    Final RGB uint8 frame.

    sigma: (ny, nx) column density [Msun/pc^2], top row first, drawn as the gas layer
    (look["layers"]["gas"]); or a list [(sigma, layer options)] of the layers to draw,
    bottom first (render/frame.py; blend_layers when there are several). shape: (ny, nx)
    when that list is empty (nothing but sinks and stars, on black).
    sinks: dict with "core_pos" (and "core_racc") in code units if discs are drawn
    (cores, or the markers of look["sinks"] == "markers", see sink_discs).
    star_layer: from StarLight.render (RGB: screen blend, RGBA: drawn over) or None.
    """
    planes, shp = planes_of(sigma, look, state)
    ny, nx = shp if shp is not None else shape
    discs = None
    if look.get("show_cores", True) and sinks is not None and len(sinks["core_pos"]):
        discs = sink_discs(state, look, sinks, nx, ny)
    if len(planes) > 1 or any(o.get("quantity") is not None for _, o in planes):  # (a quantity: its empty pixels)
        out = _compose_rgb(blend_layers(planes, state), discs, star_layer)
    else:
        if planes:
            sg, opts = planes[0]
            cmap = opts["cmap"]
            idx = layer_index(sg, opts, state)
        else:
            cmap, idx = DEFAULT_LAYER_LOOK["cmap"], None
        show_gas = idx is not None
        if star_layer is None:
            # no star layer (the instant views): pixels straight from the uint8 colormap, the
            # discs blended in float on the pixels they cover only (the same pixels as below)
            out = kimage.gather(idx, lut8(cmap)) if show_gas else np.zeros((ny, nx, 3), np.uint8)
            if discs is not None:
                sx, sy, rad, col = discs
                pix, T = disc_cover(ny, nx, sx, sy, rad)
                bg = lut(cmap)[idx.reshape(-1)[pix]].astype(np.float64) if show_gas else np.zeros((len(pix), 3))
                col = np.asarray(col, dtype=float)
                out.reshape(-1, 3)[pix] = _quantize(col + (bg - col) * T[:, None])
        else:
            # every pixel shaded in one pass (gas colour, star layer: RGBA dots over the gas,
            # RGB glow screen-blended), then the pixels under the discs redone in float: the disc
            # over the gas, then the stars
            out = kimage.shade(idx, lut(cmap), star_layer)
            if discs is not None:
                sx, sy, rad, col = discs
                pix, T = disc_cover(ny, nx, sx, sy, rad)
                bg = lut(cmap)[idx.reshape(-1)[pix]].astype(np.float64) if show_gas else np.zeros((len(pix), 3))
                col = np.asarray(col, dtype=float)
                v = col + (bg - col) * T[:, None]
                st = star_layer.reshape(-1, star_layer.shape[-1])[pix]
                v = v * (1 - st[:, 3:]) + st[:, :3] if st.shape[1] == 4 else screen_blend(v, st)
                out.reshape(-1, 3)[pix] = _quantize(v)
    if label:
        out = draw_label(out, label, look.get("label_size", 36.0))
    return out


def _compose_rgb(bg, discs, star_layer):
    """compose() on a float64 RGB background (several layers blended): discs over it, then the stars."""
    ny, nx = bg.shape[:2]
    v = bg.copy()
    if discs is not None:
        sx, sy, rad, col = discs
        pix, T = disc_cover(ny, nx, sx, sy, rad)
        col = np.asarray(col, dtype=float)
        flat = v.reshape(-1, 3)
        flat[pix] = col + (flat[pix] - col) * T[:, None]
    if star_layer is not None:
        st = np.asarray(star_layer, dtype=np.float64)
        v = v * (1 - st[..., 3:]) + st[..., :3] if st.shape[-1] == 4 else screen_blend(v, st)
    return _quantize(v)


def draw_label(img, text, label_size=36.0):
    """White text in the bottom right corner, label_size px high on a LABEL_REF_HEIGHT frame."""
    from PIL import Image, ImageDraw, ImageFont

    ny, nx, _ = img.shape
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    size = max(4, round(label_size * ny / LABEL_REF_HEIGHT))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            font = ImageFont.load_default(size)  # Pillow's embedded scalable font (Pillow >= 10.1, FreeType)
        except (TypeError, ImportError, OSError):
            font = ImageFont.load_default()  # fixed bitmap font, last resort
    w = dr.textlength(text, font=font)
    dr.text((nx - w - size, ny - 2 * size), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def save_png(img, filename):
    from PIL import Image

    Image.fromarray(img).save(filename)

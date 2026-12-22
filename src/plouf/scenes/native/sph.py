# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The native SPH renderer: column density maps of SPH particles through the camera (perspective
or orthographic) by kernel splatting, as splash does: each gas particle adds its M4 (cubic spline)
kernel integrated along the line of sight of each pixel, ``m / h^2 F(b / h)``, b being the
distance from the particle to the pixel's ray (exact in perspective: off the view axis
the footprint is stretched radially; kernels/sph.py). The dumps are read with the fast
readers (data/readers/), so shamrock is not needed; the images match shamrock's to ~1%
(tests/test_shamrock.py).

Splatting cost is bounded per particle: a particle whose footprint is larger than
STAMP_MAX pixels (across, off axis it is longer radially) is drawn on a coarser level
(pixels 2, 4, 8... times larger, where its footprint is small again), and the levels are
summed after cubic upsampling. A kernel that wide is smooth at the scale of the coarse
pixels, so nothing visible is lost. Particles smaller than a few pixels spread exactly
their mass over the pixels they touch (normalised stamps; point sampling would alias
them), larger ones are sampled at the pixel centres like shamrock's rays.

NativeSPHScene is a scene (interface in scenes/).
"""

import math
import time

import numpy as np

from ...constants import MSUN_G, MYR_S, PC_CM, QUANTITY_EMPTY_BELOW
from ...data.quantities import display, plane_cgs, read_quantity
from ...data.readers import get_reader
from ...kernels import image as kimage
from ...kernels import sph as ksph
from ...kernels.sph import SUPPORT, kernel_column, stamp_q2
from ...path.camera import ZNEAR, depth, project, slice_feet
from .. import alive_sinks, scene_meta

STAMP_MAX = 8  # largest footprint radius drawn on a level, px of that level (8: kernels within ~0.2% of exact; 6: 3%)
STRETCH_MAX = 3  # off axis, footprints stretched radially up to this factor still use stamps (half width <= 3 STAMP_MAX)
NORM_BELOW = 1.5  # particles with h below this many pixels deposit their exact mass (normalised stamps)


def _screen(state, pos, h, nx, ny):
    """
    Where the particles are on screen. Returns (sx, sy [px], ps [size of a pixel at the
    particle depth], a, b [tan coords, x / z and y / z with y up], hp [h in px at the
    particle depth], R [px], kpix [tan units per pixel]). R bounds the footprint on screen (the
    support cone seen through the image plane, stretched radially off axis); it is infinite
    when the camera is inside the support or the footprint reaches 90 degrees off axis.
    An orthographic camera has parallel rays: a = b = kpix = 0 (the kernels' formulas are
    then those of the image plane), round footprints of radius SUPPORT h.
    """
    sx, sy, z = project(state, pos, nx, ny)
    kpix = 2 * math.tan(math.radians(state.fov) / 2) / ny  # tan units per pixel
    a = (sx - nx / 2 * (1 - state.shift)) * kpix  # true direction x / z: the lens shift only moves the image (project)
    b = (ny / 2 - sy) * kpix
    front = np.isfinite(sx) & (z > ZNEAR)
    zz = np.where(front, z, 1.0)
    ps = zz * kpix
    hp = h / ps
    if state.ortho:
        zero = np.zeros(len(sx))
        return sx, sy, ps, zero, zero, hp, SUPPORT * hp, 0.0
    t = np.hypot(a, b)
    r = zz * np.sqrt(1 + t**2)  # distance to the camera
    with np.errstate(invalid="ignore"):
        alpha = np.arcsin(np.minimum(SUPPORT * h / r, 1.0))  # half angle of the support seen from the camera
        edge = np.arctan(t) + alpha
        R = np.where((SUPPORT * h < r) & (edge < math.radians(89)), (np.tan(edge) - t) / kpix, np.inf)
    R = np.where(front, np.maximum(R, SUPPORT * hp), np.nan)
    return sx, sy, ps, a, b, hp, R, kpix


def _deposit_points(img, x, y, w):
    ny, nx = img.shape
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    img += np.bincount(iy[ok] * nx + ix[ok], weights=w[ok], minlength=nx * ny).reshape(ny, nx)


def column_render(pos, h, mass, state, nx, ny, check=None, values=None):
    """
    Column density (ny, nx), top row first, in code units (mass / length^2), of the
    particles at pos (n, 3) with smoothing lengths h (n,) and masses (scalar or (n,)),
    seen by the camera state (lens shift included, as project() applies it).
    check: called between chunks of work; it may raise to drop the render.
    values: (n,) a quantity A of each particle: returns (column, column of m A), the same
    kernels deposited with the weights m and m A (their ratio: A averaged along the rays,
    density weighted, as splash and sarracen do).
    """
    sx, sy, ps, a, b, hp, R, kpix = _screen(state, pos, h, nx, ny)
    vis = np.isfinite(sx) & (sx + R > 0) & (sx - R < nx) & (sy + R > 0) & (sy - R < ny)  # NaN R: behind
    sx, sy, ps, a, b, hp, R = (v[vis] for v in (sx, sy, ps, a, b, hp, R))
    hh = h[vis]
    m = mass[vis] if np.ndim(mass) else np.full(len(sx), float(mass))
    weights = [m] if values is None else [m, m * np.asarray(values, dtype=float)[vis]]
    # level from the footprint's width (2 hp across, it is longer radially off axis), so
    # that the kernel stays resolved across on every level: hp >= STAMP_MAX / 4 coarse px
    nlev = max(0, int(math.log2(max(nx, ny) / STAMP_MAX)))  # the coarsest level is about 2 STAMP_MAX px wide
    kmax = STRETCH_MAX * STAMP_MAX
    lev = np.clip(np.ceil(np.log2(SUPPORT * hp / STAMP_MAX)), 0, nlev).astype(int)
    lev[np.minimum(R, 1e30) / 2.0**lev > kmax] = nlev  # extreme stretch (or camera inside): whole coarsest level
    small = (R < 0.5) & (lev == 0)
    # a quantity: both maps upsampled with positive weights (no ringing, kimage.upsample_add), so
    # that their ratio stays an average of the particles' values even where the column is ~0
    interp = values is None
    outs = [_deposit_levels(sx, sy, ps, a, b, hp, R, hh, w, lev, small, nlev, kmax, kpix, nx, ny, check, interp) for w in weights]
    return outs[0] if values is None else tuple(outs)


def _deposit_levels(sx, sy, ps, a, b, hp, R, hh, m, lev, small, nlev, kmax, kpix, nx, ny, check, interpolate=True):
    """column_render's deposit of the visible particles with weights m (their masses, or masses times a quantity)."""
    amp = m / hh**2  # column through the centre / F(0)
    # mass seen through the image plane, per pixel: m / pixel area, the area of a pixel
    # projected perpendicular to the line of sight being ps^2 cos(theta)
    spread = m / ps**2 * np.sqrt(1 + a**2 + b**2)
    out = np.zeros((ny, nx))
    _deposit_points(out, sx[small], sy[small], spread[small])
    pad = 2 * kmax + 2
    mg = 6  # margin of a coarse level upsampled with the frame (stamps spill into it; the cubic prefilter decays as 0.27^px)
    for L in range(nlev + 1):
        if check:
            check()
        sel = (lev == L) & ~small
        if not sel.any():
            continue
        f = 2**L
        mx, my = -(-nx // f), -(-ny // f)
        padded = np.zeros((my + 2 * pad, mx + 2 * pad))
        img = padded[pad:-pad, pad:-pad]
        sub = padded[pad - mg : pad + my + mg, pad - mg : pad + mx + mg]  # what is upsampled
        x, y, al, bl, hl, Rl = sx[sel] / f, sy[sel] / f, a[sel], b[sel], hp[sel] / f, R[sel] / f
        norm = hl < NORM_BELOW
        amp_l = np.where(norm, spread[sel] / f**2, amp[sel])  # same mass on pixels f^2 larger
        k = np.ceil(np.minimum(Rl, 1e9)).astype(int)
        huge = k > kmax  # only on the coarsest level, which is about as wide as a stamp
        ksph.deposit_whole(sub, mg, x[huge], y[huge], al[huge], bl[huge], kpix * f, hl[huge], amp[sel][huge])
        miss = np.zeros(len(x), bool)
        g = ~huge
        miss[g] = ksph.deposit_stamps(padded, pad, x[g], y[g], al[g], bl[g], kpix * f, hl[g], amp_l[g], norm[g], k[g], check)
        _deposit_points(img, x[miss], y[miss], amp_l[miss])
        if L == 0:
            out += img
        else:  # the kernels here are >= STAMP_MAX / 2 coarse pixels wide: smooth at this scale; cubic
            # upsampling, the frame edges interpolated (with the margin), not extrapolated
            kimage.upsample_add(out, sub, f, mg * f, mg * f, interpolate)
    return out if m.size and m.min() < 0 else np.maximum(out, 0.0)  # cubic upsampling may undershoot slightly next to steep edges


def slice_render(pos, h, mass, state, nx, ny, check=None, values=None, parallel=True):
    """
    Density (ny, nx), top row first, in code units (mass / length^3), on the slice plane of
    the camera (camera.slice_plane: through the target, facing the camera): the SPH
    interpolation sum m W(r / h) / h^3 at each pixel centre's point of the plane, as
    sarracen's and splash's cross sections. The plane faces the camera, so it maps to the
    pixels affinely (pixel size at its depth; the lens shift through project()).
    values: (n,) a quantity A: returns (density, sum of m A W / h^3), their ratio its
    density weighted value on the plane. Particles whose kernel misses the plane are skipped.
    """
    cut = slice_feet(state, pos, h, nx, ny, SUPPORT)
    if cut is None:  # the plane behind the camera
        out = np.zeros((2, ny, nx))
        return out[0] if values is None else (out[0], out[1])
    idx, sx, sy, dz, ps = cut
    m = mass[idx] if np.ndim(mass) else np.full(len(idx), float(mass))
    w = [m] if values is None else [m, m * np.asarray(values, dtype=float)[idx]]
    if check:
        check()
    out = ksph.slice_deposit(sx, sy, dz, np.asarray(h, dtype=float)[idx], np.array(w), ps, nx, ny, parallel=parallel)
    return out[0] if values is None else (out[0], out[1])


def density_weighted(num, den):
    """num / den where the column is seen (NaN elsewhere: nothing to average there, QUANTITY_EMPTY_BELOW)."""
    return kimage.weighted_mean(num, den, QUANTITY_EMPTY_BELOW)


def column_to_points(pos, h, mass, state, pts, n=1024, check=None):
    """
    Gas column between the camera of state and each point of pts (in front of it), in
    code units: the particles nearer than the point (in depth; for an orthographic camera
    also those behind it) whose kernel the line of sight crosses, as column_render sees them. n only sets the screen grid (n x n) used to
    find the candidates.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=float)
    out = np.zeros(len(pts))
    if not len(pts):
        return out
    st = state.copy()
    st.shift = 0.0
    px, py, _ = project(st, pts, n, n)
    pz = depth(st, pts)
    ok = np.isfinite(px)
    if not ok.any():
        return out
    sx, sy, _, a, b, hp, R, kpix = _screen(st, pos, h, n, n)
    z = depth(st, pos)
    front = np.isfinite(sx) & (z < pz[ok].max())
    R = np.where(front, np.minimum(R, 4.0 * n), 0.0)  # an infinite footprint covers the whole (square) screen
    m = np.broadcast_to(mass, z.shape)
    stars = cKDTree(np.stack([px[ok], py[ok]], axis=1))
    sid = np.flatnonzero(ok)
    # candidates by footprint size (powers of 2): pairs closer than the largest footprint of the bin
    lev = np.floor(np.log2(np.maximum(R, 1e-30))).astype(int)
    lev[~front] = -999
    for L in np.unique(lev[front]):
        if check:
            check()
        g = np.flatnonzero(lev == L)
        parts = cKDTree(np.stack([sx[g], sy[g]], axis=1))
        pairs = stars.sparse_distance_matrix(parts, max_distance=2.0 ** (L + 1), output_type="ndarray")
        if not len(pairs):
            continue
        i, j = sid[pairs["i"]], g[pairs["j"]]
        keep = z[j] < pz[i]
        i, j = i[keep], j[keep]
        dx, dy = (px[i] - sx[j])[:, None], (py[i] - sy[j])[:, None]
        q2 = stamp_q2(dx, dy, a[j], b[j], kpix, hp[j])[:, 0, 0]
        out += np.bincount(i, weights=m[j] / h[j] ** 2 * kernel_column(np.sqrt(q2)), minlength=len(pts))
    return out


class NativeSPHScene:
    """One dump of SPH particles read with the fast reader, rendered by column_render (interface: scenes/)."""

    name = "native"
    kind = "sph"
    main_only = False  # renders any SPH layer (gas, dust, ...)
    quantities = True  # draws a layer's quantities averaged along the rays (data/quantities.py), not only its column
    slices = True  # draws slices (CamState.slice)
    orthographic = True  # draws orthographic cameras (CamState.ortho)

    def __init__(self, fmt=None):
        self.reader = get_reader(fmt) if fmt else None  # else from the first dump loaded
        self.path = None
        self.layer = None
        self.gas = None
        self._layer = None  # the data.model.Layer loaded (its quantities are read when first drawn)
        self._values = {}  # quantity -> values of the living particles [physical units]

    @property
    def loaded(self):
        return self.gas is not None

    def load(self, path, fmt=None, layer=None):
        """fmt: the dump format, or None: as before, detected from the first dump. layer: its name, None: the gas."""
        if (fmt and (self.reader is None or fmt != self.reader.name)) or self.reader is None:
            self.reader = get_reader(fmt, path)
            self.path = None
        if path == self.path and layer == self.layer:
            return False
        t0 = time.perf_counter()
        self.gas = None
        self._values = {}
        dump = self.reader.open(path)
        lay = dump[layer] if layer is not None else self.reader.gas_layer(dump)
        g = lay.get("pos", "size", "alive", "mass")
        alive = g["alive"]
        m = g["mass"]
        self.gas = {  # the particles of the layer (gas or not: "gas" is the name of the arrays rendered)
            "pos": np.ascontiguousarray(g["pos"][alive], dtype=float),
            "h": np.asarray(g["size"][alive], dtype=float),
            "mass": m[alive].astype(float) if np.ndim(m) else float(m),
        }
        self.path, self.layer = path, layer
        self._layer, self._alive, self._units = lay, alive, dump.units
        u = dump.units
        self.pc_per_unit = u["udist"] / PC_CM
        self.msun_per_unit = u["umass"] / MSUN_G
        self.sigma_unit = self.msun_per_unit / self.pc_per_unit**2  # code column -> Msun/pc^2
        self.code_units = {k: u[k] for k in ("udist", "umass", "utime")}  # cgs values of the code units
        self.time = dump.time
        self.time_myr = dump.time * u["utime"] / MYR_S
        self.npart = int(alive.sum())
        self.particle_mass = float(np.mean(m[alive])) if np.ndim(m) else float(m)
        self.sinks = alive_sinks(self.reader.read_sinks(path), self.msun_per_unit)
        self.load_time = time.perf_counter() - t0
        return True

    def gas_sample(self, n=400_000, seed=0):
        xyz = self.gas["pos"]
        N = len(xyz)
        if N > n:
            xyz = xyz[np.random.default_rng(seed).choice(N, n, replace=False)]
        w = self.particle_mass * N / max(len(xyz), 1)  # code mass per point: splats give code columns
        return xyz.astype(np.float32), w

    def meta(self):
        return scene_meta(self)

    def plane_cgs(self, layer=None, quantity=None, slice=False):
        """cgs value of the unit of column()'s map (layer: unused, this scene's layer)."""
        return plane_cgs(self._layer, quantity, self.code_units, slice)

    def display(self, layer=None, quantity=None, units=None, slice=False):
        """(unit label, cgs value of the display unit) of column()'s map (layer: unused)."""
        return display(self._layer, quantity, units, self.code_units, slice)

    def values(self, quantity):
        """A quantity of the living particles, as stored (data/quantities.py), read once per dump."""
        if quantity not in self._values:
            self._values = {quantity: read_quantity(self._layer, quantity)[self._alive]}
        return self._values[quantity]

    def column(self, state, nx, ny, check=None, quantity=None):
        """
        Column density seen by the camera [code units], (ny, nx), top row first; with a
        quantity, that quantity averaged along each ray, density weighted [as stored], NaN
        where no particle is seen. A slice camera (state.slice): the density on its plane
        [code units], or the quantity there, density weighted (slice_render). The unit of
        each: data/quantities.py plane_cgs.
        """
        g = self.gas
        if getattr(state, "slice", False):  # on the slice plane: density, or the quantity density weighted
            if quantity is None:
                return slice_render(g["pos"], g["h"], g["mass"], state, nx, ny, check)
            den, num = slice_render(g["pos"], g["h"], g["mass"], state, nx, ny, check, values=self.values(quantity))
            return density_weighted(num, den)
        if quantity is None:
            return column_render(g["pos"], g["h"], g["mass"], state, nx, ny, check)
        den, num = column_render(g["pos"], g["h"], g["mass"], state, nx, ny, check, values=self.values(quantity))
        return density_weighted(num, den)

    def column_to_points(self, origin, pts, state=None, check=None):
        """Gas column [Msun/pc^2] between the camera (state, at origin) and each point."""
        g = self.gas
        return column_to_points(g["pos"], g["h"], g["mass"], state, pts, check=check) * self.sigma_unit


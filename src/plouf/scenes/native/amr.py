# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The native renderer of AMR grids: the leaf cells are uniform cubes, and each pixel gets the exact
integral of the density along its ray through them (kernels/amr.py; small cells averaged over the
pixels, so that nothing is missed between two rays). No tree is needed: the cells tile the grid, each is
drawn where it is seen, in any order. A slice gives the value of the cell at each pixel.
"""

import numpy as np

from ...kernels import amr as kamr
from ...path.camera import ZNEAR, pixel_size, slice_plane
from .base import NativeScene


def _view(state, nx, ny):
    """The camera as the kernels take it: origin, axes, cx, cy, slope, step (kernels/amr.py)."""
    d, r, u = state.basis()
    slope, step = pixel_size(state, 1.0, ny), 0.0
    if state.ortho:
        slope, step = 0.0, pixel_size(state, state.distance, ny)
    return state.pos, np.array([r, u, d]), nx / 2 * (1 - state.shift), ny / 2, slope, step


def column_render(pos, width, density, state, nx, ny, check=None, values=None):
    """
    Column density (ny, nx), top row first, in code units (mass / length^2), of the cells centred on pos (n, 3),
    width (n,) wide, of these densities, seen by the camera state (lens shift included).
    check: called between chunks of cells; it may raise to drop the render.
    values: (n,) a quantity A of each cell: returns (column, integral of density x A), along the same rays.
    """
    weights = density if values is None else np.stack([density, density * values])
    out = kamr.cell_columns(pos, width, weights, *_view(state, nx, ny), nx, ny, check)
    return out[0] if values is None else (out[0], out[1])


def slice_render(pos, width, density, state, nx, ny, check=None, values=None):
    """
    Density (ny, nx), top row first, in code units (mass / length^3), on the slice plane of the camera
    (camera.slice_plane): that of the cell where each pixel's centre is. values: (density, density x A) there.
    """
    if check:
        check()
    out = np.zeros((1 if values is None else 2, ny, nx))
    depth = slice_plane(state)[1]
    if depth > ZNEAR:
        _, axes, cx, cy, _, _ = _view(state, nx, ny)
        weights = density if values is None else np.stack([density, density * values])
        # the target is on the plane; the axis of the view meets it there
        out = kamr.cell_slice(pos, width, weights, state.target, axes, cx, cy, pixel_size(state, depth, ny), nx, ny)
    return out[0] if values is None else (out[0], out[1])


def column_to_points(pos, width, density, state, pts):
    """Column between the camera and each point, in code units; for an orthographic camera, everything in front of the point."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if not len(pts) or not len(pos):
        return np.zeros(len(pts))
    d = state.basis()[0]
    z = (pts - state.pos) @ d
    if state.ortho:  # from before the first cell
        first = ((pos - state.pos) @ d - width).min()
        start = pts - np.maximum(z - first, 0.0)[:, None] * d
    else:
        start = np.broadcast_to(state.pos, pts.shape)
    out = kamr.columns_between(pos, width, density, start, pts)
    return out if state.ortho else np.where(z > ZNEAR, out, 0.0)


class NativeAMRScene(NativeScene):
    """The leaf cells of a grid, rendered by column_render and slice_render."""

    kind = "amr"
    empty_below = 0.0  # the rays meet a cell or none: no residue to leave out, and a grid holds real voids

    def read_elements(self, layer):
        g = layer.get("pos", "size", "alive", "mass", "density")
        alive = g["alive"]
        return {k: np.ascontiguousarray(g[name][alive], dtype=float)
                for k, name in (("pos", "pos"), ("width", "size"), ("mass", "mass"), ("density", "density"))}, alive  # fmt: skip

    def gas_sample(self, n=400_000, seed=0):
        """Points of equal masses, each at random in a cell picked by its mass: they show the gas, as SPH particles would."""
        g = self.elements
        rng = np.random.default_rng(seed)
        total = np.cumsum(g["mass"])
        i = np.minimum(np.searchsorted(total, rng.random(n) * total[-1]), len(total) - 1)
        pos = g["pos"][i] + (rng.random((n, 3)) - 0.5) * g["width"][i, None]
        return pos.astype(np.float32), float(total[-1]) / n

    def draw_column(self, state, nx, ny, check, values):
        g = self.elements
        return column_render(g["pos"], g["width"], g["density"], state, nx, ny, check, values=values)

    def draw_slice(self, state, nx, ny, check, values):
        g = self.elements
        return slice_render(g["pos"], g["width"], g["density"], state, nx, ny, check, values=values)

    def draw_to_points(self, state, pts, check):
        g = self.elements
        return column_to_points(g["pos"], g["width"], g["density"], state, pts)

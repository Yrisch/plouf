# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Camera state and camera maths for plouf.

Conventions follow shammath::Camera3d (gluLookAt + gluPerspective):
the camera looks along ``dir = normalize(target - pos)``, ``right = normalize(dir x up)``,
``up = right x dir``; ``fov`` is the vertical field of view in degrees.
Screen coordinates used here have their origin at the top-left corner of the image,
x to the right and y downward, pixel ``(col, row)`` covering ``[col, col+1) x [row, row+1)``.
"""

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from ..constants import DEFAULT_CLIM

ZNEAR = 1e-3


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def rotate(v, axis, angle):
    """Rotate vector(s) v around axis by angle (radians), Rodrigues formula."""
    k = normalize(axis)
    v = np.asarray(v, dtype=float)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(k, v) * s + np.outer(v @ k, k).reshape(v.shape) * (1 - c)


def cmap_weights(spec):
    """{colormap name: weight} of a colormap spec: a name, or [[name, weight], ...] (a fade)."""
    if isinstance(spec, str):
        return {spec: 1.0}
    return {str(n): float(w) for n, w in spec}


def cmap_spec(weights, eps=1e-9):
    """The spec of {name: weight}: the name when one colormap has (nearly) all the weight."""
    w = {n: x for n, x in weights.items() if x > eps}
    top = max(w, key=w.get)
    if w[top] >= 1 - eps:
        return top
    return tuple(sorted((n, x / sum(w.values())) for n, x in w.items()))


def _key_layer(v):
    out = {}
    if v.get("clim") is not None:
        out["clim"] = (float(v["clim"][0]), float(v["clim"][1]))
    if v.get("opacity") is not None:
        out["opacity"] = float(v["opacity"])
    if v.get("cmap") is not None:
        out["cmap"] = cmap_spec(cmap_weights(v["cmap"]))
    return out


def _layers_json(layers):
    return {
        name: {k: (list(x) if k == "clim" else [list(p) for p in x] if k == "cmap" and not isinstance(x, str) else x)
               for k, x in v.items()}  # fmt: skip
        for name, v in sorted(layers.items())
    }


@dataclass
class CamState:
    pos: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov: float = 45.0
    dump: float = 0.0
    clim: tuple = DEFAULT_CLIM  # colour range of the gas layer, cgs: log10 column density [g/cm^2] (data/units.py)
    exposure: float = 0.0  # star exposure, dex
    extinction: float = 1.0  # star extinction multiplier
    follow: object = None  # what the camera looks at (None: world): a sink id (int) or a particle / group key ("particle:...", "group:...", path/track/)
    ride: bool = False  # with follow: the camera also moves with it
    ease: bool = False  # keyframe: the camera comes to rest at this key
    shift: float = 0.0  # horizontal lens shift, in half image widths (stereo eyes only, see stereo_eyes; not saved)
    # a slice: the layers are drawn on the plane through the target facing the camera
    # (slice_plane), not integrated along the rays; switched at keys (CameraPath.evaluate)
    slice: bool = False
    # orthographic: parallel lines of sight, the camera seen from infinity (fov -> 0 with the
    # frame height at the target kept: frame_height, all that fov and distance mean then; it is
    # changed by the distance, the fov waits for the perspective). No point is behind the camera. Switched at keys, like slice
    ortho: bool = False
    # per-key values of the layers drawn, {layer name: {"clim": (lo, hi) log10 Msun/pc^2 (not
    # for the gas: clim above), "opacity", "cmap": a colormap name or [[name, weight], ...]
    # (a fade between colormaps)}}; what a key does not set comes from the look
    # (campath.layer_at). Between keys the path gives every value (CameraPath.evaluate).
    layers: dict = field(default_factory=dict)

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        self.target = np.asarray(self.target, dtype=float)
        self.up = np.asarray(self.up, dtype=float)
        self.clim = (float(self.clim[0]), float(self.clim[1]))
        self.follow = None if self.follow is None else (self.follow if isinstance(self.follow, str) else int(self.follow))
        self.ride = bool(self.ride) and self.follow is not None
        self.ease = bool(self.ease)
        self.slice = bool(self.slice)
        self.ortho = bool(self.ortho)
        self.layers = {name: _key_layer(v) for name, v in (self.layers or {}).items()}

    def copy(self):
        return copy.deepcopy(self)

    def basis(self):
        """Orthonormal (dir, right, up) exactly as Camera3d builds it."""
        # plain float arithmetic: called many times per repaint on 3-vectors, where numpy is slow
        px, py, pz = self.pos.tolist()
        tx, ty, tz = self.target.tolist()
        ux, uy, uz = self.up.tolist()
        dx, dy, dz = tx - px, ty - py, tz - pz
        n = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        dx, dy, dz = dx / n, dy / n, dz / n
        rx, ry, rz = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
        n = math.sqrt(rx * rx + ry * ry + rz * rz)
        if n < 1e-12:  # up colinear with dir: pick any perpendicular
            ux, uy, uz = (0.0, 0.0, 1.0) if abs(dz) < 0.9 else (0.0, 1.0, 0.0)
            rx, ry, rz = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
            n = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / n, ry / n, rz / n
        d = np.array((dx, dy, dz))
        r = np.array((rx, ry, rz))
        u = np.array((ry * dz - rz * dy, rz * dx - rx * dz, rx * dy - ry * dx))
        return d, r, u

    @property
    def distance(self):
        return float(np.linalg.norm(self.target - self.pos))

    @property
    def frame_height(self):
        """Height of the frame at the target [code length]: the scale of an orthographic camera."""
        return 2.0 * self.distance * math.tan(math.radians(self.fov) / 2)

    @frame_height.setter
    def frame_height(self, height):
        self.dolly(height / self.frame_height)

    def zoom(self, factor):
        """Show more (factor > 1) or less: a wider fov, or for an orthographic camera a higher frame."""
        if self.ortho:
            self.frame_height *= factor
        else:
            self.fov = float(np.clip(self.fov * factor, 1.0, 150.0))

    def orthonormalized(self):
        s = self.copy()
        s.up = s.basis()[2]
        return s

    def to_dict(self):
        return {
            "pos": self.pos.tolist(),
            "target": self.target.tolist(),
            "up": self.up.tolist(),
            "fov": self.fov,
            "dump": self.dump,
            "clim": list(self.clim),
            "exposure": self.exposure,
            "extinction": self.extinction,
            "follow": self.follow,
            "ride": self.ride,
            "ease": self.ease,
            **({"slice": True} if self.slice else {}),
            **({"ortho": True} if self.ortho else {}),
            **({"layers": _layers_json(self.layers)} if self.layers else {}),
        }

    @staticmethod
    def from_dict(d):
        return CamState(**{k: d[k] for k in d if k in CamState.__dataclass_fields__})

    def same_view(self, other, tol=1e-9):
        if other is None:
            return False
        return (
            np.allclose(self.pos, other.pos, atol=tol)
            and np.allclose(self.target, other.target, atol=tol)
            and np.allclose(self.up, other.up, atol=tol)
            and abs(self.fov - other.fov) < tol
            and abs(self.dump - other.dump) < tol
            and np.allclose(self.clim, other.clim, atol=tol)
            and abs(self.exposure - other.exposure) < tol
            and abs(self.extinction - other.extinction) < tol
            and self.follow == other.follow
            and self.ride == other.ride
            and self.ease == other.ease
            and self.slice == other.slice
            and self.ortho == other.ortho
            and _layers_json(self.layers) == _layers_json(other.layers)
        )

    # ------------------------------------------------------------------ navigation

    def _keep_hint(self, hint):
        """
        After a move, put back the up vector the user typed (e.g. exactly +Z) if it still
        gives the same image; otherwise keep the new orthogonal up (the camera rolled).
        """
        u = self.basis()[2]
        new = self.up
        self.up = hint
        if not np.allclose(self.basis()[2], u, atol=1e-9):
            self.up = new

    def orbit(self, dyaw, dpitch):
        """Turn around the target: yaw around the camera up, pitch around the camera right."""
        hint = self.up
        d, r, u = self.basis()
        rel = self.pos - self.target
        rel = rotate(rel, u, -dyaw)
        up = u
        r2 = normalize(np.cross(normalize(-rel), up))
        rel = rotate(rel, r2, -dpitch)
        up = rotate(up, r2, -dpitch)
        self.pos = self.target + rel
        self.up = up
        self._keep_hint(hint)

    def turntable(self, dyaw, dpitch, world_up=(0.0, 0.0, 1.0)):
        """Orbit with the yaw axis locked on world_up (no accidental roll)."""
        hint = self.up
        rel = self.pos - self.target
        rel = rotate(rel, world_up, -dyaw)
        up = rotate(self.up, world_up, -dyaw)
        self.pos = self.target + rel
        self.up = up
        d, r, u = self.basis()
        rel2 = rotate(rel, r, -dpitch)
        # do not go over the pole
        if abs(normalize(rel2) @ normalize(world_up)) < 0.995:
            self.pos = self.target + rel2
            self.up = rotate(u, r, -dpitch)
        self._keep_hint(hint)

    def look(self, dyaw, dpitch):
        """Turn the head: the target turns around the camera position."""
        hint = self.up
        d, r, u = self.basis()
        # yaw around the user's up (+Z: stays level, as in a first-person game)
        yaw_axis = normalize(hint)
        rel = self.target - self.pos
        rel = rotate(rel, yaw_axis, -dyaw)
        u = rotate(u, yaw_axis, -dyaw)
        r2 = normalize(np.cross(normalize(rel), u))
        rel = rotate(rel, r2, dpitch)
        self.up = rotate(u, r2, dpitch)
        self.target = self.pos + rel
        self._keep_hint(hint)

    def pan(self, dx, dy):
        """Translate camera and target in the image plane, (dx, dy) in units of the distance."""
        d, r, u = self.basis()
        shift = (r * dx + u * dy) * self.distance
        self.pos = self.pos + shift
        self.target = self.target + shift

    def dolly(self, factor):
        """Move toward the target, factor < 1 gets closer."""
        self.pos = self.target + (self.pos - self.target) * factor

    def look_from(self, side, up):
        """Look at the target from a side of it (the direction to the camera), at the same distance."""
        self.pos = self.target + normalize(side) * self.distance
        self.up = np.array(up, dtype=float)

    def frame_sphere(self, center, radius):
        """Target center from the same side, at the distance where a sphere of this radius fills most of the frame."""
        d = normalize(self.pos - self.target)
        self.target = np.array(center, dtype=float)
        self.pos = self.target + d * radius * 2.75 * math.tan(math.radians(22.5)) / math.tan(math.radians(self.fov) / 2)

    def fly(self, forward, right, upward):
        """Translate camera and target in camera frame, in units of the distance."""
        d, r, u = self.basis()
        shift = (d * forward + r * right + u * upward) * self.distance
        self.pos = self.pos + shift
        self.target = self.target + shift

    def roll(self, angle):
        d, r, u = self.basis()
        self.up = rotate(u, d, angle)

    def level(self, world_up=(0.0, 0.0, 1.0)):
        """Remove the roll, keeping the image upright with respect to world_up."""
        d = normalize(self.target - self.pos)
        wu = normalize(world_up)
        if abs(d @ wu) < 0.999:
            self.up = wu  # kept as given: Camera3d (and basis) orthogonalise it


# ---------------------------------------------------------------------- projection


def project(state, pts, nx, ny):
    """
    Project world points into screen coordinates.

    Returns (sx, sy, z): sx, sy are continuous screen coordinates (top-left origin, y
    down), z is the depth sizes on screen scale with (pixel_size(state, z)), a point being
    in front of the camera when z > ZNEAR: the depth along the view direction, or for an
    orthographic camera the distance of its target, whatever the point (depth(): the true one).
    """
    d, r, u = state.basis()
    rel = np.asarray(pts, dtype=np.float64) - state.pos
    z = np.full(rel.shape[:-1], state.distance) if state.ortho else rel @ d
    x = rel @ r
    y = rel @ u
    th = math.tan(math.radians(state.fov) / 2)
    aspect = nx / ny
    with np.errstate(divide="ignore", invalid="ignore"):
        zz = np.where(z > ZNEAR, z, np.nan)
        sx = (x / (zz * th * aspect) - state.shift + 1.0) * 0.5 * nx
        sy = (1.0 - y / (zz * th)) * 0.5 * ny
    return sx, sy, z


def window_state(state, x, y, height):
    """
    The camera of a window of an orthographic view: its centre (from the view's, y down) and
    height in units of the frame's. The same plane through the target, the same scale.
    """
    s = state.copy()
    k = s.frame_height / s.distance  # (pan is in units of the distance)
    s.pan(x * k, -y * k)
    s.frame_height *= height
    return s


def depth(state, pts):
    """Depth of points along the view direction, from the camera position (negative: behind it), whatever the projection."""
    return (np.asarray(pts, dtype=np.float64) - state.pos) @ state.basis()[0]


def ray(state, sx, sy, nx, ny):
    """
    The line of sight of the screen point (sx, sy) of an nx x ny view (inverse of project):
    (origin, unit direction). It starts at the camera; for an orthographic camera it is a whole
    line, the origin being its point at the camera's depth.
    """
    d, r, u = state.basis()
    th = math.tan(math.radians(state.fov) / 2)
    x = (2.0 * sx / nx - 1.0 + state.shift) * th * nx / ny
    y = (1.0 - 2.0 * sy / ny) * th
    if state.ortho:
        return state.pos + (r * x + u * y) * state.distance, d
    v = d + r * x + u * y
    return state.pos, v / np.linalg.norm(v)


def stereo_eyes(state, angle_deg, nx, ny):
    """
    Left and right eye cameras of a flat-screen stereo pair around the mono camera.

    The eyes are seen angle_deg apart from the target (±angle/2), on the line through the
    mono camera along its right vector, at baseline 2 D tan(angle/2) for a target at
    distance D. They look parallel to the mono camera (no toe-in, so no vertical
    disparity) and their images are shifted (``shift``, an off-axis frustum) so that the
    target is at the centre of both: zero parallax on the target, which sits on the
    screen plane; what is behind it appears behind the screen. The shift is a whole
    number of pixels so that the gas render can be a wider image cropped exactly
    (the scenes' column, scenes/). Returns (left, right).

    An orthographic camera only shows depth when it turns: its eyes are turned by ±angle/2
    around the target (about the camera's up: no vertical disparity either), without shift.
    """
    d, r, u = state.basis()
    if state.ortho:
        eyes = (state.copy(), state.copy())
        for e, side in zip(eyes, (-1, 1)):
            e.pos = state.target + rotate(state.pos - state.target, u, side * math.radians(angle_deg) / 2)
            e.up = u
        return eyes
    D = state.distance
    b = D * math.tan(math.radians(angle_deg) / 2)
    th = math.tan(math.radians(state.fov) / 2)
    px = round(math.tan(math.radians(angle_deg) / 2) / (th * nx / ny) * nx / 2)  # target offset in a parallel eye
    eyes = []
    for side in (-1, 1):
        e = state.copy()
        e.pos = state.pos + side * b * r
        e.target = state.target + side * b * r
        e.up = u
        e.shift = -side * 2.0 * px / nx
        eyes.append(e)
    return tuple(eyes)


def slice_plane(state):
    """(d, D) of a slice: the plane through the target perpendicular to the view direction d, at depth D from the camera."""
    d = state.basis()[0]
    return d, float((state.target - state.pos) @ d)


def near_slice(state, pts, ny, depth):
    """
    Points within depth x the frame's height (at the plane) of the slice plane (bool, any
    length): what of the sinks a slice shows. depth: a fraction of the frame height.
    """
    d, D = slice_plane(state)
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    return np.abs((pts - state.target) @ d) <= depth * pixel_size(state, max(D, 0.0), ny) * ny


def slice_feet(state, pos, h, nx, ny, support):
    """
    The particles a slice cuts (kernel support support x h reaching its plane, and its
    section in the frame): (index into pos, sx, sy [px, their feet on the plane, as
    project() places them], dz [distance to the plane], ps [pixel size on the plane]),
    None when the plane is behind the camera.
    """
    d, D = slice_plane(state)
    if D <= ZNEAR:
        return None
    pos, h = np.asarray(pos, dtype=float), np.asarray(h, dtype=float)
    dz = (pos - state.target) @ d
    idx = np.flatnonzero(np.abs(dz) < support * h)
    dz = dz[idx]
    sx, sy, _ = project(state, pos[idx] - dz[:, None] * d, nx, ny)
    ps = pixel_size(state, D, ny)
    R = np.sqrt(np.maximum((support * h[idx]) ** 2 - dz**2, 0.0)) / ps  # section radius, px
    vis = (sx + R > -1) & (sx - R < nx + 1) & (sy + R > -1) & (sy - R < ny + 1)
    return idx[vis], sx[vis], sy[vis], dz[vis], ps


def pixel_size(state, z, ny):
    """World size of one pixel at depth z (project's)."""
    return 2.0 * z * math.tan(math.radians(state.fov) / 2) / ny


def unproject_delta(state, z, dx_px, dy_px, ny):
    """World displacement (in the plane at depth z) for a screen displacement in pixels."""
    d, r, u = state.basis()
    s = pixel_size(state, z, ny)
    return (r * dx_px - u * dy_px) * s


def frustum_corners(state, aspect, length):
    """Corners of the frustum section at distance length (TL, TR, BR, BL)."""
    d, r, u = state.basis()
    th = math.tan(math.radians(state.fov) / 2)
    c = state.pos + d * length
    hw = length * th * aspect
    hh = length * th
    return [c + u * hh - r * hw, c + u * hh + r * hw, c - u * hh + r * hw, c - u * hh - r * hw]

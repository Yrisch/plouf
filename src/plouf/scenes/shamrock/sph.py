# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
A Phantom dump loaded in a shamrock SPH model (M4 kernel), rendered as column density
maps through a perspective camera (shamrock.math.Camera3d_f64_3). Interface: scenes/.
"""

import gc
import math
import time

import numpy as np

from ...constants import MSUN_G, MYR_S, PC_CM
from ...data.quantities import COLUMN_DIMS, display
from ...data.units import code_cgs
from ...path.camera import ZNEAR
from .. import alive_sinks, scene_meta
from . import init_shamrock


class ShamrockSPHScene:
    name = "shamrock"
    kind = "sph"
    main_only = True  # shamrock's Phantom loader makes the gas model only

    def __init__(self, fmt=None):
        """fmt: ignored, shamrock reads Phantom dumps only."""
        self.sham = init_shamrock()
        self.path = None
        self.ctx = None
        self.model = None

    @property
    def loaded(self):
        return self.model is not None

    def load(self, path, fmt=None, layer=None):
        """layer: the gas layer's name (main_only: other layers are rendered by the native scene)."""
        if path == self.path:
            return False
        sham = self.sham
        self.model = None
        self.ctx = None
        gc.collect()

        t0 = time.perf_counter()
        dump = sham.load_phantom_dump(path)
        ctx = sham.Context()
        ctx.pdata_layout_new()
        model = sham.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M4")
        cfg = model.gen_config_from_phantom_dump(dump, bypass_error=True)
        model.set_solver_config(cfg)
        model.init_scheduler(int(1e8), 1)
        model.init_from_phantom_dump(dump)
        self.ctx, self.model, self.path = ctx, model, path

        u = model.get_units().to_json()
        self.pc_per_unit = u["unit_length"] / PC_CM
        self.msun_per_unit = u["unit_mass"] / MSUN_G
        self.sigma_unit = self.msun_per_unit / self.pc_per_unit**2  # code column -> Msun/pc^2 (star extinction)
        self.code_units = {"udist": u["unit_length"], "umass": u["unit_mass"], "utime": u["unit_time"]}
        self.time = model.get_time()
        self.time_myr = self.time * u["unit_time"] / MYR_S
        self.particle_mass = model.get_particle_mass()
        self.npart = model.get_total_part_count()
        self._load_sinks()
        self.load_time = time.perf_counter() - t0
        return True

    def _load_sinks(self):
        sinks = self.model.get_sinks()
        if sinks:
            pos = np.array([s["pos"] for s in sinks], dtype=float)
            m = np.array([s["mass"] for s in sinks], dtype=float)
            racc = np.array([s["accretion_radius"] for s in sinks], dtype=float)
        else:
            pos, m, racc = np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        self.sinks = alive_sinks({"pos": pos, "mass": m, "racc": racc}, self.msun_per_unit)  # split by the look when drawn

    def gas_sample(self, n=400_000, seed=0):
        xyz = np.asarray(self.ctx.collect_data()["xyz"])
        N = len(xyz)
        if N > n:
            idx = np.random.default_rng(seed).choice(N, n, replace=False)
            xyz = xyz[idx]
        # weight such that splat_column gives Msun/pc^2 with code-unit areas
        w = self.particle_mass * N / len(xyz)  # code mass per point
        return xyz.astype(np.float32), w

    def meta(self):
        return scene_meta(self)

    # -- rendering

    def column(self, state, nx, ny, check=None):
        """Column density [Msun/pc^2] seen by the camera, (ny, nx), top row first. check: see scenes/."""
        if check:
            check()  # one shamrock call: it cannot be interrupted once started
        d, r, u = state.basis()
        # a lens shift (stereo eye) of a whole number of pixels: a centred camera wide enough, cropped
        sh = int(round(state.shift * nx / 2))
        cam = self.sham.math.Camera3d_f64_3(
            pos=tuple(state.pos),
            dir=tuple(d),
            up=tuple(u),
            nx=int(nx + 2 * abs(sh)),
            ny=int(ny),
            fovy=math.radians(state.fov),
            znear=ZNEAR,
            zfar=1e30,
        )
        arr = np.asarray(self.model.render_column_integ("rho", "f64", cam.get_rays()))
        x0 = abs(sh) + sh
        return arr.reshape(ny, nx + 2 * abs(sh))[::-1, x0 : x0 + nx]  # code units (as every scene's maps)

    def plane_cgs(self, layer=None, quantity=None, slice=False):
        """cgs value of the unit of column()'s map: a code column density (no quantities, no slices here)."""
        return code_cgs(COLUMN_DIMS, self.code_units)

    def display(self, layer=None, quantity=None, units=None, slice=False):
        """(unit label, cgs value of the display unit) of column()'s map: a column density."""
        return display(None, None, units, self.code_units)

    def column_to_points(self, origin, pts, state=None, check=None):
        """Gas column [Msun/pc^2] between origin and each point (two half-line integrals; state unused)."""
        if check:
            check()
        if len(pts) == 0:
            return np.zeros(0)
        Ray = self.sham.math.Ray_f64_3
        dirs = pts - origin
        o = tuple(origin)
        rays_cam = [Ray(o, tuple(dv), 0.0) for dv in dirs]
        rays_beyond = [Ray(tuple(p), tuple(dv), 0.0) for p, dv in zip(pts, dirs)]
        a = np.asarray(self.model.render_column_integ("rho", "f64", rays_cam))
        b = np.asarray(self.model.render_column_integ("rho", "f64", rays_beyond))
        return np.maximum(a - b, 0.0) * self.sigma_unit

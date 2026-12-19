# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Following one particle: the element of a layer alive nearest the point picked at one
dump, followed through every dump by its slot (checked with its permanent id), like a
sink: its own position and velocity, held at its last place once it is gone (accreted).

Cheap: one element per dump (a few pages of each array), READ_THREADS dumps at a time,
then cached.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ...data.readers import get_reader, resolve_format
from . import Cancelled, Track, cache_file, dumps_key, make_target, pick_elements, read_members, target_key

READ_THREADS = 4


class ParticleTrack(Track):
    """One particle through the dumps."""

    def describe(self, dump):
        i = int(np.clip(round(dump), 0, self.ndump - 1))
        gone = "" if self.alive[i] else (" (gone: held)" if self.alive[:i].any() else " (not there yet)")
        return f"{self.target['layer']} particle{gone}"

    @classmethod
    def build(cls, dumps, target, fmt=None, progress=None, cancelled=None, use_cache=True, threads=READ_THREADS):
        """Read the particle through the dumps. progress(i, n), cancelled() as GroupTrack.build. ValueError: none there."""
        dumps = list(dumps)
        fmt = resolve_format(fmt, dumps)
        t = make_target(**target)
        cp = cache_file(f"particle_{dumps_key(dumps, fmt)}_{target_key(t).split(':', 1)[1]}.npz")
        if use_cache and os.path.exists(cp):
            try:
                z = np.load(cp)
                units = {k: float(z[k]) for k in ("udist", "umass", "utime") if k in z}
                return cls(t, z["time"], z["pos"], z["vel"], z["alive"], units)
            except Exception:
                pass
        reader = get_reader(fmt)
        d0, slots, ids, real_ids = pick_elements(reader, dumps, t)

        def one(i):
            if cancelled is not None and cancelled():
                raise Cancelled()
            return i, read_members(reader.open(dumps[i]), t["layer"], slots, ids if real_ids else None)

        D = len(dumps)
        time, pos, vel, alive = np.zeros(D), np.full((D, 3), np.nan), np.full((D, 3), np.nan), np.zeros(D, bool)
        with ThreadPoolExecutor(max(int(threads), 1)) as ex:
            try:
                for done, (i, m) in enumerate(ex.map(one, range(D)), 1):
                    time[i] = m["time"]
                    if len(m["pos"]):
                        pos[i], alive[i] = m["pos"][0], True
                        if m["vel"] is not None:
                            vel[i] = m["vel"][0]
                    if progress:
                        progress(done, D)
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)
                raise
        units = {k: float(d0.units[k]) for k in ("udist", "umass", "utime") if k in d0.units}
        if use_cache:
            try:
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                np.savez_compressed(cp + ".tmp.npz", time=time, pos=pos, vel=vel, alive=alive, **units)
                os.replace(cp + ".tmp.npz", cp)
            except OSError:
                pass
        return cls(t, time, pos, vel, alive, units)

# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The interface of a fast dump reader (one subclass per simulation code, registered in READERS)."""

import numpy as np


class DumpReader:
    """
    Interface of a fast dump reader. Lengths, masses, times in code units, plus the
    code units in cgs (``udist`` [cm], ``umass`` [g], ``utime`` [s]).
    """

    name = None  # format name: --format, "format" in camera path files, READERS key
    kind = None  # data paradigm of the gas: "sph" (particles with smoothing lengths); picks the scenes (scenes/)

    @classmethod
    def sniff(cls, path):
        """True if the file at path is a dump of this format (a cheap look at its first bytes, never raises)."""
        return False

    def open(self, path):
        """
        The dump's structure (data/model.py Dump): its layers, their sizes and fields,
        units, time. Reads no field values: Layer.read reads what is asked, when asked.
        """
        raise NotImplementedError

    # -- what the rest of plouf reads today, from the standard quantities of the layers

    @staticmethod
    def gas_layer(dump):
        """The layer rendered as the gas: "gas", else the first SPH layer (None if none)."""
        return dump["gas"] if "gas" in dump else next(iter(dump.of_kind("sph")), None)

    @staticmethod
    def sink_layer(dump):
        """The sinks: "sinks", else the first layer of point masses (None if none)."""
        return dump["sinks"] if "sinks" in dump else next(iter(dump.of_kind("points")), None)

    def read_sinks(self, path):
        """
        {"time", "udist", "umass", "utime",
         "pos" (n,3), "vel" (n,3), "mass" (n,), "racc" (n,)}, in double precision.

        Row i is the sink of id i (Layer "id": stable from one dump to the next), so a sink
        keeps its index in these arrays; ids without a sink in this dump (not formed yet,
        accreted, merged) have a mass of 0. Cameras follow sinks by this index.
        """
        d = self.open(path)
        out = {"time": d.time, **{k: d.units[k] for k in ("udist", "umass", "utime")}}
        sk = self.sink_layer(d)
        if sk is None or not {"pos", "mass", "id"} <= set(sk.provides):
            ns, q = 0, {"id": np.zeros(0, np.int64)}
        else:
            q = sk.get(*(w for w in ("pos", "mass", "id", "size", "vel", "alive") if w in sk.provides))
            ns = int(q["id"].max()) + 1 if len(q["id"]) else 0
        row = q["id"]
        alive = q.get("alive", np.ones(len(row), bool))
        for key, std, shape in (("pos", "pos", (ns, 3)), ("vel", "vel", (ns, 3)), ("mass", "mass", (ns,)), ("racc", "size", (ns,))):
            a = np.zeros(shape)
            if std in q:
                a[row] = q[std]
            out[key] = a
        out["mass"][row[~alive]] = np.minimum(out["mass"][row[~alive]], 0.0)  # dead: mass <= 0
        return out

    def read_gas(self, path):
        """
        {"time", "udist", "umass", "utime",
         "pos" (n,3) float array of every particle slot,
         "h" (n,) smoothing lengths (meaningless for dead slots),
         "alive" (n,) bool (False for accreted / dead particles),
         "ids" (n,) int64 permanent particle ids,
         "mass" particle mass (scalar or (n,) array)}
        """
        d = self.open(path)
        gas = self.gas_layer(d)
        if gas is None:
            raise ValueError(f"{path}: no gas layer (layers: {', '.join(d.layers)})")
        q = gas.get("pos", "size", "alive", "id", "mass")
        out = {"time": d.time, **{k: d.units[k] for k in ("udist", "umass", "utime")}}
        out.update(pos=q["pos"], h=q["size"], alive=q["alive"], ids=q["id"], mass=q["mass"])
        return out

# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The interface of a fast dump reader (one subclass per simulation code, registered in READERS)."""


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

    def read_sinks(self, path):
        """
        {"time", "udist", "umass", "utime",
         "pos" (n,3), "vel" (n,3), "mass" (n,), "racc" (n,)}

        A sink must keep its index in these arrays from one dump to the next (sinks that
        disappear keep their slot with a mass <= 0); cameras follow sinks by index.
        """
        raise NotImplementedError

    def read_gas(self, path):
        """
        {"time", "udist", "umass", "utime",
         "pos" (n,3) float array of every particle slot,
         "h" (n,) smoothing lengths (|h|, may be <= 0 for dead slots),
         "alive" (n,) bool (False for accreted / dead particles),
         "ids" (n,) int64 permanent particle ids, or None (then the slot index is used),
         "mass" particle mass (scalar or (n,) array)}
        """
        raise NotImplementedError

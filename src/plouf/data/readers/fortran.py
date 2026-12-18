# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Sequential unformatted Fortran files: records framed by their byte length (Phantom, RAMSES, ...)."""

import struct


class FortranFile:
    """Record by record over an open binary file (little endian, 4-byte record markers)."""

    def __init__(self, f):
        self.f = f

    def record_length(self):
        n = struct.unpack("<i", self.f.read(4))[0]
        self.f.seek(-4, 1)
        return n

    def read(self):
        (n,) = struct.unpack("<i", self.f.read(4))
        data = self.f.read(n)
        (n2,) = struct.unpack("<i", self.f.read(4))
        if n2 != n:
            raise IOError("corrupted fortran record")
        return data

    def skip(self):
        (n,) = struct.unpack("<i", self.f.read(4))
        self.f.seek(n + 4, 1)

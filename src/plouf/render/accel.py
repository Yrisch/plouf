# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The compute switch: numpy or numba for the heavy loops of the renders and of the proxy.

Five functions have a numba version (render/numba_kernels.py): the proxy splat
(compose.splat_sph), the numpy SPH renderer's stamps (sph._deposit_stamps,
sph._deposit_whole), the star PSF table and stamps (StarLight.kernels, StarLight._stamp),
and the colour pass of compose (gas index, colormap, star blend). The numpy versions are
the reference: same arguments, same results (to float rounding, tested), and the only
ones when numba is not installed.

The choice is per process ("auto", "numpy" or "numba": --compute, PLOUF_COMPUTE): the
editor, its render process and the batch renderer each call set_compute. "auto" uses
numba when it imports. Distinct from --backend (shamrock or the numpy SPH renderer):
the numba kernels speed up the numpy SPH renderer, and the star layer and compositing of
either backend.
"""

import os

COMPUTES = ("auto", "numpy", "numba")

_active = None  # "numpy" or "numba" once chosen
_kernels = None


def numba_available():
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True


def set_compute(name=None):
    """Choose the implementation of this process: "auto" (numba if installed), "numpy" or "numba". Returns the one used."""
    global _active
    name = name or os.environ.get("PLOUF_COMPUTE") or "auto"
    if name not in COMPUTES:
        raise ValueError(f"unknown compute {name!r} (known: {', '.join(COMPUTES)})")
    if name == "numba" and not numba_available():
        raise ImportError("--compute numba: the numba module is not installed (pip install numba)")
    _active = "numba" if name == "numba" or (name == "auto" and numba_available()) else "numpy"
    return _active


def active():
    """The implementation in use ("numpy" or "numba"); chosen from PLOUF_COMPUTE / auto at first use."""
    if _active is None:
        set_compute()
    return _active


def use_numba():
    return active() == "numba"


def kernels():
    """The numba kernels module (compiled at first call of each kernel, cached on disk)."""
    global _kernels
    if _kernels is None:
        from . import numba_kernels

        _kernels = numba_kernels
    return _kernels

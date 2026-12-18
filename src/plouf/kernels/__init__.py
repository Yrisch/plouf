# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The heavy loops of plouf, compiled with numba, one implementation each, grouped by domain:

    sph     the M4 column kernel and its pixel stamps (native SPH renderer)
    splat   the proxy splat of the instant views (any particle-like sample)
    image   cubic upsampling, colour index, colormap gather, shading
    stars   point spread function table, star stamps, stretch

Kernels only take arrays and numbers: no camera, look or scene (their callers in
render/ and scenes/ turn those into numbers), and they import only numpy, scipy and
numba. The ones that run in the GUI process (splat) are serial and release the GIL
(nogil); the render ones run in parallel over bands of image rows (prange), never two
threads on one pixel, so their results do not depend on the number of threads. No
fastmath: float64 where a real render needs it (float32 where the instant views or the
stamps' table lookups are float32 by design, see each kernel).

Compiled at first call and cached on disk next to the sources (numba falls back to a
user cache directory when that is not writable): the first run after a change takes a
few seconds per kernel.
"""

try:
    import numba  # noqa: F401
except ImportError as e:  # a clear message instead of a traceback deep in a render
    raise ImportError("plouf needs numba: pip install numba") from e

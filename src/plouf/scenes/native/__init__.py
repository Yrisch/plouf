# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
plouf's own renderers, one module per data paradigm (sph.py: SPH and other particles) over
what they share (base.py), for when
shamrock is not installed or has no solver for the data. They read the dumps with the
fast readers (data/readers/) and draw with the numba kernels (kernels/).
"""

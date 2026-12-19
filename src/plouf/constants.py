# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Physical constants and conventions shared by the modules (cgs unless stated)."""

MSUN_G = 1.9891e33  # solar mass [g]
PC_CM = 3.086e18  # parsec [cm]
MYR_S = 3.15576e13  # megayear [s]
AU_PER_PC = 206264.8

STAR_MAX_RACC_PC = 0.01  # sink mode "cluster": sinks with a smaller accretion radius [pc] are stars, the others cores
GROUP_RADIUS_PC = 1.0  # default radius [pc] of the groups of particles a camera follows (path/track/group.py)
GROUP_MIN_ALIVE = (0.01, 10)  # a group is gone (held in place) with fewer members alive than this fraction, and this number

# how sinks are drawn (look["sinks"]; path/track/sinks.split_sinks): mode -> UI name.
# Whether they are drawn at all is look["show_sinks"] (the old mode "hidden" loads as show_sinks False).
SINK_MODES = {
    "markers": "plain markers",  # every sink a disc of its accretion radius (at least a few px), one colour
    "cluster": "cluster: stars and cores",  # accretion radius < star_max_racc_pc: star (photometry), else core disc
    "stars": "all stars",  # every sink a star, photometry from its mass
}
DEFAULT_SINK_MODE = "markers"

# a layer drawn as a quantity (data/quantities.py): pixels whose column is below this
# fraction of the frame's bright columns (99th percentile) see nothing (drawn empty), so
# averages of nearly nothing (kernel tails, upsampling residue) do not show
QUANTITY_EMPTY_BELOW = 1e-6

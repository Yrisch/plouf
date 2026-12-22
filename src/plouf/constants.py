# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Physical constants and conventions shared by the modules (cgs unless stated)."""

import math

MSUN_G = 1.9891e33  # solar mass [g]
MEARTH_G = 5.9722e27  # Earth mass [g]
MJUP_G = 1.89813e30  # Jupiter mass [g]
PC_CM = 3.086e18  # parsec [cm]
AU_CM = 1.495978707e13  # astronomical unit [cm]
RSUN_CM = 6.957e10  # solar radius [cm]
KM_CM = 1e5  # kilometre [cm]
MYR_S = 3.15576e13  # megayear [s]
YR_S = MYR_S / 1e6  # Julian year [s]
DAY_S = 86400.0  # day [s]

# SI, for the star photometry (render/stars.py)
LSUN_W = 3.828e26  # solar luminosity [W]
RSUN_M = RSUN_CM / 100  # solar radius [m]
PC_M = PC_CM / 100  # parsec [m]
SIGMA_SB_SI = 5.670374419e-8  # Stefan-Boltzmann [W m^-2 K^-4]
H_PLANCK_SI = 6.62607015e-34  # Planck [J s]
C_LIGHT_SI = 2.99792458e8  # speed of light [m/s]
K_BOLTZ_SI = 1.380649e-23  # Boltzmann [J/K]

MAIN_LAYER = "gas"  # the looks' name of the main layer of a dump, whatever the dump calls it (data/model.py Dump.main)

# the display units of plouf before they could be chosen (data/units.py: the "cloud" preset):
# what path files from then were shown in, and the units of their colour ranges
LEGACY_UNITS = {"length": "pc", "mass": "M☉", "time": "Myr", "velocity": "km/s", "density": "g/cm³", "column": "M☉/pc²"}
# the code units assumed without a dump (cgs values of the code length, mass, time)
DEFAULT_CODE_UNITS = {"udist": PC_CM, "umass": MSUN_G, "utime": MYR_S}
LOG_MSUN_PC2 = math.log10(MSUN_G / PC_CM**2)  # log10 of 1 Msun/pc^2 in g/cm^2 (-3.680)
# colour ranges are saved in cgs (data/units.py): the gas range before any fit, 10^0.1 .. 10^3.5 Msun/pc^2
DEFAULT_CLIM = (0.1 + LOG_MSUN_PC2, 3.5 + LOG_MSUN_PC2)

STAR_MAX_RACC_PC = 0.01  # sink mode "cluster": sinks with a smaller accretion radius [pc] are stars, the others cores
STAR_ORTHO_DISTANCE_PC = 10.0  # an orthographic camera is at infinity: its stars shine as from this distance (that of absolute magnitudes)
GROUP_RADIUS_FRAC = 0.02  # default radius of the groups of particles a camera follows (path/track/group.py), × the distance to the camera's target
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

# sizes on the picture (overlays, sink markers) are in px of a frame this tall, scaled with the
# frame height: the same look at any resolution
REF_HEIGHT = 1080

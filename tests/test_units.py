# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Display units (data/units.py): detected from any dump's code units, only for showing numbers."""

import math

import pytest

from plouf.constants import AU_CM, LOG_MSUN_PC2, MSUN_G, MYR_S, PC_CM, YR_S
from plouf.data.units import describe, detect, normalize, time_label, unit_cgs, unit_label

CLOUD = {"udist": PC_CM, "umass": MSUN_G, "utime": MYR_S / 0.978}  # Phantom's G = 1 time unit for pc, Msun: ~0.98 Myr
DISC = {"udist": AU_CM, "umass": MSUN_G, "utime": YR_S / (2 * math.pi)}  # G = 1 with au, Msun
GALAXY = {"udist": 1e3 * PC_CM, "umass": 1e10 * MSUN_G, "utime": 1e3 * MYR_S}  # a RAMSES-like kpc / 1e10 Msun / Gyr run


def test_detection_fits_the_nearest_units_whatever_the_code():
    u = detect(CLOUD)
    assert (u["length"], u["mass"], u["time"], u["column"]) == ("pc", "M☉", "Myr", "M☉/pc²")
    u = detect(DISC)
    assert (u["length"], u["mass"], u["time"], u["column"]) == ("au", "M☉", "yr", "g/cm²")
    u = detect(GALAXY)
    assert (u["length"], u["mass"], u["time"], u["column"]) == ("kpc", "M☉", "Gyr", "M☉/pc²")
    assert detect(None) == normalize(None)  # without dumps: the default (cloud)


def test_display_units_convert_from_code_units():
    u = detect(DISC)
    assert unit_cgs(u, (1, 0, 0), DISC) == AU_CM and unit_label(u, (1, 0, 0)) == "au"
    assert unit_cgs(u, (-2, 1, 0), DISC) == 1.0 and unit_label(u, (-2, 1, 0)) == "g/cm²"
    assert unit_label(u, (2, 0, -2)) == "au²/yr²"  # (no named unit: from the base ones)
    assert unit_cgs(u, (2, 0, -2), DISC) == pytest.approx(AU_CM**2 / YR_S**2)
    code = normalize({"length": "code", "column": "code"})
    assert unit_cgs(code, (1, 0, 0), DISC) == AU_CM and unit_label(code, (1, 0, 0)) == "code"
    assert unit_cgs(code, (-2, 1, 0), DISC) == pytest.approx(MSUN_G / AU_CM**2)
    assert math.log10(unit_cgs(normalize(None), (-2, 1, 0), CLOUD)) == pytest.approx(LOG_MSUN_PC2)
    assert normalize({"length": "furlong", "mass": "M⊕"})["length"] == "pc" and normalize({"mass": "M⊕"})["mass"] == "M⊕"
    assert describe(detect(CLOUD)) == "pc · M☉ · Myr · M☉/pc²"


def test_time_labels_are_in_the_display_unit():
    assert time_label(1.0, CLOUD, detect(CLOUD)) == f"t = {1 / 0.978:.2f} Myr"
    assert time_label(2 * math.pi, DISC, detect(DISC), 1) == "t = 1.0 yr"
    assert time_label(3.0, DISC, {"time": "code"}) == "t = 3.00 (code)"

# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""What a frame says beside its picture, as plain data: written on it by render/overlays.py."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Legend:
    time: str = None  # the dump's time in the display units ("t = 5.24 Myr", data/units.py time_label), None: unknown

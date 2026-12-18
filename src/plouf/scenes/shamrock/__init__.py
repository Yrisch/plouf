# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Scenes rendered through shamrock, one module per shamrock solver (sph.py: the SPH model
loaded from Phantom dumps). This package is the only place that imports the shamrock
python module (built separately, from <shamrock build>/pysham), lazily: in the editor only
the render process does (render/server.py), never the GUI process.
"""

import atexit

_shamrock = None


def init_shamrock(sycl_cfg="0:0", loglevel=0):
    """The shamrock module, its runtime initialised once per process (ImportError if not installed)."""
    global _shamrock
    if _shamrock is None:
        import shamrock

        _shamrock = shamrock
    if not _shamrock.sys.is_initialized():
        _shamrock.change_loglevel(loglevel)
        _shamrock.sys.init(sycl_cfg)
        atexit.register(_shamrock.sys.close)
    return _shamrock

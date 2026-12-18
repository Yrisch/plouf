# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Fast, partial readers of simulation dumps, one module per simulation code, for what
plouf needs without a full load:

* ``read_sinks(path)``: the sink particles (trajectories for cameras following a sink),
* ``read_gas(path)``: the gas (instant proxy views, and the native renderer).

With shamrock, the real renders do not use these: they load the dump in shamrock
(scenes/shamrock/). Without it, the native renderer (scenes/native/) renders from read_gas.

A reader is a subclass of DumpReader (base.py) registered in READERS under its format
name; its sniff(path) recognises its files, so the format of the dumps is detected
(detect); ``--format`` on the command line or ``"format"`` in a camera path file
overrides it. To support another code: a module here, a DumpReader subclass with sniff,
read_sinks and read_gas, registered below.
"""

from .base import DumpReader
from .phantom import PhantomReader

READERS = {r.name: r for r in (PhantomReader,)}
__all__ = ["READERS", "DumpReader", "detect", "get_reader", "resolve_format"]


def detect(path):
    """The format name of the dump at path (ValueError if no reader recognises it)."""
    for name, r in READERS.items():
        if r.sniff(path):
            return name
    raise ValueError(f"{path}: not a dump plouf can read (known formats: {', '.join(READERS)}; or set --format)")


def resolve_format(fmt=None, dumps=()):
    """fmt if given, else the format detected from the first dump, else None (no dump)."""
    if fmt:
        return fmt
    dumps = list(dumps)
    return detect(dumps[0]) if dumps else None


def get_reader(fmt=None, path=None):
    """A reader of format fmt, or of the format detected from path (ValueError without either)."""
    fmt = resolve_format(fmt, [path] if path else ())
    if fmt is None:
        raise ValueError("no dump format given and no dump to detect it from")
    try:
        return READERS[fmt]()
    except KeyError:
        raise ValueError(f"unknown dump format {fmt!r} (known: {', '.join(READERS)})") from None

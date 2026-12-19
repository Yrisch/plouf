# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The previews of the dumps (data/previews/), read in the background and kept in memory.

The instant views of the editor (viewfinder proxy, world view) draw a preview of each
dump, read directly with the fast reader of the dump format (data/readers/, no
shamrock), so scrubbing and playing the timeline shows the right dump at once, while
the scenes only load a dump for the real renders. What a preview is depends on the
layer's kind; this cache does not look inside (only at the nbytes of its arrays).

Several dumps are read at once (~3x faster with 4 readers than with 1), so playing
through the dumps keeps up. With processes=True (the editor) the reading runs in worker
processes, so it does not take the GUI thread's time (the GIL); the cache threads only
dispatch and wait.
"""

import collections
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .previews import make_preview


def _exit_with_parent(parent):
    """Worker process initializer: exit when the editor is gone (killed or crashed), not linger as an orphan."""

    def watch():
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


class ProxyCache:
    """
    LRU cache of dump previews, filled by background threads, for the dumps of format fmt.

    want(paths) gives the dumps to load, most urgent first (it replaces the previous
    list); the workers start them in that order. on_ready(path, error) is called from a
    worker thread when one is done. missing: the dumps without a preview, path -> why
    (an error message, or None when the kind of their layer has no preview).
    """

    def __init__(self, fmt, n_sample=400_000, budget_mb=1024, on_ready=None, workers=4, processes=False):
        self.fmt = fmt
        self.layers = ()  # the other layers whose previews the entries carry (set_layers)
        self.quantities = {}  # layer -> the quantity its previews carry the values of (set_layers)
        self._gen = 0  # bumped by set_layers: previews read before are dropped
        self.n_sample = n_sample
        self.budget = budget_mb * 1e6
        self.on_ready = on_ready
        self.entries = collections.OrderedDict()  # path -> sample, least recently used first
        self.missing = {}
        self.queue = []
        self.loading = set()
        self.load_time = 0.0
        self._cond = threading.Condition()
        self._stop = False
        self._pool = None
        if processes:
            self._pool = ProcessPoolExecutor(
                max(1, workers), mp_context=mp.get_context("spawn"), initializer=_exit_with_parent, initargs=(os.getpid(),)
            )
        self._threads = [
            threading.Thread(target=self._run, name=f"proxy-cache-{i}", daemon=True) for i in range(max(1, workers))
        ]
        for t in self._threads:
            t.start()

    @property
    def capacity(self):
        """Number of previews that fit in the memory budget (counted as points: position and size, 16 bytes each, per layer)."""
        return max(int(self.budget // (self.n_sample * 16 * (1 + len(self.layers)) + 1024)), 2)

    def set_layers(self, names, quantities=None):
        """
        The other layers the previews must carry (those drawn), and the quantities they
        carry the values of ({layer: quantity}, data/quantities.py). Another set empties the
        cache (the dumps are read again, with them). True if it changed.
        """
        names = tuple(sorted(names))
        quantities = {k: v for k, v in (quantities or {}).items() if v is not None}
        with self._cond:
            if names == self.layers and quantities == self.quantities:
                return False
            self.layers, self.quantities = names, quantities
            self.entries.clear()
            self._gen += 1
            self._cond.notify_all()
            return True

    def get(self, path):
        with self._cond:
            e = self.entries.get(path)
            if e is not None:
                self.entries.move_to_end(path)
            return e

    def has(self, path):
        with self._cond:
            return path in self.entries

    def want(self, paths):
        with self._cond:
            seen = set()
            self.queue = [p for p in paths if p and not (p in seen or seen.add(p))][: self.capacity]
            for p in reversed(self.queue):  # keep the wanted ones out of the eviction
                if p in self.entries:
                    self.entries.move_to_end(p)
            self._cond.notify_all()

    def nbytes(self):
        with self._cond:
            arrays = lambda e: [v for v in e.values() if isinstance(v, np.ndarray)]  # noqa: E731
            return sum(v.nbytes for e in self.entries.values() for p in (e, *e.get("layers", {}).values()) for v in arrays(p))

    def close(self):
        """Stop reading. No on_ready call after this returns (its receiver may be gone)."""
        with self._cond:
            self._stop = True
            self.on_ready = None
            self._cond.notify_all()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _next(self):
        for p in self.queue:
            if p not in self.entries and p not in self.missing and p not in self.loading:
                return p
        return None

    def _run(self):
        while True:
            with self._cond:
                while not self._stop and self._next() is None:
                    self._cond.wait()
                if self._stop:
                    return
                path = self._next()
                self.loading.add(path)
                gen, layers, quantities = self._gen, self.layers, dict(self.quantities)
            err = None
            try:
                if self._pool is not None:
                    sample = self._pool.submit(make_preview, self.fmt, path, self.n_sample, layers, quantities).result()
                else:
                    sample = make_preview(self.fmt, path, self.n_sample, layers, quantities)
            except Exception as e:  # unreadable dump: remembered, not retried
                sample, err = None, f"{type(e).__name__}: {e}"
            with self._cond:
                if self._stop:  # closed meanwhile (the pool's jobs are cancelled): nothing to report
                    return
                self.loading.discard(path)
                self._cond.notify_all()  # the others may be waiting for a free path
                if gen != self._gen:  # read for other layers: read again
                    continue
                if sample is None:
                    self.missing[path] = err
                else:
                    self.entries[path] = sample
                    self.load_time = sample["load_time"]
                    while len(self.entries) > self.capacity:
                        self.entries.popitem(last=False)
                on_ready = self.on_ready
            if on_ready:
                on_ready(path, err)

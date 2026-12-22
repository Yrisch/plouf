# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Background work of the editor: the render process (shamrock, or the numpy renderer), the sink tracks
and group tracks readers.
Workers never touch widgets; they report through Qt signals to the GUI thread.
"""

import multiprocessing as mp
import threading
import traceback

from PyQt6 import QtCore
from PyQt6.QtCore import QTimer, pyqtSignal

from ..path.track import Cancelled, build_target
from ..path.track.sinks import SinkTracks
from ..render import server


class TracksBuilder(QtCore.QThread):
    """Reads the sink block of every dump in the background (cached in ~/.cache/plouf)."""

    progress = pyqtSignal(int, int)
    done = pyqtSignal(object, object)  # dumps tuple, SinkTracks or exception

    def __init__(self, dumps, fmt):
        super().__init__()
        self.dumps = tuple(dumps)
        self.fmt = fmt

    def run(self):
        try:
            tr = SinkTracks.build(
                list(self.dumps), progress=lambda i, n: self.progress.emit(i, n) if i % 20 == 0 else None, fmt=self.fmt
            )
            self.done.emit(self.dumps, tr)
        except Exception as e:  # unreadable dump: following is disabled
            self.done.emit(self.dumps, e)


class TargetBuilder(QtCore.QThread):
    """Reads the track of a particle or a group through the dumps in the background (path/track/, cached)."""

    progress = pyqtSignal(str, int, int)  # target key, dumps read, dumps
    done = pyqtSignal(object, str, object)  # dumps tuple, target key, track.Track or exception (None: cancelled)

    def __init__(self, dumps, key, target, fmt):
        super().__init__()
        self.dumps, self.key, self.target, self.fmt = tuple(dumps), key, target, fmt
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            tr = build_target(list(self.dumps), self.target, fmt=self.fmt, cancelled=lambda: self._cancel,
                                  progress=lambda i, n: self.progress.emit(self.key, i, n) if i % 10 == 0 or i == n else None)  # fmt: skip
            self.done.emit(self.dumps, self.key, tr)
        except Cancelled:
            self.done.emit(self.dumps, self.key, None)
        except Exception as e:  # unreadable dump, nothing there: it cannot be followed
            self.done.emit(self.dumps, self.key, e)


class ProxyBridge(QtCore.QObject):
    """Delivers the proxy cache notifications (worker thread) to the GUI thread."""

    ready = pyqtSignal(str, object)


class _LatestBridge(QtCore.QObject):
    done = pyqtSignal(object, object)  # key, result


class LatestWorker:
    """
    One background thread running the latest job only: submit(key, fn) replaces the job
    not started yet, so a view that keeps changing never queues work. fn(stale) runs in
    the thread (no widget access) and may return None early when stale() says a newer job
    is waiting. Its result reaches on_done(key, result) in the GUI thread (queued signal).
    While the jobs keep coming (dragging), a newer one is always waiting: a job that gives
    up when stale then never shows anything, so only give up on jobs whose replacement is
    sure to finish (the viewfinder drops a stale full proxy, never a coarse one).
    Used for the viewfinder proxy: the splat and colormap of a frame take 50-150 ms, which
    on the GUI thread capped the interaction at ~20 fps and froze it when the view settled.
    """

    def __init__(self, on_done, name="latest-worker"):
        self._bridge = _LatestBridge()
        self._bridge.done.connect(on_done)
        self._cond = threading.Condition()
        self._job = None
        self._closed = False
        self._name = name
        self._thread = None

    def submit(self, key, fn):
        with self._cond:
            if self._closed:
                return
            self._job = (key, fn)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()
            self._cond.notify()

    def stale(self):
        """A newer job is waiting (or the worker is closed): the running one is not wanted any more."""
        return self._job is not None or self._closed

    def close(self):
        """Stop the thread; no result is delivered after this (the receiver may be gone)."""
        with self._cond:
            self._closed = True
            self._job = None
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while self._job is None and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                key, fn = self._job
                self._job = None
            try:
                result = fn(self.stale)
            except Exception:
                traceback.print_exc()
                result = None
            if result is None or self._closed:
                continue
            try:
                self._bridge.done.emit(key, result)
            except RuntimeError:  # the bridge was deleted with its owner
                return


class RenderClient(QtCore.QObject):
    loaded = pyqtSignal(object)
    frame = pyqtSignal(object)
    saved = pyqtSignal(object)  # {"id", "file", "info"}: an export is written
    error = pyqtSignal(object)
    status = pyqtSignal(str)
    cancelled = pyqtSignal(object)  # {"id"}: a render dropped because the view changed (cancel)

    def __init__(self, sycl, sample_n, engine="auto"):
        super().__init__()
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.generation = ctx.Value("i", 0)  # incremented by cancel(): renders asked before are dropped
        self.proc = ctx.Process(
            target=server.server_main, args=(child, sycl, sample_n, engine, self.generation), daemon=True
        )
        self.name = None  # engine of the process once it is ready: "shamrock" or "native"
        self.proc.start()
        child.close()
        self.last_id = 0
        self.busy = False
        self._dead = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(15)

    def request(self, state, dump, nx, ny, look, save=None, exposure=None, fmt=None, figure=None):
        """Ask for a frame (signal frame), or with save (a file name) for an export written there (signal saved), as a scientific figure with its options (figure). Returns its id."""
        self.last_id += 1
        self.conn.send(
            {
                "cmd": "render",
                "id": self.last_id,
                "dump": dump,
                "state": state.to_dict(),
                "nx": int(nx),
                "ny": int(ny),
                "look": dict(look),
                "save": save,
                "figure": figure,
                "exposure": exposure,
                "format": fmt,
                "gen": self.generation.value,
            }
        )
        if save is None:
            self.busy = True
        return self.last_id

    def cancel(self):
        """Drop the renders asked so far (not the exports): the view they were for is gone."""
        with self.generation.get_lock():
            self.generation.value += 1

    def send_tracks(self, path):
        try:
            self.conn.send({"cmd": "tracks", "path": path})
        except (OSError, ValueError):
            pass

    def _poll(self):
        try:
            while self.conn.poll():
                msg = self.conn.recv()
                t = msg["type"]
                if t == "loaded":
                    self.loaded.emit(msg)
                elif t == "frame":
                    if msg["id"] == self.last_id:
                        self.busy = False
                    self.frame.emit(msg)
                elif t == "saved":
                    if msg["id"] == self.last_id:
                        self.busy = False
                    self.saved.emit(msg)
                elif t == "error":
                    self.busy = False
                    self.error.emit(msg)
                elif t == "cancelled":
                    if msg["id"] == self.last_id:
                        self.busy = False
                    self.cancelled.emit(msg)
                elif t == "status":
                    self.status.emit(msg["msg"])
                elif t == "engine":
                    self.name = msg["name"]
        except (EOFError, OSError):
            pass
        if not self._dead and not self.proc.is_alive():
            self._dead = True
            self.error.emit({"id": None, "msg": f"render process died (exit code {self.proc.exitcode})"})

    def close(self):
        try:
            self.conn.send({"cmd": "quit"})
        except Exception:
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()

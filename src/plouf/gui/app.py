# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
plouf main window, two modes (Mode menu, Ctrl+1 / Ctrl+2):

* View / navigate (gui/viewmode.py, the default): explore the dumps with a free camera.
* Movie editor (with --path, or when a camera path is opened): build a keyframed 3D
  camera path through a Phantom simulation and preview it with column density renders
  (shamrock, or the numpy SPH renderer without it).

    ./plouf [dumps ...] [--path path.json] [--sycl 0:0] [--engine auto|shamrock|native]

The modes are independent (each its own camera and look); they share the dumps, the
proxy samples, the sink tracks and the render process.

Layout, the same in both modes (frame.py)
    top     the tools: axis views, orthographic, slice, fov and distance, save (movie: the keys)
    middle  the view; movie: the viewfinder (what the camera sees), the world view (whole simulation,
            camera path, keyframe cameras, drag handles) in its corner, or the reverse (inset.py)
    bottom  the dumps; movie: the timeline (keyframes, simulation dump track, playhead)
    right   the side panel, in sections

Viewfinder controls (click it first to give it focus)
    LMB drag         orbit around the target          wheel        dolly toward target
    Shift+LMB / MMB  pan                              Ctrl+wheel   zoom (fov)
    RMB / Ctrl+LMB   look around (turn the head)      Alt+wheel    dolly zoom (vertigo)
    W/S A/D R/F      fly forward/back, left/right, up/down     Q/E roll    (Shift = x5)
                     (AZERTY layout, View menu or --keyboard azerty: Z/S Q/D R/F fly, A/E roll)

World view controls
    LMB drag         orbit the view / drag a handle (camera position or target)
    Ctrl+drag handle move the camera and its target together
    Shift+LMB / MMB  pan the view      wheel  zoom      F frame all      1/3/7 front/side/top
    axis gizmo       click an axis end (bottom left) to look from that side, again for the opposite side

Global
    K  key the current camera at the playhead      Del  delete the key at the playhead
    Space play/pause   Left/Right step a frame     PgUp/PgDown previous/next key
    Ctrl+Z / Ctrl+Shift+Z undo/redo   Ctrl+S save   Ctrl+O open

When the playhead sits on a keyframe, every camera edit modifies that keyframe.
Elsewhere, edits move a free "live" camera; press K to turn it into a keyframe.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QColor

from ..constants import DEFAULT_CODE_UNITS, GROUP_RADIUS_FRAC, MAIN_LAYER, PC_CM
from ..data.proxycache import ProxyCache
from ..data.readers import READERS, find_dumps, get_reader, resolve_format
from ..path.track.sinks import cache_path, split_sinks
from ..path.track import PICK_PIXELS, is_sink, make_target, methods_for, pick_center, target_key, target_method
from ..path.camera import ZNEAR, CamState, project, ray
from ..path.campath import CameraPath, layer_look, layer_looks, make_orbit
from ..render.figure import FORMATS
from ..render.legend import make_legend
from ..render.stars import StarLight, star_exposure
from ..scenes import ENGINES, drawable_kinds
from .author import Author
from .frame import ViewTools, build_frame
from .inset import InsetViews
from .inspectors import OrbitDialog, RenderDialog
from .keymaps import KEYMAPS, keymap_hint
from .livecamera import LiveCamera, fit_clim, mass_sphere, refit_ranges, sample_entries, set_layer_clim, set_scale
from .moviepanel import MoviePanel
from .qtutil import np_to_qimage
from .timeline import TimeBar
from .viewfinder import Viewfinder
from ..data.quantities import COLUMN_DIMS, DENSITY_DIMS, dims_of
from ..data.quantities import display as quantity_display
from ..data.quantities import quantities as layer_quantities
from ..data.units import CHOICES as UNIT_CHOICES
from ..data.units import PRESETS as UNIT_PRESETS
from ..data.units import describe as describe_units
from ..data.units import detect as detect_units
from ..data.units import migrate_quantity_ranges, time_label, unit_cgs, unit_label
from ..data.units import normalize as normalize_units
from .viewmode import ViewMode
from .workers import TargetBuilder, RenderClient, ProxyBridge, TracksBuilder
from .worldview import WorldView

SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # holds the plouf package


class Editor(LiveCamera, QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.settings = QtCore.QSettings("plouf", "plouf")
        self.author = Author(self.settings)
        self.keyboard = args.keyboard or self.settings.value("keyboard", "qwerty")
        if self.keyboard not in KEYMAPS:
            self.keyboard = "qwerty"
        self.settings.setValue("keyboard", self.keyboard)
        self.path_file = None
        if args.path and os.path.exists(args.path):
            self.path = CameraPath.load(args.path)
            self.path_file = args.path
        else:
            self.path = CameraPath(look=self.author.new_look())
            self.path_file = args.path
        dumps = expand_dumps(args.dumps)
        if dumps:
            self.path.dumps = dumps
        if getattr(args, "format", None):
            self.path.format = args.format

        self.t = 0.0
        self.live = CamState(pos=[0, -40, 15], target=[0, 0, 0], up=[0, 0, 1])
        self.live_dirty = False
        self.sample = None
        self.layer_samples = {}  # name -> sample of the other layers drawn, with the gas's (livecamera.sample_entries)
        self.sample_values = {}  # the gas sample's quantity values, if it is drawn as one
        self._fit_default = set()  # layers just ticked whose default Σ range waits for their sample
        self._fit_quantity = set()  # layers drawn as another quantity whose scale and range wait for their sample
        self.sample_size = None  # sizes of the preview points (SPH: smoothing lengths grown for the sampling), None if unknown
        self.weight = None
        self.sinks = None
        self.meta = None
        self.sample_id = 0
        self.proxy_path = None  # dump of the sample shown in the instant views
        self.proxy = None
        self._proxy_bridge = ProxyBridge()
        self._proxy_bridge.ready.connect(self.on_proxy_ready)
        self._prefetch_key = None
        self._sink_cache = (None, None)
        self.preview_width = 640
        self.preview_img = None
        self.preview_info = {}
        self.preview_key = None
        self.pending = {}
        self.playing = False
        self._play_stop = None  # time where play_to_next_key stops
        self.movie_proc = None
        # what is followed (path/track/): sinks (int ids), particles and groups (str keys)
        self.selected = None  # target picked in the movie editor's views
        self.targets = {}  # particle / group key -> definition: every one picked in either mode (paths save those their keys follow)
        self.target_tracks = {}  # particle / group key -> its track.Track for self.tracks_dumps (given to the path)
        self.target_status = {}  # particle / group key -> text while its track is read, or why it cannot be
        self._target_jobs = {}  # particle / group key -> TargetBuilder
        self._target_jobs_dropped = []  # cancelled builders, kept until their thread ends
        self.track_method = "particle"  # what a click on the gas picks (TrackingPanel; both modes)
        self.group_radius_pc = None  # radius of the next group picked [pc]; None: group_radius, from the view's scale
        self.tracks = None  # SinkTracks of self.tracks_dumps
        self.tracks_dumps = None
        self.tracks_status = "no simulation dumps"
        self._tracks_job = None
        self._format = (None, None)  # (first dump, its detected format): dump_format
        self._layers = (None, None, {}, None, True)  # (dumps key, [(name, kind)], {name: Layer}, code units, sinks?): dump_layers, has_sinks

        self.mode = None  # "view" or "movie", see set_mode
        self.starlight = StarLight()  # star colours / auto exposure in the editor
        self.render_client = RenderClient(args.sycl, args.sample, getattr(args, "engine", None) or "auto")
        self.render_client.loaded.connect(self.on_loaded)
        self.render_client.frame.connect(self.on_frame)
        self.render_client.saved.connect(self.on_saved)
        self.render_client.error.connect(self.on_error)
        self.render_client.status.connect(lambda m: self.statusBar().showMessage(m, 5000))

        self._set_palette()
        self._build_ui()
        self.render_client.frame.connect(self.viewmode.on_frame)
        self.render_client.error.connect(self.viewmode.on_error)
        self.render_client.cancelled.connect(lambda m: self.pending.pop(m["id"], None))
        self.render_client.cancelled.connect(lambda m: self.viewmode.pending.pop(m["id"], None))
        self.ensure_tracks()
        self.ensure_proxy()
        self.history = [self.path.to_dict()]
        self.hpos = 0
        self.saved = self.history[0]

        self.refine_timer = QTimer(self, singleShot=True, interval=200)
        self.refine_timer.timeout.connect(self.request_refine)
        self.commit_timer = QTimer(self, singleShot=True, interval=600)
        self.commit_timer.timeout.connect(self.commit)
        self.play_timer = QTimer(self, interval=33)
        self.play_timer.timeout.connect(self._play_tick)

        if self.path.keyframes:
            self.set_time(0.0)
        self.set_mode("movie" if args.path else "view")
        if self.path.dumps:
            self.request_refine()
        else:
            QTimer.singleShot(200, self.add_dumps)

    # ------------------------------------------------------------------ ui

    @staticmethod
    def _set_palette():
        """The dark colours. Before any widget is made: those with a style sheet keep the palette they are made with."""
        pal = QtGui.QPalette()
        for role, col in (
            (QtGui.QPalette.ColorRole.Window, QColor(36, 37, 43)),
            (QtGui.QPalette.ColorRole.WindowText, QColor(220, 220, 225)),
            (QtGui.QPalette.ColorRole.Base, QColor(26, 27, 32)),
            (QtGui.QPalette.ColorRole.AlternateBase, QColor(40, 41, 48)),
            (QtGui.QPalette.ColorRole.Text, QColor(220, 220, 225)),
            (QtGui.QPalette.ColorRole.PlaceholderText, QColor(140, 140, 150)),
            (QtGui.QPalette.ColorRole.Button, QColor(48, 49, 56)),
            (QtGui.QPalette.ColorRole.ButtonText, QColor(220, 220, 225)),
            (QtGui.QPalette.ColorRole.Highlight, QColor(70, 120, 200)),
            (QtGui.QPalette.ColorRole.HighlightedText, QColor(255, 255, 255)),
            (QtGui.QPalette.ColorRole.ToolTipBase, QColor(48, 49, 56)),
            (QtGui.QPalette.ColorRole.ToolTipText, QColor(220, 220, 225)),
        ):
            pal.setColor(role, col)
        QtWidgets.QApplication.instance().setPalette(pal)

    def _build_ui(self):
        self.resize(1600, 980)
        self.world = WorldView(self)
        self.viewfinder = Viewfinder(self)
        self.tools = ViewTools(self, self)
        self.key_button, self.delete_button, _ = self.tools.add_tools(
            ("◆ Key", "key the camera at the playhead (K); lit: the playhead is on a key, which every edit changes", self.key_current),
            ("Delete key", "delete the key at the playhead (Del)", lambda: self.delete_key(self.key_index())),
            ("Orbit…", "insert an orbit from this camera", self.insert_orbit),
        )
        self.key_button.setCheckable(True)
        self.time_bar = TimeBar(self)
        self.timeline = self.time_bar.timeline
        self.panel = MoviePanel(self)
        self.views = InsetViews(("Camera view", self.viewfinder), ("World view", self.world), "movie/inset")
        self.movie_page = QtWidgets.QWidget()
        self.side = build_frame(self.movie_page, self.tools, self.views, self.time_bar, self.panel, "movie")
        self.viewmode = ViewMode(self)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.viewmode)
        self.stack.addWidget(self.movie_page)
        self.setCentralWidget(self.stack)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.show_status_bar()
        self.statusBar().messageChanged.connect(lambda _: (self.viewmode.canvas.update(), self.viewfinder.update()))

        menu = self.menuBar()
        fm = menu.addMenu("&File")
        mm = menu.addMenu("&Mode")
        nm = self.nav_menu = menu.addMenu("&Navigate")
        em = menu.addMenu("&Edit")
        rm = menu.addMenu("&Render")
        self.movie_menus = (em, rm)
        vm = menu.addMenu("&View")
        self.mode_actions = {}
        group = QtGui.QActionGroup(self)
        for mode, text, key in (("view", "View / navigate", "Ctrl+1"), ("movie", "Movie editor", "Ctrl+2")):
            a = QtGui.QAction(text, self, checkable=True)
            a.setShortcut(QtGui.QKeySequence(key))
            a.triggered.connect(lambda _=False, m=mode: self.set_mode(m))
            group.addAction(a)
            mm.addAction(a)
            self.mode_actions[mode] = a
        self.viewmode.build_menu(nm)
        a = self.fps_action = QtGui.QAction("Show frame rate (view mode)", self, checkable=True)
        a.setChecked(self.settings.value("show_fps", False, type=bool))  # off by default
        a.toggled.connect(self.set_show_fps)
        vm.addAction(a)
        self.viewmode.canvas.set_show_fps(a.isChecked())
        self.build_units_menu(menu.addMenu("&Units"))
        kb = vm.addMenu("Keyboard layout")
        group = QtGui.QActionGroup(self)
        for name in KEYMAPS:
            a = QtGui.QAction(name.upper(), self, checkable=True)
            a.setChecked(name == self.keyboard)
            a.triggered.connect(lambda _=False, n=name: self.set_keyboard(n))
            group.addAction(a)
            kb.addAction(a)

        self.movie_actions = []  # enabled in the movie editor only

        def act(menu_, text, fn, shortcut=None, movie=True):
            a = QtGui.QAction(text, self)
            a.triggered.connect(fn)
            if shortcut:
                a.setShortcut(QtGui.QKeySequence(shortcut))
            menu_.addAction(a)
            if movie:
                self.movie_actions.append(a)
            return a

        act(fm, "New path", self.new_path)
        act(fm, "Open path…", self.open_path, "Ctrl+O", movie=False)
        save = [act(fm, "Save path", self.save_path, "Ctrl+S")]
        act(fm, "Save path as…", self.save_path_as, "Ctrl+Shift+S")
        fm.addSeparator()
        act(fm, "Set simulation dumps…", self.add_dumps, movie=False)
        act(fm, "Set simulation dumps from a folder…", self.add_dump_folder, movie=False)
        fm.addSeparator()
        act(fm, "Quit", self.close, "Ctrl+Q", movie=False)
        act(em, "Undo", self.undo, "Ctrl+Z")
        act(em, "Redo", self.redo, "Ctrl+Shift+Z")
        em.addSeparator()
        act(em, "Key camera at playhead", self.key_current, "K")
        act(em, "Delete key at playhead", lambda: self.delete_key(self.key_index()), "Del")
        act(em, "Insert orbit…", self.insert_orbit)
        act(em, "Segment duration at playhead…", lambda: self.ask_segment_duration(self.path.segment_at(self.t)), "Ctrl+T")
        act(em, "Reset live camera to path", self.reset_live, "Esc")
        act(rm, "Render preview now", self.request_refine, "Ctrl+R")
        save.append(act(rm, "Export current frame (full res)…", self.export_frame, "Ctrl+E"))
        save.append(act(rm, "Render movie…", self.render_movie))
        self.tools.save.menu().addActions(save)
        act(rm, "Stop movie render", self.stop_movie)

        self.movie_shortcuts = []
        for key, fn in (
            ("Space", self.toggle_play),
            ("Shift+Space", self.play_to_next_key),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("PgUp", self.prev_key),
            ("PgDown", self.next_key),
            ("Home", lambda: self.set_time(0)),
            ("End", lambda: self.set_time(self.path.duration)),
        ):
            s = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            s.activated.connect(fn)
            self.movie_shortcuts.append(s)

    def set_mode(self, mode):
        """Show the view / navigate mode ("view") or the movie editor ("movie")."""
        if mode == self.mode:
            return
        if self.mode == "view":
            self.viewmode.deactivate()
        elif self.mode == "movie" and self.playing:
            self.toggle_play()
        self.mode = mode
        movie = mode == "movie"
        self.mode_actions[mode].setChecked(True)
        fixed, free = QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Ignored
        for page, shown in ((self.movie_page, movie), (self.viewmode, not movie)):
            policy = fixed if shown else free  # the smallest window is that of the mode shown, not of both
            page.setSizePolicy(policy, policy)
        self.stack.setCurrentWidget(self.movie_page if movie else self.viewmode)
        for a in self.movie_actions:
            a.setEnabled(movie)
        for s in self.movie_shortcuts:
            s.setEnabled(movie)
        for m in self.movie_menus:
            m.menuAction().setVisible(movie)
        self.viewmode.set_enabled(not movie)
        self.nav_menu.menuAction().setVisible(not movie)
        if movie:
            self.refresh_all()
            self.viewfinder.setFocus()
            self.request_refine()
        else:
            self.viewmode.activate()

    def show_status_bar(self):
        """The status bar, only while a movie renders (its progress); else its messages are written on the view (Viewfinder)."""
        self.statusBar().setVisible(not self.progress.isHidden())

    def refresh_all(self):
        self.update_proxy()
        self.tools.set_state(self.live)
        on_key = self.key_index() is not None
        self.key_button.setChecked(on_key)
        self.delete_button.setEnabled(on_key)
        self.panel.refresh()
        self.world.update()
        self.viewfinder.update()
        self.timeline.update()
        name = os.path.basename(self.path_file) if self.path_file else "untitled"
        mod = "*" if self.history[self.hpos] != self.saved else ""
        self.setWindowTitle(f"plouf — {name}{mod}")

    # ------------------------------------------------------------------ state

    @property
    def look(self):
        """The movie's look (LiveCamera)."""
        return self.path.look

    def aspect(self):
        return self.path.resolution[0] / self.path.resolution[1]

    def preview_size(self, cap=None):
        w = self.preview_width if cap is None else min(self.preview_width, cap)
        return w, max(1, int(round(w / self.aspect())))

    def key_index(self):
        return self.path.key_at(self.t)

    def set_time(self, t):
        self.t = float(np.clip(t, 0, self.path.duration))
        st = self.path.evaluate(self.t)
        if st is not None:
            self.live = st
        self.live_dirty = False
        self.refine_timer.start()
        self.refresh_all()

    def step(self, n):
        self.set_time(self.path.snap(self.t) + n / self.path.fps)

    def prev_key(self):
        ts = [k.t for k in self.path.keyframes if k.t < self.t - 1e-6]
        if ts:
            self.set_time(ts[-1])

    def next_key(self):
        ts = [k.t for k in self.path.keyframes if k.t > self.t + 1e-6]
        if ts:
            self.set_time(ts[0])

    def live_changed(self):
        """The live camera was edited (viewfinder, world view handle, tools, panel)."""
        i = self.key_index()
        if i is not None:
            self.path.keyframes[i].state = self.live.copy()
            self.path.invalidate()
            self.live_dirty = False
        else:
            self.live_dirty = True
        self.refine_timer.start()
        self.refresh_all()

    def path_edited(self):
        """Keyframes or path settings changed elsewhere than on the live camera."""
        if not self.live_dirty:
            st = self.path.evaluate(self.t)
            if st is not None:
                self.live = st
        self.t = min(self.t, self.path.duration)
        self.refine_timer.start()
        self.refresh_all()

    def set_show_fps(self, on):
        """Frame rate of the view mode's view in its HUD (new images shown per second, proxy draw time)."""
        self.settings.setValue("show_fps", bool(on))
        self.viewmode.canvas.set_show_fps(on)

    def set_keyboard(self, name):
        self.keyboard = name
        self.settings.setValue("keyboard", name)
        self.statusBar().showMessage(f"keyboard layout: {name.upper()} ({keymap_hint(name)})", 4000)
        self.viewmode.update_shortcuts()
        self.viewfinder.update()
        self.viewmode.canvas.update()

    # ------------------------------------------------------------------ sinks: tracks, selection, follow

    def ensure_tracks(self):
        """Give the path the sink trajectories of its dumps (read in the background once), and those of its particles and groups."""
        self.ensure_units()
        self._attach_targets()
        dumps = tuple(self.path.dumps)
        if not dumps:
            self.path.set_tracks(None)
            self.tracks_status = "no simulation dumps"
            return
        if dumps == self.tracks_dumps:
            self.path.set_tracks(self.tracks)
            self.ensure_targets()
            return
        if self._tracks_job is not None and self._tracks_job.dumps == dumps:
            return
        self.tracks = None
        self.tracks_dumps = None
        self.path.set_tracks(None)
        self._drop_target_tracks()
        self.tracks_status = "reading sink trajectories…"
        job = TracksBuilder(dumps, self.dump_format())
        job.progress.connect(self._tracks_progress)
        job.done.connect(self._tracks_done)
        self._tracks_job = job
        job.start()

    def _tracks_progress(self, i, n):
        self.tracks_status = f"reading sink trajectories {i}/{n}…"
        self.statusBar().showMessage(self.tracks_status, 2000)
        self.panel.tracking.refresh()

    def _tracks_done(self, dumps, tr):
        job, self._tracks_job = self._tracks_job, None
        if job is not None:
            job.wait()
        if isinstance(tr, Exception):
            self.tracks_status = f"cannot read sinks: {tr}"
            self.statusBar().showMessage(self.tracks_status, 10000)
            self.panel.tracking.refresh()
            return
        self.tracks, self.tracks_dumps = tr, dumps
        if tuple(self.path.dumps) == dumps:
            self.path.set_tracks(tr)
            self.render_client.send_tracks(cache_path(list(dumps), self.dump_format()))
            self.statusBar().showMessage(f"sink trajectories: {tr.nsink} sinks in {tr.ndump} dumps", 5000)
            self.ensure_targets()
            self.path_edited()
            self.viewmode.panel.refresh()  # now it is known if there are sinks
        else:
            self.ensure_tracks()

    # -- particles and groups (path/track/)

    def track_methods(self, look=None):
        """
        The tracking methods offered: those of the kind of the layer clicks pick in (pick_layer), and sinks if
        there are and the look (default the movie's) draws them (sinks not drawn are not picked).
        """
        look = self.path.look if look is None else look
        kinds = [k for name, k in self.dump_layers() if name == self.pick_layer(look)]
        if self.has_sinks() and look.get("show_sinks", True):
            kinds.append("points")
        return methods_for(kinds)

    def pick_layer(self, look=None):
        """
        The layer (as the looks name it) where clicks pick particles and groups: the main one, or if it has none (cells) the
        uppermost of those drawn that has; None: no such layer.
        """
        drawn = [name for name, _ in layer_looks(self.path.look if look is None else look)]
        followable = self.followable_layers()
        return next((name for name in (MAIN_LAYER, *reversed(drawn)) if name in followable), None)

    def followable_layers(self):
        """The layers (as the looks name them) whose elements a camera can follow."""
        return [name for name, kind in self.dump_layers() if methods_for([kind])]

    def pick_method(self, look=None):
        """The method clicks pick with in a mode of this look: the one chosen, if offered there, else the first offered."""
        methods = self.track_methods(look)
        return self.track_method if self.track_method in methods else (methods[0] if methods else None)

    def tracking_changed(self):
        """The method or the group radius changed (TrackingPanel)."""
        self.panel.tracking.refresh()
        self.viewmode.panel.tracking.refresh()

    def _attach_targets(self):
        """A path just made / loaded / restored: it knows every particle and group picked, and their tracks read."""
        self.targets.update(self.path.targets)
        self.path.targets = dict(self.targets)
        self.path.target_tracks = dict(self.target_tracks) if tuple(self.path.dumps) == self.tracks_dumps else {}
        self.path.invalidate()

    def _drop_target_tracks(self):
        for job in self._target_jobs.values():
            job.cancel()
            self._target_jobs_dropped.append(job)
        self._target_jobs.clear()
        self.target_tracks.clear()
        self.target_status.clear()
        self.path.target_tracks = {}
        self.path.invalidate()

    def ensure_targets(self):
        """
        Read the tracks of the particles and groups in use (followed by the keys or a camera,
        or selected), and stop reading the others' (a click on the gas after another).
        """
        used = set(self.path.used_targets()) | {self.selected, self.live.follow, self.viewmode.live.follow, self.viewmode.selected}
        for key, job in list(self._target_jobs.items()):
            if key not in used:
                job.cancel()
                self._target_jobs_dropped.append(job)
                del self._target_jobs[key]
                self.target_status.pop(key, None)
        if self.tracks_dumps != tuple(self.path.dumps):
            return
        for key in used:
            if isinstance(key, str):
                self.ensure_target(key)

    def ensure_target(self, key):
        if key in self.target_tracks or key in self._target_jobs or key not in self.targets or not self.path.dumps:
            return
        if self.target_status.get(key, "").startswith("cannot"):
            return
        self.target_status[key] = "reading its track…"
        job = TargetBuilder(self.path.dumps, key, self.targets[key], self.dump_format())
        job.progress.connect(self._target_progress)
        job.done.connect(self._target_done)
        self._target_jobs[key] = job
        job.start()

    def _target_progress(self, key, i, n):
        if key in self._target_jobs:
            self.target_status[key] = f"reading its track {i}/{n}…"
            self.panel.tracking.refresh()
            self.viewmode.panel.tracking.refresh()

    def _target_done(self, dumps, key, tr):
        for job in [j for j in self._target_jobs_dropped if j.dumps == dumps and j.key == key]:
            job.wait()
            self._target_jobs_dropped.remove(job)
        job = self._target_jobs.get(key)
        if job is not None and job.dumps == dumps:
            del self._target_jobs[key]
            job.wait()
        if tr is None or dumps != tuple(self.path.dumps):
            return  # cancelled, or other dumps since
        if isinstance(tr, Exception):
            self.target_status[key] = f"cannot follow: {tr}"
            self.statusBar().showMessage(f"{target_method(key)}: {tr}", 8000)
        else:
            self.target_status.pop(key, None)
            self.target_tracks[key] = tr
            self.path.set_target_track(key, tr)
            self.statusBar().showMessage(f"{target_method(key)} track read: {tr.describe(self.live.dump)}", 5000)
        self.path_edited()
        self.viewmode.refresh()

    def main_layer(self):
        """The dumps' name of their main layer, that of the instant views' sample, where particles and groups are picked."""
        lay = self._layer_obj(MAIN_LAYER)
        return MAIN_LAYER if lay is None else lay.name

    def dump_layers(self):
        """
        [(name, kind)] of the layers plouf can draw that the first and the last dump have
        (only their structure is read, cached): the rows of the layer panels, named as in
        the looks (the main one MAIN_LAYER, whatever it is: layer_titles).
        """
        dumps = list(self.path.dumps)
        ends = list(dict.fromkeys(dumps[:1] + dumps[-1:]))
        fmt = self.dump_format() if dumps else None
        key = (tuple(ends), fmt)
        if self._layers[0] != key:
            found, objs, code, sinks = {}, {}, None, not dumps
            if fmt is not None:
                kinds = drawable_kinds()
                try:
                    reader = get_reader(fmt)
                    for d in ends:
                        dump = reader.open(d)
                        code = code or {k: dump.units[k] for k in ("udist", "umass", "utime")}
                        sinks = sinks or (dump.sinks is not None and dump.sinks.n > 0)
                        for layer in dump.layers.values():
                            if layer.kind in kinds:
                                name = dump.look_name(layer)
                                found.setdefault(name, layer.kind)
                                objs.setdefault(name, layer)  # its structure: fields, dimensions
                except (OSError, ValueError) as e:
                    self.statusBar().showMessage(f"layers: {e}", 10000)
            self._layers = (key, list(found.items()) or [(MAIN_LAYER, "sph")], objs, code, sinks)
        return self._layers[1]

    def has_sinks(self):
        """
        True if some dump has sinks (the sinks' section and tracking method are offered), even formed
        midway; until the trajectories are read, if the first or the last dump has. True without dumps.
        """
        if self.tracks is not None and self.tracks_dumps == tuple(self.path.dumps):
            return self.tracks.nsink > 0
        self.dump_layers()
        return self._layers[4]

    def code_units(self):
        """cgs values of the dumps' code units ({"udist", "umass", "utime"}), None without dumps."""
        self.dump_layers()
        return self._layers[3]

    def _layer_obj(self, name):
        """The data.model.Layer of a row of dump_layers (None: no dumps)."""
        self.dump_layers()
        return self._layers[2].get(name)

    def layer_titles(self):
        """{name of a row of dump_layers: its name in the dumps}."""
        self.dump_layers()
        return {name: lay.name for name, lay in self._layers[2].items()}

    def dump_quantities(self):
        """{layer name: [(quantity, its display unit)]}: what each layer of dump_layers can be drawn as, beside its column (data/quantities.py)."""
        self.dump_layers()
        code = self.code_units()
        return {n: [(q, quantity_display(lay, q, self.units, code)[0]) for q in layer_quantities(lay)] for n, lay in self._layers[2].items()}

    def layer_display(self, name, quantity=None, slice=False):
        """(unit label, cgs value of the display unit) of what a layer is drawn as (data/quantities.py display)."""
        self.dump_layers()
        lay, code = self._layer_obj(name), self.code_units() or DEFAULT_CODE_UNITS
        if lay is None:
            dims = DENSITY_DIMS if slice else COLUMN_DIMS
            return (unit_label(self.units, dims), unit_cgs(self.units, dims, code)) if quantity is None else ("", 1.0)
        return quantity_display(lay, quantity, self.units, code, slice)

    # ------------------------------------------------------------------ display units (data/units.py)

    @property
    def units(self):
        """The display units, the path's (shared by both modes): only for showing numbers."""
        return normalize_units(self.path.look.get("units"))

    def dump_time(self, i):
        """Dump i's time [code units], None if not known yet."""
        tr, m = self.path.tracks, self.meta
        if tr is not None and i < tr.ndump:
            return tr.time[i]
        return m["time"] if m and m["path"] == self.path.dumps[i] else None

    def dump_units(self, i):
        """Dump i's code units (code_units: the first dump's, the same for all but in cosmological runs)."""
        tr = self.path.tracks
        return tr.code_units(i) if tr is not None and i is not None and i < tr.ndump and tr.units else self.code_units()

    def dump_time_text(self, i, digits=2):
        """ "t = 5.24 Myr": dump i's time in the display units, None if not known yet."""
        t, code = self.dump_time(i), self.dump_units(i)
        return None if t is None or code is None else time_label(t, code, self.units, digits)

    def legend(self, state, look=None):
        """What the overlays write on the instant views of a camera (as FrameRenderer.render's); look: the mode's (default the movie's)."""
        i = self.path.dump_index(state)
        names = [n for n, _ in self.dump_layers()]
        return make_legend(state, look or self.path.look, self.dump_units(i), None if i is None else self.dump_time(i), self.layer_display, names)

    def length_text(self, x, digits=4):
        """ "1.52 pc": a length in code units in the display length unit."""
        code = self.code_units()
        if code is None:
            return f"{x:.{digits}g}"
        u = self.units
        return f"{x * code['udist'] / unit_cgs(u, (1, 0, 0), code):.{digits}g} {unit_label(u, (1, 0, 0))}"

    def length_factors(self):
        """(display length unit, its value per pc, per code length): lengths kept in pc or code units shown in it."""
        code = self.code_units() or DEFAULT_CODE_UNITS
        u = self.units
        unit = unit_cgs(u, (1, 0, 0), code)
        return unit_label(u, (1, 0, 0)), PC_CM / unit, code["udist"] / unit

    def ensure_units(self):
        """A path without units (new): those detected from its dumps; an old one's quantity ranges converted to cgs."""
        code = self.code_units()
        if self.path.look.get("units") is None and code is not None:
            self.path.look["units"] = detect_units(code)
        if self.path.legacy_quantities and self._layers[2]:
            migrate_quantity_ranges(self.path, lambda n, q: (lambda lay: None if lay is None else dims_of(lay, q))(self._layer_obj(n)))
        self.viewmode.look["units"] = dict(self.units)
        self.update_units_menu()

    def set_units(self, **choice):
        """Show numbers in other units (length=..., mass=..., ...; preset=name, "auto": detected): nothing computed changes."""
        preset = choice.pop("preset", None)
        if preset == "auto":
            u = detect_units(self.code_units())
        elif preset is not None:
            u = dict(UNIT_PRESETS[preset])
        else:
            u = {**self.units, **choice}
        self.path.look["units"] = normalize_units(u)
        self.viewmode.look["units"] = dict(self.path.look["units"])
        self.path.invalidate()
        self.path_edited()
        self.commit()
        self.update_units_menu()
        self.viewmode.refresh()
        self.statusBar().showMessage(f"units: {describe_units(self.units)}", 4000)

    def build_units_menu(self, um):
        """Units: a submenu per kind of unit (the common choices, and code: the dumps'), and presets."""
        self.unit_actions = {}
        titles = {"length": "Length", "mass": "Mass", "time": "Time", "velocity": "Velocity", "density": "Density", "column": "Column density"}
        for kind, title in titles.items():
            sub = um.addMenu(title)
            group = QtGui.QActionGroup(self)
            for name in [*UNIT_CHOICES[kind], "code"]:
                a = QtGui.QAction(name, self, checkable=True)
                a.triggered.connect(lambda _=False, k=kind, n=name: self.set_units(**{k: n}))
                group.addAction(a)
                sub.addAction(a)
                self.unit_actions[(kind, name)] = a
        um.addSeparator()
        pm = um.addMenu("Presets")
        a = QtGui.QAction("Auto (from the dumps' code units)", self)
        a.triggered.connect(lambda: self.set_units(preset="auto"))
        pm.addAction(a)
        for name, p in UNIT_PRESETS.items():
            a = QtGui.QAction(f"{name}: {describe_units(p)}", self)
            a.triggered.connect(lambda _=False, n=name: self.set_units(preset=n))
            pm.addAction(a)
        self.update_units_menu()

    def update_units_menu(self):
        u = self.units
        for (kind, name), a in getattr(self, "unit_actions", {}).items():
            a.setChecked(u[kind] == name)

    # ------------------------------------------------------------------ proxy samples (instant views)

    def dump_format(self):
        """
        The dumps' format: the path's (or --format), else detected from the first dump
        (cached; None with a status message if no reader knows it).
        """
        if self.path.format or not self.path.dumps:
            return resolve_format(self.path.format, ())
        first = self.path.dumps[0]
        if self._format[0] != first:
            try:
                self._format = (first, resolve_format(None, [first]))
            except (ValueError, OSError) as e:
                self._format = (first, None)
                self.statusBar().showMessage(str(e), 10000)
        return self._format[1]

    def ensure_proxy(self):
        """Proxy cache of the previews of the dumps (data/previews/), read with the fast reader of their format."""
        fmt = self.dump_format()
        if self.proxy is not None and self.proxy.fmt == fmt:
            return
        if self.proxy is not None:
            self.proxy.close()
        try:
            if fmt is None:  # dumps of no known format (dump_format said so)
                raise ValueError("unknown dump format")
            get_reader(fmt)
        except ValueError as e:
            self.proxy = None
            self.statusBar().showMessage(f"{e}: proxy views from shamrock only", 10000)
            return
        budget = getattr(self.args, "proxy_cache", 1024)
        self.proxy = ProxyCache(fmt, self.args.sample, budget, on_ready=self._proxy_bridge.ready.emit, processes=True)
        self.proxy_path = None
        self._prefetch_key = None

    def proxy_layers(self):
        """
        ([names], {name: quantity}): the layers other than the gas the shown mode draws, whose
        previews are read too (instant views), and the quantities the drawn layers are drawn as.
        """
        look = self.viewmode.look if self.mode == "view" else self.path.look
        main = self.main_layer()
        names = {n for n, _ in self.dump_layers()}
        shown = [(n, o) for n, o in layer_looks(look) if n in names]
        quantities = {(main if n == MAIN_LAYER else n): o["quantity"] for n, o in shown if o["quantity"] is not None}
        return [n for n, _ in shown if n != MAIN_LAYER], quantities

    def update_proxy(self):
        """Show the cached sample of the current dump, and plan the prefetching."""
        if self.proxy is not None and self.proxy.set_layers(*self.proxy_layers()):
            self.proxy_path = self.viewmode.proxy_path = None  # their samples again, with those layers
        if self.mode == "view":
            return self.viewmode.update_proxy()
        if self.proxy is None or not self.path.dumps:
            return
        cur = self.path.dump_path(self.live)
        if cur != self.proxy_path:
            e = self.proxy.get(cur)
            if e is not None and e["type"] == "points":
                self._use_sample(e, cur)
        self._prefetch()

    def _prefetch(self):
        """Dumps to read: the current one, then the ones the movie visits nearest in time (ahead first)."""
        di = self.path.dump_index(self.live)
        key = (di, int(round(self.t * self.path.fps)), self.playing, tuple((k.t, k.state.dump) for k in self.path.keyframes), len(self.path.dumps))
        if key == self._prefetch_key:
            return
        self._prefetch_key = key
        n = len(self.path.dumps)
        order = [di] + [i for d in range(1, 4) for i in (di + d, di - d) if 0 <= i < n]  # scrubbing the dump
        fd = self.path.frame_dumps()
        if len(fd):
            dt = np.arange(len(fd)) / self.path.fps - self.t
            urgency = np.where(dt >= 0, dt, -3 * dt)  # what comes next first
            order += fd[np.argsort(urgency, kind="stable")].tolist()
        self.proxy.want([self.path.dumps[i] for i in order])

    def _use_sample(self, e, path):
        """A preview (type "points") of the dump at path: the gas sample, and those of the other layers drawn."""
        first = self.sample is None
        self.sample, self.weight, self.proxy_path, self.sample_size = e["pos"], e["weight"], path, e["size"]
        self.sample_values, self.layer_samples = sample_entries(e)
        self.sample_id += 1
        if self._fit_default or self._fit_quantity:
            self._fit_defaults()
        if first:
            self.world.frame_all()
            if not self.path.keyframes:
                c, R = mass_sphere(self.sample, self.weight, 0.9)
                self.live = CamState(pos=c + np.array([0, -2.6, 0.9]) * R, target=c, up=[0, 0, 1])
                nx, ny = self.preview_size(cap=320)  # and its colour range, whatever the simulation's units (as the view mode)
                refit_ranges(self, self.path.look, self.live, nx, ny)
                self.live_dirty = True
                self.refine_timer.start()
                self.refresh_all()

    def on_proxy_ready(self, path, err):
        if err:
            self.statusBar().showMessage(f"proxy: cannot read {os.path.basename(path)}: {err}", 10000)
            return
        if self.mode == "view":
            self.viewmode.on_proxy_ready(path, err)
        elif path == self.path.dump_path(self.live) and path != self.proxy_path:
            e = self.proxy.get(path)
            if e is not None and e["type"] == "points":
                self._use_sample(e, path)
                self.world.update()
                self.viewfinder.update()
        self.timeline.update()

    def proxy_status(self):
        """HUD text: is the shown gas the current dump's?"""
        if self.proxy is None or not self.path.dumps:
            return ""
        cur = self.path.dump_path(self.live)
        if cur == self.proxy_path:
            return ""
        return f"gas of {os.path.basename(self.proxy_path) if self.proxy_path else '—'}, reading {os.path.basename(cur)}…"

    def display_sinks(self, dump=None, look=None):
        """
        Sinks to draw (stars, cores / markers: split_sinks) at a (fractional) dump, default
        the live camera's, with a look's sink mode, default the movie's, for the instant views.
        """
        look = self.path.look if look is None else look
        tr = self.path.tracks
        if tr is None:
            if self.sinks is None:
                return None
            return split_sinks(**self.sinks, pc_per_unit=self.pc_per_unit(), look=look)
        d = round(float(self.live.dump if dump is None else dump), 6)
        key = (id(tr), d, look.get("sinks"), look.get("star_max_racc_pc"), look.get("show_sinks", True))
        if self._sink_cache[0] == key:
            return self._sink_cache[1]
        sk = tr.sinks_at(d, look)
        self._sink_cache = (key, sk)
        return sk

    def disc_radius_hint(self, look):
        """Panel text of the disc radius 0: the median accretion radius of the sinks drawn as discs."""
        if self.sinks is None:
            return "physical (r_acc)"
        racc = split_sinks(**self.sinks, pc_per_unit=self.pc_per_unit(), look=look)["core_racc"]
        if not len(racc):
            return "physical (r_acc)"
        return f"physical ({self.length_text(float(np.median(racc)), 3)})"

    def group_radius(self, state):
        """Radius [pc] of the next group picked: the one typed, else GROUP_RADIUS_FRAC of the distance to the target of the camera state (whatever the simulation's scale)."""
        if self.group_radius_pc is not None:
            return self.group_radius_pc
        return float(GROUP_RADIUS_FRAC * state.distance * self.pc_per_unit())

    def pc_per_unit(self):
        tr = self.path.tracks
        if tr is not None:
            return tr.pc_per_unit
        return self.meta["pc_per_unit"] if self.meta else 1.0

    def sink_points(self, dump):
        """(ids, positions) of the sinks alive at this (fractional) dump."""
        tr = self.path.tracks
        if tr is not None:
            ids = np.flatnonzero(tr.alive[int(np.clip(round(dump), 0, tr.ndump - 1))])
            return ids, tr.positions_at(ids, dump)
        if self.sinks is not None:
            return self.sinks["id"], self.sinks["pos"]
        return np.zeros(0, int), np.zeros((0, 3))

    def pick_sink(self, state, w, h, x, y, radius=8.0, look=None):
        """Sink drawn under the screen point (x, y) of a view of the camera state, or None (also when the look does not draw them)."""
        if not (self.path.look if look is None else look).get("show_sinks", True):
            return None
        ids, pts = self.sink_points(state.dump)
        if not len(ids):
            return None
        sx, sy, z = project(state, pts, w, h)
        d = np.hypot(sx - x, sy - y)
        d[z <= ZNEAR] = np.inf
        i = int(np.argmin(d))
        return int(ids[i]) if d[i] <= radius else None

    def pick_target(self, state, w, h, x, y, owner=None, look=None):
        """
        What a click at (x, y) of a view of the camera state picks: the sink drawn there,
        else, with the particle or group method, the matter the ray crosses (pick_layer's, in the samples
        of owner, the mode; default the movie editor): its particle nearest
        the middle of it, or the particles within group_radius of that; else None. look: the
        mode's (default the movie's): sinks it does not draw are not picked.
        """
        sink = self.pick_sink(state, w, h, x, y, look=look)
        method = self.pick_method(look)
        if sink is not None or method not in ("particle", "group"):
            return sink
        owner, layer = owner or self, self.pick_layer(look)
        s = {"pos": owner.sample, "weight": owner.weight} if layer == MAIN_LAYER else owner.layer_samples.get(layer)
        if s is None or s["pos"] is None or owner.proxy_path not in self.path.dumps:
            return None
        pos, weight, dump = s["pos"], s["weight"], self.path.dumps.index(owner.proxy_path)
        if method == "group":
            r = self.group_radius(state) / self.pc_per_unit()
        else:  # PICK_PIXELS around the ray at the distance of the camera's target
            r = 2 * state.distance * np.tan(np.radians(state.fov) / 2) * PICK_PIXELS / h
        start = -np.inf if state.ortho else 0.0  # orthographic: nothing is behind the camera
        c = pick_center(pos, weight, *ray(state, x, y, w, h), r, start=start)
        if c is None:
            return None
        t = make_target(method, self.main_layer() if layer == MAIN_LAYER else layer, dump, c, self.group_radius(state))
        key = target_key(t)
        self.targets[key] = t
        self.path.targets[key] = t
        return key

    def sink_position(self, sink, dump=None):
        if sink is None:
            return None
        tr = self.path.tracks
        if tr is not None:
            return tr.position(sink, self.live.dump if dump is None else dump)
        if self.sinks is not None:
            hit = np.flatnonzero(self.sinks["id"] == sink)
            if len(hit):
                return self.sinks["pos"][hit[0]]
        return None

    def target_position(self, target, dump=None):
        """Where a target is at a (fractional) dump, default the live camera's (None: unknown)."""
        if not isinstance(target, str):
            return self.sink_position(target, dump)
        dump = self.live.dump if dump is None else dump
        a = self.path.anchor(target, dump)
        g = self.targets.get(target)
        if a is None and g is not None and abs(dump - g["dump"]) < 0.5:  # its track not read yet: where it was picked
            return np.asarray(g["center"], dtype=float)
        return a

    def sink_label(self, sink, dump=None, look=None):
        tr = self.path.tracks
        if tr is not None and tr.has(sink):
            return tr.describe(sink, self.live.dump if dump is None else dump, self.path.look if look is None else look)
        return f"sink #{sink}"

    def target_label(self, target, dump=None, look=None):
        if is_sink(target):
            return self.sink_label(target, dump, look)
        g = self.targets.get(target, {})
        method = target_method(target)
        tr = self.target_tracks.get(target)
        if tr is not None:
            return f"{method} · " + tr.describe(self.live.dump if dump is None else dump)
        what = f"{g.get('layer', '?')} particle" if method == "particle" else f"group · {g.get('layer', '?')} within {g.get('radius_pc', 0):.3g} pc"
        st = self.target_status.get(target)
        return f"{what} ({st})" if st else what

    def select_target(self, target):
        self.selected = target
        self.ensure_targets()
        if target is not None:
            self.statusBar().showMessage(f"selected {self.target_label(target)}: Look at / Ride along in the Tracking panel", 5000)
        self.refresh_all()

    def follow(self, mode):
        """Make the live camera look at / ride along the selected target, or stop following."""
        live = self.live
        if mode == "stop":
            live.follow, live.ride = None, False
        else:
            a = self.path.anchor(self.selected, live.dump)
            if a is None:
                return
            offset = live.pos - live.target
            live.follow, live.ride = self.selected, mode == "ride"
            live.target = a.copy()
            if live.ride:
                live.pos = a + offset  # same view offset, now relative to what it follows
        self.live_changed()
        self.commit()

    def reset_live(self):
        self.set_time(self.t)

    def key_current(self):
        self.path.set_key(self.t, self.live)
        self.t = self.path.snap(self.t)
        self.live_dirty = False
        self.commit()
        self.refresh_all()
        self.statusBar().showMessage(f"keyframe set at t = {self.t:.3f} s", 3000)

    def delete_key(self, i):
        if i is None:
            return
        self.path.remove_key(i)
        self.commit()
        self.path_edited()

    def set_segment_duration(self, i, h):
        """Retime the segment from key i to i+1, keeping the motion before and after it (keys after it shift)."""
        self.path.retime_segment(i, h)
        self.commit()
        self.path_edited()
        h = self.path.keyframes[i + 1].t - self.path.keyframes[i].t
        self.statusBar().showMessage(f"keys {i + 1}–{i + 2}: {h:g} s, movie {self.path.duration:g} s", 5000)

    def ask_segment_duration(self, i):
        if i is None:
            self.statusBar().showMessage("the playhead is not between two keyframes", 3000)
            return
        ks = self.path.keyframes
        h, ok = QtWidgets.QInputDialog.getDouble(
            self, "Segment duration",
            f"Duration from key {i + 1} to key {i + 2} (s).\n"
            "The keys after it move with it; the motion before and after is unchanged.",
            ks[i + 1].t - ks[i].t, 1.0 / self.path.fps, 3600.0, 2,
        )  # fmt: skip
        if ok:
            self.set_segment_duration(i, h)

    def auto_clim(self, name="gas"):
        """Fit a layer's colour range (default the gas's) on its sample in view: on the live camera (the key under the playhead)."""
        nx, ny = self.preview_size(cap=320)
        f = fit_clim(self, name, self.live, nx, ny, layer_look(self.path.look, name)["quantity"])
        if f is None:
            self.statusBar().showMessage(f"{name}: no sample in view yet", 3000)
            return
        set_layer_clim(self.live, name, f[1])
        self.live_changed()
        self.commit()

    def set_quantity(self, name, quantity):
        """
        Draw a layer of the movie as one of its quantities (None: its column): its previews
        are read with it, and once there its scale and range are refitted, for every key
        (ranges of another quantity mean nothing for this one).
        """
        layer_look(self.path.look, name)["quantity"] = quantity
        self._fit_quantity.add(name)
        self.path.invalidate()
        self.path_edited()
        self.update_proxy()
        self._fit_defaults()
        self.commit()

    def first_shown(self, name):
        """A layer ticked for the first time: the movie's default Σ range of it fitted when its sample is there."""
        self._fit_default.add(name)
        self._fit_defaults()

    def _fit_defaults(self):
        """Layers just ticked (_fit_default) or given another quantity (_fit_quantity): their ranges fitted once their samples are there."""
        for name in list(self._fit_default | self._fit_quantity):
            nx, ny = self.preview_size(cap=320)
            opts = layer_look(self.path.look, name)
            f = fit_clim(self, name, self.live, nx, ny, opts["quantity"])
            if f is None:
                continue
            set_scale(opts, f[0])
            c = f[1]
            if name != "gas":
                opts["clim"] = list(c)  # for every key that does not set its own
            if name in self._fit_quantity:  # every key's range is of the old quantity: the fitted one
                for st in [kf.state for kf in self.path.keyframes] + [self.live]:
                    if name == "gas":
                        st.clim = c
                    elif "clim" in st.layers.get(name, {}):
                        st.layers[name]["clim"] = c
            self._fit_default.discard(name)
            self._fit_quantity.discard(name)
            self.path.invalidate()
            self.path_edited()
            self.commit()

    # ------------------------------------------------------------------ undo

    def commit(self):
        self.commit_timer.stop()
        snap = self.path.to_dict()
        if snap != self.history[self.hpos]:
            del self.history[self.hpos + 1 :]
            self.history.append(snap)
            self.hpos += 1
            self.refresh_all()

    def commit_soon(self):
        self.commit_timer.start()

    def _restore(self):
        self.path = CameraPath.from_dict(self.history[self.hpos])
        self.ensure_tracks()
        self.ensure_proxy()
        self.live_dirty = False
        self.set_time(self.t)

    def undo(self):
        self.commit()
        if self.hpos > 0:
            self.hpos -= 1
            self._restore()

    def redo(self):
        if self.hpos < len(self.history) - 1:
            self.hpos += 1
            self._restore()

    # ------------------------------------------------------------------ playback

    def play_to_next_key(self):
        """Play from the playhead and stop on the next keyframe."""
        ts = [k.t for k in self.path.keyframes if k.t > self.t + 0.5 / self.path.fps]
        if not ts:
            self.statusBar().showMessage("no keyframe after the playhead", 3000)
            return
        self._play_stop = ts[0]
        if not self.playing:
            self.toggle_play()

    def toggle_play(self):
        if self.playing:
            self._play_stop = None
        self.playing = not self.playing
        self.time_bar.set_playing(self.playing)
        if self.playing:
            if self.t >= self.path.duration - 1e-6:
                self.set_time(0)
            self._play_t0 = time.perf_counter() - self.t
            self.play_timer.start()
        else:
            self.play_timer.stop()
            self.set_time(self.path.snap(self.t))

    def _play_tick(self):
        t = time.perf_counter() - self._play_t0
        stop = getattr(self, "_play_stop", None)
        if stop is not None and t >= stop:  # reached the keyframe: land exactly on it
            self._play_stop = None
            self.playing = False
            self.time_bar.set_playing(False)
            self.play_timer.stop()
            self.set_time(stop)
            return
        if t > self.path.duration:
            t = 0.0
            self._play_t0 = time.perf_counter()
        self.set_time(t)

    # ------------------------------------------------------------------ rendering

    def look_key(self):
        st = self.live
        return (json.dumps(st.to_dict()), json.dumps(self.path.look, sort_keys=True), self.preview_size(), self.path.dump_path(st))

    def live_exposure(self, nx, ny):
        """Star exposure of the live camera: its own, plus the automatic part with auto exposure."""
        if not self.path.look.get("auto_exposure", False) or self.path.tracks is None:
            return self.live.exposure
        if not self.live_dirty and self.path.keyframes:  # on the path: smoothed over time, as in the movie
            st = self.path.evaluate(self.t)
            return star_exposure(self.path, self.t, self.starlight, nx, ny) - st.exposure + self.live.exposure
        sk = self.display_sinks()
        lum, _ = self.starlight.luminosities(sk["star_mass"])
        e = self.starlight.exposure_for(self.live, sk["star_pos"], lum, nx, ny, self.path.tracks.pc_per_unit)
        return self.live.exposure + (e or 0.0)

    def preview_valid(self):
        return self.preview_img is not None and self.preview_key == self.look_key()

    def request_refine(self):
        if self.mode != "movie" or self.playing or not self.path.dumps:
            return
        key = self.look_key()
        if key == self.preview_key or key in self.pending.values():
            return
        nx, ny = self.preview_size()
        rid = self.render_client.request(
            self.live, self.path.dump_path(self.live), nx, ny, self.path.look, exposure=self.live_exposure(nx, ny),
            fmt=self.dump_format(),
        )
        self.pending = {rid: key}
        self.viewfinder.update()

    def on_loaded(self, msg):
        self.sinks = msg["sinks"]
        self.meta = msg["meta"]
        if self.mode == "view":
            self.viewmode.on_loaded(msg)
        cur = self.path.dump_path(self.live)
        if self.mode == "movie" and (self.proxy is None or (self.proxy_path != cur and cur in self.proxy.missing)):
            self._use_sample({"pos": msg["sample"], "weight": msg["weight"], "size": None, "code": msg["meta"].get("units")}, msg["meta"]["path"])  # no fast reader for it
        m = self.meta
        self.statusBar().showMessage(
            f"loaded {os.path.basename(m['path'])}: {m['npart']} {'cells' if m['kind'] == 'amr' else 'particles'}, {len(self.sinks['id'])} sinks, "
            f"{time_label(m['time'], m['units'], self.units)} ({m['load_time']:.1f} s)",
            8000,
        )
        self.refresh_all()

    def on_frame(self, msg):
        key = self.pending.pop(msg["id"], None)
        if key is None:
            return
        self.preview_img = np_to_qimage(msg["rgb"])
        self.preview_info = msg["info"]
        self.preview_key = key
        self.viewfinder.update()
        if key != self.look_key():
            self.refine_timer.start()

    def on_error(self, msg):
        self.pending.pop(msg.get("id"), None)
        print(msg["msg"], file=sys.stderr)
        self.statusBar().showMessage("render error: " + msg["msg"].strip().splitlines()[-1], 15000)

    def export_frame(self):
        if self.path.dumps:
            name = f"frame_{int(round(self.t * self.path.fps)):05d}.png"
            self.export_image("Export frame", name, self, self.path.dump_path(self.live), self.path.look, *self.path.resolution)

    def export_image(self, title, name, owner, dump, look, nx, ny, state=None, figure=None):
        """
        Ask for a file name and have the render process write the view of owner there (a mode:
        its live camera, or state, and its exposure); figure: as a scientific figure with these options (render/figure.py).
        """
        formats = ("png",) if figure is None else FORMATS
        fname, kind = QtWidgets.QFileDialog.getSaveFileName(self, title, name, ";;".join(f"{f.upper()} (*.{f})" for f in formats))
        if not fname:
            return
        ext = os.path.splitext(fname)[1][1:].lower()
        if not ext or (figure is not None and ext not in formats):  # no format in the name: the one chosen in the dialog
            fname += "." + next((f for f in formats if f"*.{f}" in kind), formats[0])
            if os.path.exists(fname):  # the dialog did not ask about this one
                self.statusBar().showMessage(f"not saved: {fname} already exists", 8000)
                return
        self.render_client.request(state or owner.live, dump, nx, ny, look, save=fname, exposure=owner.live_exposure(nx, ny),
                                   fmt=self.dump_format(), figure=figure)  # fmt: skip
        self.statusBar().showMessage(f"rendering {nx}×{ny} image…")

    def on_saved(self, msg):
        self.statusBar().showMessage(f"saved {msg['file']} ({msg['info'].get('total', 0):.1f} s)", 8000)

    # ------------------------------------------------------------------ files

    def new_path(self):
        dumps = self.path.dumps
        self.path = CameraPath(dumps=dumps, look=self.author.new_look())
        self.ensure_tracks()
        self.path_file = None
        self.live_dirty = True
        self.commit()
        self.set_time(0)

    def open_path(self, fname=None):
        if not fname:
            fname, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open camera path", "", "Camera path (*.json)")
        if not fname:
            return
        self.path = CameraPath.load(fname)
        self.ensure_tracks()
        self.ensure_proxy()
        self.path_file = fname
        self.history = [self.path.to_dict()]
        self.hpos = 0
        self.saved = self.history[0]
        self.set_mode("movie")  # camera paths are the movie editor's
        self.set_time(0)

    def save_path(self):
        if not self.path_file:
            return self.save_path_as()
        self.commit()
        self.path.save(self.path_file)
        self.saved = self.history[self.hpos]
        self.refresh_all()
        self.statusBar().showMessage(f"saved {self.path_file}", 4000)
        return True

    def save_path_as(self):
        fname, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save camera path", self.path_file or "campath.json", "Camera path (*.json)")
        if not fname:
            return False
        self.path_file = fname
        return self.save_path()

    def add_dumps(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Select simulation dumps (RAMSES: any file of an output), or a camera path (.json)", os.getcwd()
        )
        if not files:
            return
        paths = [f for f in files if f.lower().endswith(".json")]
        if paths:  # a camera path picked here (e.g. in the dialog shown at startup): open it, it lists its dumps
            if len(files) > 1:
                QtWidgets.QMessageBox.warning(self, "plouf", "Select either simulation dumps or one camera path (.json).")
                return
            self.open_path(paths[0])
            return
        self.set_dumps(sorted({d for f in files for d in find_dumps(os.path.abspath(f))}))

    def add_dump_folder(self):
        """The dumps of a run from its folder (or one dump, for a code that writes it as a folder)."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "The folder of the simulation dumps", os.getcwd())
        if not folder:
            return
        dumps = find_dumps(os.path.abspath(folder))
        if not dumps:
            QtWidgets.QMessageBox.warning(self, "plouf", f"No simulation dump plouf can read in {folder}.")
            return
        self.set_dumps(dumps)

    def set_dumps(self, dumps):
        """Explore these dumps, in this order (time)."""
        self.path.dumps = dumps
        self.ensure_tracks()
        self.ensure_proxy()
        self.commit()
        self.path_edited()
        self.viewmode.dumps_changed()
        self.request_refine()

    # ------------------------------------------------------------------ tools

    def insert_orbit(self):
        cur = self.live.dump
        dlg = OrbitDialog(self, len(self.path.dumps), cur)
        if not dlg.exec():
            return
        axis = {"camera up": None, "world z": [0, 0, 1], "world y": [0, 1, 0], "world x": [1, 0, 0]}[dlg.axis.currentText()]
        t0 = self.path.snap(self.t)
        dur = dlg.duration.value()
        keys = make_orbit(
            self.live,
            t0,
            dur,
            dlg.angle.value(),
            dlg.keys.value() or None,
            axis,
            dlg.radius.value(),
            dlg.dump_end.value() if abs(dlg.dump_end.value() - cur) > 1e-9 else None,
            tracks=self.path,  # every target
        )
        self.path.keyframes = [k for k in self.path.keyframes if not (t0 - 1e-9 <= k.t <= t0 + dur + 1e-9)]
        for k in keys:
            k.t = self.path.snap(k.t)
            self.path.keyframes.append(k)
        self.path.duration = max(self.path.duration, t0 + dur)
        self.path.sort()
        self.live_dirty = False
        self.commit()
        self.set_time(t0)

    def render_movie(self):
        if self.movie_proc is not None:
            QtWidgets.QMessageBox.information(self, "plouf", "A movie render is already running.")
            return
        if not self.path.keyframes:
            QtWidgets.QMessageBox.warning(self, "plouf", "Add at least one keyframe first.")
            return
        if not self.save_path():
            return
        base = os.path.splitext(self.path_file)[0]
        dlg = RenderDialog(self, base + "_frames", self.path.n_frames)
        if not dlg.exec():
            return
        cmd = [
            "-m",
            "plouf.render_movie",
            self.path_file,
            "--out",
            dlg.out.text(),
            "--frames",
            f"{dlg.first.value()}:{dlg.last.value() + 1}",
            "--scale",
            str(dlg.scale.value()),
            "--sycl",
            self.args.sycl,
            "--engine",
            getattr(self.args, "engine", None) or "auto",
        ]
        if dlg.stereo.isChecked():
            cmd += ["--stereo", str(dlg.angle.value())]
        elif dlg.mp4.isChecked():
            cmd += ["--mp4", os.path.join(dlg.out.text(), "movie.mp4")]
        if dlg.skip.isChecked():
            cmd += ["--skip-existing"]
        self.movie_proc = QtCore.QProcess(self)
        self.movie_proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.movie_proc.readyReadStandardOutput.connect(self._movie_output)
        self.movie_proc.finished.connect(self._movie_done)
        env = QtCore.QProcessEnvironment.systemEnvironment()  # the batch renderer imports the plouf package
        env.insert("PYTHONPATH", os.pathsep.join(p for p in (SRC, env.value("PYTHONPATH")) if p))
        self.movie_proc.setProcessEnvironment(env)
        self.progress.setRange(0, dlg.last.value() + 1 - dlg.first.value())
        self.progress.setValue(0)
        self.progress.show()
        self.show_status_bar()
        self.movie_proc.start(sys.executable, cmd)
        self.statusBar().showMessage("movie render started: " + " ".join(cmd), 8000)

    def _movie_output(self):
        data = bytes(self.movie_proc.readAllStandardOutput()).decode(errors="replace")
        for line in data.splitlines():
            if line.startswith("PROGRESS"):
                done, tot = line.split()[1].split("/")
                self.progress.setValue(int(done))
                self.statusBar().showMessage(line[9:], 0)
            elif line.startswith(("ERROR", "Traceback", "DONE", "ffmpeg")):
                print(line)
                self.statusBar().showMessage(line, 15000)

    def _movie_done(self, code, status):
        self.progress.hide()
        self.show_status_bar()
        self.statusBar().showMessage(f"movie render finished (exit code {code})", 15000)
        self.movie_proc = None

    def stop_movie(self):
        if self.movie_proc is not None:
            self.movie_proc.kill()

    def closeEvent(self, ev):
        self.commit()
        if self.proxy is not None:
            self.proxy.close()
        if self.history[self.hpos] != self.saved:
            r = QtWidgets.QMessageBox.question(
                self,
                "plouf",
                "Save the camera path before quitting?",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if r == QtWidgets.QMessageBox.StandardButton.Cancel:
                ev.ignore()
                return
            if r == QtWidgets.QMessageBox.StandardButton.Save and not self.save_path():
                ev.ignore()
                return
        self.render_client.close()
        for job in [*self._target_jobs.values(), *self._target_jobs_dropped]:
            job.cancel()
            job.wait()
        if self.movie_proc is not None:
            self.statusBar().showMessage("movie render keeps running in the background")
            self.movie_proc.finished.disconnect()
            self.movie_proc.setParent(None)
        ev.accept()


def expand_dumps(items):
    """The dumps of the command line: files, globs, folders of dumps."""
    out = []
    for it in items or []:
        for f in sorted(glob.glob(it)) or [it]:
            out += find_dumps(f) or [f]  # (a folder without dumps: the error is about it)
    return [os.path.abspath(f) for f in out]


def main():
    ap = argparse.ArgumentParser(
        prog="plouf", description="plouf: explore simulation dumps (Phantom, RAMSES) and make movies of them"
    )
    ap.add_argument("dumps", nargs="*", help="simulation dumps in time order (globs accepted, e.g. 'esc_00*'), or their folder")
    ap.add_argument("--path", help="camera path JSON to open in the movie editor (created on save if missing)")
    ap.add_argument("--sycl", default="0:0", help="shamrock sycl config (default 0:0)")
    ap.add_argument(
        "--engine", choices=ENGINES, default="auto",
        help="renderer: shamrock, native (plouf's own, no shamrock needed), auto: shamrock if installed",
    )  # fmt: skip
    ap.add_argument("--sample", type=int, default=400_000, help="particles kept for the instant proxy views")
    ap.add_argument(
        "--format", choices=list(READERS), default=None, help="dump format (default: the path's, else detected from the dumps)"
    )
    ap.add_argument(
        "--proxy-cache", type=int, default=1024, help="memory for the proxy samples of the dumps, MB (default 1024)"
    )
    ap.add_argument(
        "--keyboard", choices=list(KEYMAPS), default=None, help="fly keys layout (default: last used, else qwerty)"
    )
    args = ap.parse_args()

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    ed = Editor(args)
    ed.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

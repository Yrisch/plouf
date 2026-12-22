# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
View / navigate mode: explore the dumps with a free camera, no keyframes.

A large view (ViewCanvas, a Viewfinder: same mouse / wheel / fly navigation as in the
movie editor) and a side panel (ViewPanel): dump navigation, camera, display. Keys are
in keymaps.VIEW_KEYS (Space / B next / previous dump, as in splash).

The mode has its own camera, look and selection, independent from the movie editor. It
shares the editor's data: dumps, proxy cache, sink tracks, render process. ViewMode
provides its canvas with the interface Viewfinder expects from the editor (live, aspect,
sample, preview, sinks...).
"""

import json
import math
import os

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor

from ..path.track import is_sink, target_method
from ..path.camera import CamState, normalize
from ..path.campath import layer_look, layer_looks
from ..data.quantities import default_scale
from ..render.proxy import sample_cgs, splat_layer
from .figure import FigureBox
from .inspectors import CameraModes, FrameHeight, LookPanels, OverlaysBox, TrackingPanel, dspin
from .keymaps import keymap_hint, view_shortcuts
from .qtutil import fit_rect, np_to_qimage
from .viewfinder import Viewfinder

RENDER_SCALES = {"25 %": 0.25, "50 %": 0.5, "75 %": 0.75, "100 %": 1.0}  # render size / view size
AXIS_DIRS = {"1": (0, -1, 0), "3": (1, 0, 0), "7": (0, 0, 1)}  # camera side of the target: front, side, top

HELP = (  # (keys, action) rows of the key help (H); "{fly}" is the layout's fly keys
    ("Space / →", "next dump"),
    ("B / ←", "previous dump"),
    ("Shift+Space / Shift+B", "10 dumps forward / back"),
    ("Home / End", "first / last dump"),
    ("P", "play through the dumps (rate in the panel)"),
    ("LMB · Shift+LMB / MMB · RMB", "orbit · pan · look around"),
    ("wheel · Ctrl+wheel · Alt+wheel", "dolly · fov · dolly zoom (orthographic: frame height)"),
    ("+ / -", "zoom in / out"),
    ("1 / 3 / 7", "front / side / top view"),
    ("{fly}", "fly, roll (Shift ×5)"),
    ("O", "recentre on the gas"),
    ("C", "auto colour range"),
    ("click", "select a star / core"),
    ("T / Shift+T", "look at / ride along it through the dumps (T again: stop)"),
    ("Esc", "deselect"),
    ("G", "thirds grid"),
    ("Ctrl+E", "save image"),
    ("Ctrl+Shift+E", "scientific figure: its window on the view (Esc: close)"),
    ("H", "this help"),
)


def sample_entries(e):
    """
    From a preview (type "points"): the extra of the gas sample ({"values", "quantity"} when
    it carries a quantity's), and the samples of the other layers drawn ({name: {"pos",
    "weight", "size", ["values", "quantity"]}}, render/proxy.py splat_layer).
    """
    pick = lambda p: {k: p[k] for k in ("values", "quantity", "value_cgs", "code") if k in p}  # noqa: E731
    return pick(e), {k: {"pos": v["pos"], "weight": v["weight"], "size": v["size"], **pick(v)} for k, v in e.get("layers", {}).items()}


def fit_clim(owner, name, state, nx, ny, quantity=None):
    """
    (scale, range) fitting a layer in the view of state, from owner's samples (the
    Editor's or the ViewMode's: the gas's, or layer_samples), the range in cgs (log10 of
    it on a log scale, data/units.py): its column (on a slice its density) from the 20th
    to the 99.7th percentile of its splat; a quantity, its average along the rays from the
    2nd to the 98th percentile, log10 when it is positive everywhere (data/quantities.py
    default_scale). None without a sample of it (or one that does not carry the quantity yet).
    """
    if name == "gas":
        s = {"pos": owner.sample, "weight": owner.weight, "size": getattr(owner, "sample_size", None), **getattr(owner, "sample_values", {})}
    else:
        s = dict(owner.layer_samples.get(name, {"pos": None}))
    if s["pos"] is None:
        return None
    if not state.slice:
        s["size"] = None  # plain splat: cheap, enough for percentiles
    plane = splat_layer(s, state, nx, ny, quantity=quantity, dtype=np.float64)
    if plane is None:
        return None
    unit = sample_cgs(s, quantity, state.slice)  # the map in code units: the range in cgs
    if quantity is None:
        nz = plane[plane > 0]
        if not nz.size:
            return None
        lo, hi = np.log10(np.percentile(nz, [20, 99.7])) + math.log10(unit)
        return "log", (float(lo), float(hi))
    scale = default_scale(s["values"])
    v = plane[np.isfinite(plane)]
    if scale == "log":
        v = np.log10(v[v > 0])
    if not v.size:
        return None
    lo, hi = np.percentile(v, [2, 98])
    if hi - lo < 1e-6 * max(abs(hi), 1):
        lo, hi = (lo - 0.5, hi + 0.5) if scale == "log" else (lo - 0.5 * max(abs(lo), 1e-30), hi + 0.5 * max(abs(hi), 1e-30))  # uniform: around it
    if scale == "log":
        return scale, (float(lo + math.log10(unit)), float(hi + math.log10(unit)))
    return scale, (float(lo * unit), float(hi * unit))


AUTO_CMAPS = {"log": "inferno", "linear": "coolwarm"}  # a layer's colormap by its scale, while it is one of these


def set_scale(opts, scale):
    """A layer's scale fitted (opts: its look options): its colormap follows it, unless the user chose another one than AUTO_CMAPS's."""
    if opts.get("cmap") in AUTO_CMAPS.values():
        opts["cmap"] = AUTO_CMAPS[scale]
    opts["scale"] = scale


def refit_ranges(owner, look, state, nx, ny):
    """Fit the range of every layer drawn on a camera state (its own value: a slice's ranges are of densities). The layers not fitted yet (no sample)."""
    missing = []
    for name, opts in layer_looks(look):
        f = fit_clim(owner, name, state, nx, ny, opts["quantity"])
        if f is None:
            missing.append(name)
        else:
            set_layer_clim(state, name, f[1])
    return missing


def set_layer_clim(state, name, clim):
    """A layer's Σ range on a camera state: the gas's is state.clim, the others' in state.layers."""
    if name == "gas":
        state.clim = clim
    else:
        state.layers.setdefault(name, {})["clim"] = clim


class ViewCanvas(Viewfinder):
    """The view of the view mode: a Viewfinder filling the widget, with its own HUD."""

    def __init__(self, ed):
        super().__init__(ed)
        self._fps_text = ""
        # with the frame rate shown: repaint when its text changes, so it falls to 0 once the view is still
        self._fps_timer = QTimer(self, interval=500)
        self._fps_timer.timeout.connect(self._fps_tick)

    def look(self):
        return self.ed.look

    def set_show_fps(self, on):
        self.show_fps = bool(on)
        self._shown.clear()
        self._last_img = None
        if self.show_fps:
            self._fps_timer.start()
        else:
            self._fps_timer.stop()
        self.update()

    def fps_text(self):
        txt = f"{self.fps():.1f} fps"
        if self.proxy_ms is not None:
            txt += f"  ·  proxy {self.proxy_ms:.0f} ms"
        return txt

    # -- the window of a scientific figure (gui/figure.py), over the view: navigation goes on outside it

    @property
    def figure(self):
        """The FigureBox while a figure is prepared, else None."""
        box = self.ed.panel.figure
        return box if box.on else None

    def _paint_overlays(self, p, rect):
        if self.figure is None:  # (a figure has its own texts)
            super()._paint_overlays(p, rect)

    def _paint_marks(self, p, rect):
        super()._paint_marks(p, rect)
        if self.figure is not None:
            self.figure.paint(p, rect)

    def _view_rect(self):
        return fit_rect(self.width(), self.height(), self.ed.aspect())

    def mousePressEvent(self, ev):
        left = ev.button() == Qt.MouseButton.LeftButton and ev.modifiers() == Qt.KeyboardModifier.NoModifier
        if left and self.figure is not None and self.figure.press(ev.position(), self._view_rect()):
            self.setFocus()
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._drag is not None or self.figure is None or not self.figure.drag(ev.position(), self._view_rect()):
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self.figure is None or not self.figure.release():
            super().mouseReleaseEvent(ev)

    def _fps_tick(self):
        if self.fps_text() != self._fps_text:
            self.update()

    def _paint_hud(self, p, rect, mode):
        vm = self.ed
        f = p.font()
        f.setPointSizeF(9)
        p.setFont(f)
        p.setPen(QColor(220, 220, 220))
        p.drawText(QPointF(rect.left() + 8, rect.top() + 16), mode)
        p.drawText(QPointF(rect.left() + 8, rect.bottom() - 8), vm.info_text())
        if self.show_fps:
            self._fps_text = self.fps_text()
            p.setPen(QColor(140, 230, 140))
            p.drawText(QPointF(rect.left() + 8, rect.top() + 32), self._fps_text)
            p.setPen(QColor(220, 220, 220))
        hint = "H: keys"
        if vm.playing:
            hint = f"▶ playing {vm.play_rate:g} dumps/s · " + hint
        p.setPen(QColor(160, 160, 170))
        p.drawText(QPointF(rect.right() - p.fontMetrics().horizontalAdvance(hint) - 8, rect.top() + 16), hint)
        if vm.live.follow is not None:
            p.setPen(QColor(80, 230, 230))
            txt = f"◎ {vm.target_label(vm.live.follow)} · {'ride along' if vm.live.ride else 'look at'}"
            p.drawText(QPointF(rect.right() - p.fontMetrics().horizontalAdvance(txt) - 8, rect.top() + 32), txt)
        if vm.show_help:
            self._paint_help(p, rect)

    def _paint_help(self, p, rect):
        rows = [(k.format(fly=keymap_hint(self.ed.keyboard)), t) for k, t in HELP]
        fm = p.fontMetrics()
        lh = fm.height() + 2
        kw = max(fm.horizontalAdvance(k) for k, _ in rows) + 24
        w = kw + max(fm.horizontalAdvance(t) for _, t in rows) + 24
        h = lh * len(rows) + 24
        box = QtCore.QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h)
        p.fillRect(box, QColor(0, 0, 0, 200))
        for i, (k, t) in enumerate(rows):
            y = box.top() + 12 + lh * (i + 0.8)
            p.setPen(QColor(255, 210, 60))
            p.drawText(QPointF(box.left() + 12, y), k)
            p.setPen(QColor(230, 230, 230))
            p.drawText(QPointF(box.left() + kw, y), t)


class ViewMode(QtWidgets.QWidget):
    def __init__(self, ed):
        super().__init__()
        self.ed = ed
        self.live = CamState(pos=[0, -40, 15], target=[0, 0, 0], up=[0, 0, 1])
        self.look = ed.author.new_look()
        self.sample = None
        self.layer_samples = {}  # name -> sample of the other layers drawn, with the gas's (sample_entries)
        self.sample_values = {}  # the gas sample's quantity values, if it is drawn as one (sample_entries)
        self._fit_default = set()  # layers just ticked whose default Σ range waits for their sample
        self._fit_quantity = set()  # layers drawn as another quantity whose scale and range wait for their sample
        self.sample_size = None
        self.weight = None
        self.sample_id = 0
        self.proxy_path = None
        self._framed = False  # camera framed on the gas once
        self.selected = None
        self.preview_img = None
        self.preview_info = {}
        self.preview_key = None
        self.pending = {}
        self.render_scale = 0.5
        self.export_width = 1920
        self.playing = False
        self.play_rate = 4.0  # dumps per second
        self.show_help = False

        self.canvas = ViewCanvas(self)
        self.panel = ViewPanel(self)
        self.panel_scroll = scroll = QtWidgets.QScrollArea()
        scroll.setWidget(self.panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(self.panel.sizeHint().width() + 24)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(scroll)

        self.refine_timer = QTimer(self, singleShot=True, interval=250)
        self.refine_timer.timeout.connect(self.request_refine)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_tick)
        self.actions = {}  # Navigate menu actions, by VIEW_KEYS name (built by the editor, see build_menu)

    # ------------------------------------------------------------------ menu and keys

    def build_menu(self, menu):
        """Fill the editor's Navigate menu: every view mode key is an action there."""
        items = (
            ("next", "Next dump", lambda: self.step_dump(1)),
            ("prev", "Previous dump", lambda: self.step_dump(-1)),
            ("next10", "Forward 10 dumps", lambda: self.step_dump(10)),
            ("prev10", "Back 10 dumps", lambda: self.step_dump(-10)),
            ("first", "First dump", lambda: self.set_dump(0)),
            ("last", "Last dump", lambda: self.set_dump(self.n_dumps - 1)),
            ("play", "Play / pause through the dumps", self.toggle_play),
            None,
            ("zoom_in", "Zoom in", lambda: self.zoom(1 / 1.15)),
            ("zoom_out", "Zoom out", lambda: self.zoom(1.15)),
            ("view1", "Front view (from -Y)", lambda: self.axis_view("1")),
            ("view3", "Side view (from +X)", lambda: self.axis_view("3")),
            ("view7", "Top view (from +Z)", lambda: self.axis_view("7")),
            ("recentre", "Recentre on the gas", self.recentre),
            ("auto_clim", "Auto colour range", self.auto_clim),
            None,
            ("look_at", "Look at the selected sink / stop", lambda: self.follow("stop" if self.live.follow is not None else "look")),
            ("ride", "Ride along the selected sink", lambda: self.follow("ride")),
            ("deselect", "Deselect", self.escape),
            None,
            ("grid", "Thirds grid", self.toggle_grid),
            ("help", "Key help", self.toggle_help),
            ("save_image", "Save image…", self.save_image),
            ("figure", "Scientific figure…", self.open_figure),
        )
        for it in items:
            if it is None:
                menu.addSeparator()
                continue
            name, text, fn = it
            a = QtGui.QAction(text, self.ed)
            a.triggered.connect(fn)
            menu.addAction(a)
            self.ed.addAction(a)  # window-wide shortcut, also while the menu bar is hidden
            self.actions[name] = a
        self.update_shortcuts()

    def update_shortcuts(self):
        for name, keys in view_shortcuts(self.keyboard).items():
            if name in self.actions:
                self.actions[name].setShortcuts([QtGui.QKeySequence(k) for k in keys])

    def set_enabled(self, on):
        for a in self.actions.values():
            a.setEnabled(on)

    # ------------------------------------------------------------------ interface used by the canvas (see Viewfinder)

    @property
    def keyboard(self):
        return self.ed.keyboard

    @property
    def render_client(self):
        return self.ed.render_client

    @property
    def starlight(self):
        return self.ed.starlight

    def aspect(self):
        return max(self.canvas.width(), 1) / max(self.canvas.height(), 1)

    def preview_size(self, cap=None):
        w = max(16, int(self.canvas.width() * self.render_scale))
        if cap is not None:
            w = min(w, cap)
        return w, max(1, int(round(w / self.aspect())))

    def live_changed(self, from_panel=False):
        self.refine_timer.start()
        self.canvas.view_changed()  # repaints when its proxy is drawn, not once per mouse move
        if not from_panel:
            self.panel.refresh()

    def commit(self):
        pass  # no undo history in the view mode

    def commit_soon(self):
        pass

    def display_sinks(self):
        return self.ed.display_sinks(self.live.dump, self.look)

    def pick_target(self, state, w, h, x, y):
        """A sink, else a group of particles around the gas under the click (this mode's sample), else None."""
        idx = self.dumps.index(self.proxy_path) if self.proxy_path in self.dumps else None
        return self.ed.pick_target(state, w, h, x, y, (self.sample, self.weight, idx), look=self.look)

    def target_position(self, target, dump=None):
        return self.ed.target_position(target, self.live.dump if dump is None else dump)

    def target_label(self, target):
        return self.ed.target_label(target, self.live.dump, self.look)

    def pc_per_unit(self):
        return self.ed.pc_per_unit()

    def live_exposure(self, nx, ny):
        """Star exposure: the camera's, plus the automatic part with auto exposure."""
        tr = self.ed.path.tracks
        if not self.look.get("auto_exposure", False) or tr is None:
            return self.live.exposure
        sk = self.display_sinks()
        lum, _ = self.starlight.luminosities(sk["star_mass"])
        e = self.starlight.exposure_for(self.live, sk["star_pos"], lum, nx, ny, tr.pc_per_unit)
        return self.live.exposure + (e or 0.0)

    def preview_valid(self):
        return self.preview_img is not None and self.preview_key == self.look_key()

    def proxy_status(self):
        if self.ed.proxy is None or not self.dumps:
            return ""
        cur = self.dump_path()
        if cur == self.proxy_path:
            return ""
        return f"gas of {os.path.basename(self.proxy_path) if self.proxy_path else '—'}, reading {os.path.basename(cur)}…"

    def select_target(self, target):
        self.selected = target
        self.ed.ensure_targets()
        if target is not None:
            self.ed.statusBar().showMessage(f"selected {self.target_label(target)}: T look at · Shift+T ride along", 5000)
        self.canvas.update()
        self.panel.refresh()

    # ------------------------------------------------------------------ dumps

    @property
    def dumps(self):
        return self.ed.path.dumps

    @property
    def n_dumps(self):
        return len(self.dumps)

    def dump_index(self):
        return int(np.clip(round(self.live.dump), 0, max(self.n_dumps - 1, 0)))

    def dump_path(self):
        return self.dumps[self.dump_index()] if self.dumps else None

    def dump_time_text(self, i, digits=3):
        return self.ed.dump_time_text(i, digits)

    def legend(self, state):
        return self.ed.legend(state, self.look)

    def info_text(self):
        if not self.dumps:
            return "no simulation dumps (File → Set simulation dumps…)"
        i = self.dump_index()
        txt = f"dump {i} / {self.n_dumps - 1}  ·  {os.path.basename(self.dumps[i])}"
        t = self.dump_time_text(i)
        if t is not None:
            txt += f"  ·  {t}"
        if self.live.ortho:
            return txt + f"  ·  orthographic, frame height {self.ed.length_text(self.live.frame_height)}"
        return txt + f"  ·  fov {self.live.fov:.1f}°  ·  distance {self.ed.length_text(self.live.distance)}"

    def set_dump(self, i):
        """Show dump i; a followed sink keeps its place in the view (the camera moves with it)."""
        if not self.dumps:
            return
        i = int(np.clip(i, 0, self.n_dumps - 1))
        st = self.live
        if i == st.dump:
            return
        a0, a1 = self.ed.path.anchor(st.follow, st.dump), self.ed.path.anchor(st.follow, i)
        if a0 is not None and a1 is not None:
            if st.ride:
                st.pos = st.pos + (a1 - a0)
            st.target = a1.copy()
        st.dump = float(i)
        self.update_proxy()
        self.live_changed()

    def step_dump(self, n):
        self.set_dump(self.dump_index() + n)

    def dumps_changed(self):
        """New dump list (File → Set simulation dumps): back to the first one, framed again."""
        self.live.dump = 0.0
        self.live.follow, self.live.ride = None, False
        self.selected = None
        self.sample = None
        self.proxy_path = None
        self._framed = False
        self.update_proxy()
        self.live_changed()

    def toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            if self.dump_index() >= self.n_dumps - 1:
                self.set_dump(0)
            self.play_timer.start(int(1000 / self.play_rate))
        else:
            self.play_timer.stop()
            self.refine_timer.start()
        self.update_proxy()
        self.panel.refresh()
        self.canvas.update()

    def set_play_rate(self, rate):
        self.play_rate = rate
        if self.playing:
            self.play_timer.setInterval(int(1000 / rate))

    def _play_tick(self):
        if self.dump_index() >= self.n_dumps - 1:
            self.toggle_play()
            return
        proxy = self.ed.proxy
        nxt = self.dumps[self.dump_index() + 1]
        if proxy is not None and not proxy.has(nxt) and nxt not in proxy.missing:
            return  # wait for its gas: the play never runs ahead of the reading
        self.step_dump(1)

    # ------------------------------------------------------------------ proxy samples

    def update_proxy(self):
        """Show the cached sample of the current dump, and prefetch the next ones."""
        proxy = self.ed.proxy
        if proxy is None or not self.dumps:
            return
        cur = self.dump_path()
        if cur != self.proxy_path:
            e = proxy.get(cur)
            if e is not None and e["type"] == "points":
                self._use_sample(e, cur)
        i, n = self.dump_index(), self.n_dumps
        ahead = 30 if self.playing else 4
        order = [i] + [j for d in range(1, ahead + 1) for j in ((i + d,) if d > 2 else (i + d, i - d)) if 0 <= j < n]
        proxy.want([self.dumps[j] for j in order])

    def _use_sample(self, e, path):
        """A preview (type "points"): the gas sample, and those of the other layers drawn."""
        self.sample, self.weight, self.proxy_path, self.sample_size = e["pos"], e["weight"], path, e["size"]
        self.sample_values, self.layer_samples = sample_entries(e)
        self.sample_id += 1
        if self._fit_default or self._fit_quantity:
            self._fit_defaults()
        if not self._framed:
            self._framed = True
            self.recentre(keep_direction=False)
            # the first view's range from its sample: the right one whatever the simulation's units
            nx, ny = self.preview_size(cap=320)
            refit_ranges(self, self.look, self.live, nx, ny)
            self.panel.refresh()
            self.live_changed()

    def on_proxy_ready(self, path, err):
        if err:
            return  # reported by the editor
        if path == self.dump_path() and path != self.proxy_path:
            e = self.ed.proxy.get(path)
            if e is not None and e["type"] == "points":
                self._use_sample(e, path)
                self.canvas.update()

    def on_loaded(self, msg):
        """A dump loaded by the render process: its sample when the fast reader cannot read it."""
        proxy = self.ed.proxy
        if msg["meta"]["path"] == self.dump_path() and (proxy is None or msg["meta"]["path"] in proxy.missing):
            self._use_sample({"pos": msg["sample"], "weight": msg["weight"], "size": None, "code": msg["meta"].get("units")}, msg["meta"]["path"])
        self.canvas.update()
        self.panel.refresh()

    # ------------------------------------------------------------------ camera

    def recentre(self, keep_direction=True):
        """Target the centre of the gas, at a distance that shows most of it."""
        if self.sample is None:
            return
        c = np.median(self.sample, axis=0).astype(float)
        R = float(np.percentile(np.linalg.norm(self.sample - c, axis=1), 90))
        st = self.live
        d = normalize(st.pos - st.target) if keep_direction else normalize([0, -2.6, 0.9])
        st.target = c
        st.pos = c + d * R * 2.75 * math.tan(math.radians(22.5)) / math.tan(math.radians(st.fov) / 2)
        st.follow, st.ride = None, False
        self.live_changed()

    def zoom(self, factor):
        self.live.zoom(factor)
        self.live_changed()

    def axis_view(self, digit):
        """Look at the target from an axis, at the same distance (up +Z, or +Y from the top)."""
        st = self.live
        d = np.array(AXIS_DIRS[digit], dtype=float)
        st.pos = st.target + d * st.distance
        st.up = np.array([0.0, 1.0, 0.0]) if digit == "7" else np.array([0.0, 0.0, 1.0])
        self.live_changed()

    def follow(self, mode):
        """Look at / ride along the selected sink through the dumps, or stop."""
        st = self.live
        if mode == "stop":
            st.follow, st.ride = None, False
        else:
            if self.selected is None:
                self.ed.statusBar().showMessage("click a star, a core or the gas first", 3000)
                return
            a = self.ed.path.anchor(self.selected, st.dump)
            if a is None:
                what = "the sink trajectories" if is_sink(self.selected) else f"the {target_method(self.selected)}'s track"
                self.ed.statusBar().showMessage(f"{what}: not read yet", 3000)
                return
            offset = st.pos - st.target
            st.follow, st.ride = self.selected, mode == "ride"
            st.target = a.copy()
            if st.ride:
                st.pos = a + offset
        self.live_changed()

    def auto_clim(self, name="gas"):
        """Fit a layer's colour range (default the gas's) on its sample in view: the view's camera."""
        nx, ny = self.preview_size(cap=320)
        f = fit_clim(self, name, self.live, nx, ny, layer_look(self.look, name)["quantity"])
        if f is None:
            self.ed.statusBar().showMessage(f"{name}: no sample in view yet", 3000)
            return
        set_layer_clim(self.live, name, f[1])
        self.live_changed()

    def set_quantity(self, name, quantity):
        """Draw a layer as one of its quantities (None: its column): its previews are read with it, its scale and range refitted."""
        layer_look(self.look, name)["quantity"] = quantity
        self._fit_quantity.add(name)
        self.ed.update_proxy()
        self._fit_defaults()
        self.panel.refresh()
        self.live_changed(from_panel=True)

    def set_slice(self, on):
        """The view as a slice (or not): its ranges refitted (densities on a plane, not columns)."""
        self.live.slice = bool(on)
        nx, ny = self.preview_size(cap=320)
        refit_ranges(self, self.look, self.live, nx, ny)
        self.panel.refresh()
        self.live_changed()

    def set_ortho(self, on):
        self.live.ortho = bool(on)
        self.panel.refresh()
        self.live_changed()

    def first_shown(self, name):
        """A layer ticked for the first time: its default Σ range fitted when its sample is there."""
        self._fit_default.add(name)
        self._fit_defaults()

    def _fit_defaults(self):
        """Layers just ticked (_fit_default) or given another quantity (_fit_quantity): their ranges fitted once their samples are there."""
        for name in list(self._fit_default | self._fit_quantity):
            nx, ny = self.preview_size(cap=320)
            opts = layer_look(self.look, name)
            f = fit_clim(self, name, self.live, nx, ny, opts["quantity"])
            if f is None:
                continue
            set_scale(opts, f[0])
            if name in self._fit_quantity:  # the view's range of it (the quantity's unit)
                set_layer_clim(self.live, name, f[1])
            if name != "gas" and (name in self._fit_default or opts["clim"] is not None):
                opts["clim"] = list(f[1])
            self._fit_default.discard(name)
            self._fit_quantity.discard(name)
            self.panel.refresh()
            self.live_changed()

    def toggle_grid(self):
        self.canvas.show_grid = not self.canvas.show_grid
        self.panel.refresh()
        self.canvas.update()

    def toggle_help(self):
        self.show_help = not self.show_help
        self.canvas.update()

    # ------------------------------------------------------------------ rendering

    def look_key(self):
        return (json.dumps(self.live.to_dict()), json.dumps(self.look, sort_keys=True), self.preview_size(), self.dump_path())

    def request_refine(self):
        if self.ed.mode != "view" or self.playing or not self.dumps:
            return
        key = self.look_key()
        if key == self.preview_key or key in self.pending.values():
            return
        nx, ny = self.preview_size()
        rid = self.render_client.request(
            self.live, self.dump_path(), nx, ny, self.look, exposure=self.live_exposure(nx, ny), fmt=self.ed.dump_format()
        )
        self.pending = {rid: key}
        self.canvas.update()

    def on_frame(self, msg):
        key = self.pending.pop(msg["id"], None)
        if key is None:
            return
        self.preview_img = np_to_qimage(msg["rgb"])
        self.preview_info = msg["info"]
        self.preview_key = key
        self.canvas.update()
        if key != self.look_key():
            self.refine_timer.start()

    def on_error(self, msg):
        self.pending.pop(msg.get("id"), None)

    def save_image(self):
        if not self.dumps:
            return
        nx = int(self.export_width)
        self.ed.export_image("Save image", f"{self.dump_name()}.png", self, self.dump_path(), self.look, nx, max(1, int(round(nx / self.aspect()))))

    def dump_name(self):
        """The shown dump's file name without extension: the exports are named after it."""
        return os.path.splitext(os.path.basename(self.dump_path()))[0]

    def open_figure(self):
        """Prepare a scientific figure: its window on the view, its options in the panel."""
        self.panel.figure.open_figure()
        QTimer.singleShot(0, lambda: self.panel_scroll.ensureWidgetVisible(self.panel.figure))  # (once it is laid out)

    def escape(self):
        """Esc: close the figure being prepared, else deselect."""
        if self.panel.figure.on:
            self.panel.figure.close_figure()
        else:
            self.select_target(None)

    # ------------------------------------------------------------------ mode switch

    def activate(self):
        """The view mode becomes the shown one."""
        self.update_proxy()
        self.panel.refresh()
        self.canvas.setFocus()
        self.request_refine()

    def deactivate(self):
        if self.playing:
            self.toggle_play()


class ViewPanel(QtWidgets.QWidget):
    """Side panel of the view mode: dumps, camera, display."""

    def __init__(self, vm):
        super().__init__()
        self.vm = vm
        self._updating = False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        # -- dumps
        g = QtWidgets.QGroupBox("Dump")
        v = QtWidgets.QVBoxLayout(g)
        self.dump_label = QtWidgets.QLabel()
        self.dump_label.setWordWrap(True)
        v.addWidget(self.dump_label)
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Left / Right stay dump steps
        self.slider.valueChanged.connect(lambda i: None if self._updating else vm.set_dump(i))
        v.addWidget(self.slider)
        row = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for name, text, fn in (
            ("first", "⏮", lambda: vm.set_dump(0)),
            ("prev", "◀", lambda: vm.step_dump(-1)),
            ("play", "▶", vm.toggle_play),
            ("next", "▶|", lambda: vm.step_dump(1)),
            ("last", "⏭", lambda: vm.set_dump(vm.n_dumps - 1)),
        ):
            b = QtWidgets.QPushButton(text)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space is "next dump", not "press the button"
            b.setFixedWidth(42)
            b.clicked.connect(fn)
            row.addWidget(b)
            self.buttons[name] = b
        v.addLayout(row)
        self.rate = dspin(0.25, 60, 2, 1, " dumps/s")
        self.rate.setValue(vm.play_rate)
        self.rate.valueChanged.connect(vm.set_play_rate)
        form = QtWidgets.QFormLayout()
        form.addRow("play rate", self.rate)
        v.addLayout(form)
        lay.addWidget(g)

        # -- camera
        g = QtWidgets.QGroupBox("Camera")
        form = QtWidgets.QFormLayout(g)
        self.fov = dspin(1, 150, 1, 1, "°")
        self.dist = dspin(1e-6, 1e9, 4, 0.5)
        self.fov.valueChanged.connect(self._camera_edited)
        self.dist.valueChanged.connect(self._camera_edited)
        form.addRow("fov (vertical)", self.fov)
        form.addRow("distance", self.dist)
        row = QtWidgets.QHBoxLayout()
        for text, fn, tip in (
            ("Front", lambda: vm.axis_view("1"), "look from -Y (1)"),
            ("Side", lambda: vm.axis_view("3"), "look from +X (3)"),
            ("Top", lambda: vm.axis_view("7"), "look from +Z (7)"),
            ("Recentre", vm.recentre, "target the centre of the gas (O)"),
        ):
            b = QtWidgets.QPushButton(text)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        form.addRow(row)
        self.height = FrameHeight(vm.ed, vm, form, (self.fov, self.dist))
        self.modes = CameraModes(vm)
        form.addRow(self.modes)
        lay.addWidget(g)

        # -- tracking: what clicks pick and what the camera follows (as in the movie editor)
        self.tracking = TrackingPanel(vm.ed, vm, lambda: vm.look, "view", keys_hint={"look": " (T)", "ride": " (Shift+T)", "stop": " (T)"})
        lay.addWidget(self.tracking)

        # -- display
        g = QtWidgets.QGroupBox("Display")
        form = QtWidgets.QFormLayout(g)
        self.grid = QtWidgets.QCheckBox("thirds grid")
        self.grid.toggled.connect(lambda on: None if self._updating else vm.toggle_grid())
        form.addRow(self.grid)
        self.scale = QtWidgets.QComboBox()
        self.scale.addItems(list(RENDER_SCALES))
        self.scale.setToolTip("size of the real render relative to the view (lower: faster)")
        form.addRow("render size", self.scale)
        lay.addWidget(g)

        # -- what is drawn: the layers box and a panel per ticked layer (inspectors.LookPanels, as in
        # the movie editor, without keys): Σ ranges and star exposure on the view's camera
        self.look_panels = self.layer_look = LookPanels(self._panel_edited, lambda: vm.look, lambda: vm.live,
                                                        auto_clim=vm.auto_clim, first_shown=vm.first_shown,
                                                        set_quantity=vm.set_quantity, display=vm.ed.layer_display,
                                                        lengths=vm.ed.length_factors, place="view")  # fmt: skip
        self.sink_look = sl = self.look_panels.sink_look
        self.sinks, self.star_racc = sl.mode, sl.thr
        self.expo = self.look_panels.expo
        self.scale.currentIndexChanged.connect(self._look_edited)
        lay.addWidget(self.look_panels)
        self.overlays = OverlaysBox(self._look_edited, lambda: vm.look, vm.ed.author, "view")
        lay.addWidget(self.overlays)

        # -- image
        g = QtWidgets.QGroupBox("Image")
        form = QtWidgets.QFormLayout(g)
        self.width = QtWidgets.QSpinBox()
        self.width.setRange(64, 16384)
        self.width.setSingleStep(160)
        self.width.setSuffix(" px")
        self.width.setValue(vm.export_width)
        self.width.valueChanged.connect(self._width_edited)
        form.addRow("width", self.width)
        b = QtWidgets.QPushButton("Save image… (Ctrl+E)")
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setToolTip("render the view at this width (the view's aspect) and save it as PNG")
        b.clicked.connect(vm.save_image)
        form.addRow(b)
        b = QtWidgets.QPushButton("Scientific figure…")
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setToolTip("a window of the view (made orthographic) with axes and colorbars (Ctrl+Shift+E)")
        b.clicked.connect(vm.open_figure)
        form.addRow(b)
        lay.addWidget(g)
        self.figure = FigureBox(vm)
        lay.addWidget(self.figure)

        self.renderer = QtWidgets.QLabel()
        self.renderer.setWordWrap(True)
        lay.addWidget(self.renderer)
        lay.addStretch(1)

    def refresh(self):
        vm = self.vm
        st = vm.live
        self._updating = True
        n = vm.n_dumps
        self.slider.setRange(0, max(n - 1, 0))
        self.slider.setValue(vm.dump_index())
        self.slider.setEnabled(n > 1)
        if n:
            i = vm.dump_index()
            t = vm.dump_time_text(i)
            self.dump_label.setText(f"{i} / {n - 1}  ·  {os.path.basename(vm.dumps[i])}" + (f"\n{t}" if t is not None else ""))
        else:
            self.dump_label.setText("no simulation dumps")
        self.buttons["play"].setText("⏸" if vm.playing else "▶")
        self.fov.setValue(st.fov)
        self.modes.set_state(st)
        self.height.set_state(st)
        self.dist.setValue(st.distance)
        self.look_panels.set_layers(vm.ed.dump_layers(), vm.ed.dump_quantities())
        self.look_panels.set_look(vm.look, st)
        self.overlays.set_look(vm.look)
        self.sink_look.radius.setSpecialValueText(vm.ed.disc_radius_hint(vm.look))
        self.grid.setChecked(vm.canvas.show_grid)
        self.scale.setCurrentText(next(k for k, v in RENDER_SCALES.items() if v == vm.render_scale))
        self.tracking.refresh()
        name = getattr(vm.render_client, "name", None)
        text = {"shamrock": "renderer: shamrock", "native": "renderer: native (plouf's own, no shamrock)"}.get(
            name, "renderer: starting…"
        )
        self.renderer.setText(text)
        self._updating = False

    def _width_edited(self, w):
        self.vm.export_width = w
        self.vm.canvas.update()  # the window of a figure shows its size

    def _camera_edited(self):
        if self._updating:
            return
        st = self.vm.live
        st.fov = self.fov.value()
        if abs(self.dist.value() - st.distance) > 1e-9 * max(st.distance, 1e-30):
            st.dolly(self.dist.value() / st.distance)
        self.vm.live_changed(from_panel=True)

    def _panel_edited(self, what):
        if what == "state":  # a Σ range, the star exposure: on the view's camera
            self.vm.live_changed(from_panel=True)
        else:
            self._look_edited()

    def _look_edited(self):
        if self._updating:
            return
        vm = self.vm
        self.look_panels.set_look(vm.look, vm.live)  # the panels of the ticked layers, the controls of the sink mode
        self.sink_look.radius.setSpecialValueText(vm.ed.disc_radius_hint(vm.look))
        vm.render_scale = RENDER_SCALES[self.scale.currentText()]
        vm.ed.update_proxy()  # a layer ticked: its previews are read too
        vm.live_changed(from_panel=True)

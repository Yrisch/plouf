# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Camera and movie & look panels, orbit and render dialogs."""

import os

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from ..constants import SINK_MODES
from ..path.campath import DEFAULT_LAYER_LOOK, layer_look

RESOLUTIONS = {
    "1280x720 (720p)": (1280, 720),
    "1920x1080 (1080p)": (1920, 1080),
    "2560x1440 (1440p)": (2560, 1440),
    "3840x2160 (4K)": (3840, 2160),
    "1080x1920 (vertical)": (1080, 1920),
    "1080x1080 (square)": (1080, 1080),
    "1600x900 (holostar)" : (1600, 900),
}
PREVIEW_WIDTHS = [160, 240, 320, 480, 640, 960,1080]
CMAPS = ["inferno", "magma", "viridis", "plasma", "gist_heat", "afmhot", "cividis", "bone", "gray", "cubehelix", "twilight_shifted"]


SINK_TIPS = (
    "how sink particles are drawn:\n"
    "plain markers: every sink a disc of its accretion radius (at least a few px)\n"
    "cluster: sinks with an accretion radius below the threshold are stars (photometry from their mass),\n"
    "    the others cores (discs of their accretion radius)\n"
    "all stars: every sink is a star"
)
STAR_MODES = ("cluster", "stars")  # sink modes with stars (photometry, PSF, exposure)
DISC_MODES = ("cluster", "markers")  # sink modes with discs (cores or markers)


def has_stars(look):
    return look.get("show_sinks", True) and look["sinks"] in STAR_MODES


class SinkLook(QtWidgets.QWidget):
    """
    How sinks are drawn, in a look (shared by the movie panel and the view mode panel):
    the sink mode and only the controls that mode uses (stars, cores or markers).
    on_edit() is called after any change; write(look) puts the values in a look dict.
    """

    def __init__(self, on_edit):
        super().__init__()
        self._updating = False
        self.on_edit = on_edit
        form = self.form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.mode = QtWidgets.QComboBox()
        for mode, name in SINK_MODES.items():
            self.mode.addItem(name, mode)
        self.mode.setToolTip(SINK_TIPS)
        self.mode.currentIndexChanged.connect(self._edited)
        self.thr = dspin(1e-5, 10, 4, 0.005, " pc")
        self.thr.setToolTip("sinks with an accretion radius below this are stars, the others cores")
        self.checks = {}
        star_row = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(star_row)
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (key, text, tip) in enumerate((
            ("show_stars", "stars", "draw the stars"),
            ("star_psf", "PSF", "off: stars drawn as dots, as in the instant proxy view, without the PSF glow"),
            ("star_spikes", "spikes", "diffraction spikes in the PSF"),
            ("auto_exposure", "auto exposure",
             "star exposure follows the brightest stars in view (smoothed over 1 s); the exposure set is added to it"),
        )):  # fmt: skip
            c = QtWidgets.QCheckBox(text)
            c.setToolTip(tip)
            self.checks[key] = c
            grid.addWidget(c, i // 2, i % 2)
        self.star_row = star_row
        self.psf = dspin(0.05, 20, 2, 0.1)
        self.psf.setToolTip("size of the star PSF (1: core FWHM 1.6 px on a 1920 px frame)")
        self.spike = dspin(-90, 90, 1, 5, "°")
        self.spike.setWrapping(True)
        self.spike.setToolTip("rotation of the diffraction spikes, counterclockwise on screen (0: along the frame edges)")
        self.glow = dspin(0.0, 1.0, 2, 0.05)
        self.glow.setToolTip(
            "glow of the stars brighter than white: 1 = physical flux (a close star's halo and spikes grow as 1/d^2), "
            "lower = they grow slower (brightness above white x drawn as x^value); stars below white are unchanged"
        )
        self.checks["show_cores"] = self.discs = QtWidgets.QCheckBox()
        self.radius = dspin(0.0, 10, 4, 0.005)
        self.radius.setSpecialValueText("physical (r_acc)")  # 0 = sink accretion radius
        self.radius.setToolTip("disc radius in code length units; 0 = the sinks' accretion radius from the dump")
        drow = QtWidgets.QHBoxLayout()
        drow.addWidget(self.discs)
        drow.addWidget(self.radius, 1)
        self.disc_row = drow
        self.marker_size = dspin(0.5, 50, 1, 0.5, " px")
        self.marker_size.setToolTip("smallest marker radius, px on a 1080 px tall frame (tiny accretion radii stay visible)")
        for w in self.checks.values():
            w.toggled.connect(self._edited)
        for w in (self.thr, self.psf, self.spike, self.glow, self.radius, self.marker_size):
            w.valueChanged.connect(self._edited)
        form.addRow("sinks", self.mode)
        form.addRow("star if r_acc <", self.thr)
        form.addRow(star_row)
        form.addRow("star PSF scale", self.psf)
        form.addRow("spike angle", self.spike)
        form.addRow("bright star glow γ", self.glow)
        form.addRow("cores", drow)
        form.addRow("smallest marker", self.marker_size)

    def set_look(self, look):
        self._updating = True
        self.mode.setCurrentIndex(max(0, self.mode.findData(look["sinks"])))
        self.thr.setValue(look["star_max_racc_pc"])
        for k, c in self.checks.items():
            c.setChecked(bool(look[k]))
        self.psf.setValue(look["psf_scale"])
        self.spike.setValue(look["spike_angle"])
        self.glow.setValue(look["glow_gamma"])
        self.radius.setValue(look["core_radius"] or 0.0)
        self.marker_size.setValue(look["marker_size"])
        self._updating = False
        self._show(look)

    def write(self, look):
        look["sinks"] = self.mode.currentData()
        look["star_max_racc_pc"] = self.thr.value()
        for k, c in self.checks.items():
            look[k] = c.isChecked()
        look["psf_scale"] = self.psf.value()
        look["spike_angle"] = self.spike.value()
        look["glow_gamma"] = self.glow.value()
        look["core_radius"] = self.radius.value() or None
        look["marker_size"] = self.marker_size.value()

    def _show(self, look):
        """Only the controls of the sink mode, enabled when they have an effect."""
        mode = look["sinks"]
        stars, discs = mode in STAR_MODES, mode in DISC_MODES
        form = self.form
        form.setRowVisible(self.thr, mode == "cluster")
        for w in (self.star_row, self.psf, self.spike, self.glow):
            form.setRowVisible(w, stars)
        form.setRowVisible(self.disc_row, discs)
        form.setRowVisible(self.marker_size, mode == "markers")
        name = "markers" if mode == "markers" else "cores"
        self.discs.setText(f"draw {name}")
        form.labelForField(self.disc_row).setText(f"{name[:-1]} radius")
        psf = look["star_psf"]
        self.checks["star_spikes"].setEnabled(psf)
        self.spike.setEnabled(psf and look["star_spikes"])
        self.psf.setEnabled(psf)
        self.glow.setEnabled(psf)
        self.radius.setEnabled(look["show_cores"])
        self.marker_size.setEnabled(look["show_cores"])

    def _edited(self):
        if self._updating:
            return
        self.on_edit()


def layer_title(name):
    """Panel title of a layer: "gas" -> "Gas", "dust/0" -> "Dust 0"."""
    return name.replace("/", " ")[:1].upper() + name.replace("/", " ")[1:]


class LookPanels(QtWidgets.QWidget):
    """
    What is drawn, in a look (shared by the movie editor and the view mode): a "Layers" box
    with a checkbox per layer the dumps have that plouf can draw, and the sinks; under it a
    panel per ticked layer with its options: for a column layer its colormap, opacity
    (over the layers drawn before it) and, for a layer other than the gas, its own log Σ
    range (else the key's, like the gas); for the sinks the sink look (SinkLook).

    gas_extra / sinks_extra: (label, widget) rows the caller adds to the gas / sinks panel
    (the view mode's Σ range, star exposure). set_layers([(name, kind)]) gives the layers;
    on_edit() is called after any change; write(look) puts the values in the look (a layer
    never ticked is not added to look["layers"]).
    """

    def __init__(self, on_edit, gas_extra=None, sinks_extra=None):
        super().__init__()
        self._updating = False
        self.on_edit = on_edit
        self.gas_extra = gas_extra
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        box = QtWidgets.QGroupBox("Layers")
        box.setToolTip("what is drawn: tick a layer to draw it and show its panel")
        self.grid = QtWidgets.QGridLayout(box)
        lay.addWidget(box)
        self.panels = QtWidgets.QVBoxLayout()
        self.panels.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.panels)
        self.sinks_check = QtWidgets.QCheckBox("sinks")
        self.sinks_check.setToolTip("draw the sink particles (stars, cores or markers); not drawn: still selectable")
        self.sinks_check.toggled.connect(self._edited)
        self.sink_look = SinkLook(on_edit)
        self.sinks_panel = QtWidgets.QGroupBox("Sinks")
        v = QtWidgets.QVBoxLayout(self.sinks_panel)
        v.addWidget(self.sink_look)
        if sinks_extra is not None:
            v.addWidget(sinks_extra)
        lay.addWidget(self.sinks_panel)
        self.names = []
        self.rows = {}  # name -> {"show", "body" (its panel), "cmap", "opacity", ["own", "lo", "hi"]}
        self.set_layers([("gas", "sph")])

    def _row(self, name, kind):
        show = QtWidgets.QCheckBox(name)
        show.setToolTip(f"draw the {name} layer ({kind} data) as a column density map")
        body = QtWidgets.QGroupBox(layer_title(name))
        form = QtWidgets.QFormLayout(body)
        cmap = QtWidgets.QComboBox()
        cmap.addItems(CMAPS)
        opacity = dspin(0.0, 1.0, 2, 0.05)
        opacity.setToolTip("over the layers drawn before it: opacity x its colormap position (its faint parts let them show)")
        r = {"show": show, "body": body, "cmap": cmap, "opacity": opacity}
        if name == "gas" and self.gas_extra is not None:
            form.addRow(*self.gas_extra)
        form.addRow("colormap", cmap)
        form.addRow("opacity", opacity)
        if name != "gas":
            own = QtWidgets.QCheckBox("own")
            own.setToolTip("its own log Σ range [M☉/pc²]; else the key's, like the gas")
            lo, hi = dspin(-10, 10, 2, 0.1), dspin(-10, 10, 2, 0.1)
            rr = QtWidgets.QHBoxLayout()
            for w in (own, lo, hi):
                rr.addWidget(w)
            form.addRow("log Σ range", rr)
            own.toggled.connect(self._edited)
            lo.valueChanged.connect(self._edited)
            hi.valueChanged.connect(self._edited)
            r.update(own=own, lo=lo, hi=hi)
        show.toggled.connect(self._edited)
        cmap.currentIndexChanged.connect(self._edited)
        opacity.valueChanged.connect(self._edited)
        return r

    def set_layers(self, layers):
        """The column layers offered (another set of dumps): rows kept by name, new ones made, gone ones removed."""
        names = [name for name, _ in layers]
        if names == self.names:
            return
        for name in set(self.rows) - set(names):
            r = self.rows.pop(name)
            for w in (r["show"], r["body"]):
                w.hide()  # gone now: deleteLater may only run once back in the event loop
                w.setParent(None)
                w.deleteLater()
        for name, kind in layers:
            if name not in self.rows:
                self.rows[name] = self._row(name, kind)
        self.names = names
        # checkboxes two by two, the sinks last; the panels in the layers' order, before the sinks'
        for k, name in enumerate([*names, None]):
            w = self.sinks_check if name is None else self.rows[name]["show"]
            self.grid.addWidget(w, k // 2, k % 2)
        for name in names:
            self.panels.addWidget(self.rows[name]["body"])

    def set_look(self, look, clim=(0.1, 3.5)):
        """clim: the current key's range (the start of a layer's own range)."""
        self._updating = True
        layers = look.get("layers", {})
        for name, r in self.rows.items():
            opts = {**DEFAULT_LAYER_LOOK, "show": False, **layers.get(name, {})}
            r["show"].setChecked(bool(opts["show"]))
            if r["cmap"].findText(opts["cmap"]) < 0:
                r["cmap"].addItem(opts["cmap"])
            r["cmap"].setCurrentText(opts["cmap"])
            r["opacity"].setValue(opts["opacity"])
            if "own" in r:
                r["own"].setChecked(opts["clim"] is not None)
                c = opts["clim"] if opts["clim"] is not None else clim
                r["lo"].setValue(c[0])
                r["hi"].setValue(c[1])
                r["lo"].setEnabled(opts["clim"] is not None)
                r["hi"].setEnabled(opts["clim"] is not None)
            r["body"].setVisible(bool(opts["show"]))
        show_sinks = bool(look.get("show_sinks", True))
        self.sinks_check.setChecked(show_sinks)
        self.sinks_panel.setVisible(show_sinks)
        self._updating = False
        self.sink_look.set_look(look)

    def write(self, look):
        layers = look.setdefault("layers", {})
        for name, r in self.rows.items():
            if name not in layers and not r["show"].isChecked():
                continue  # never drawn: the look stays as it was
            opts = layer_look(look, name)
            opts["show"] = r["show"].isChecked()
            opts["cmap"] = r["cmap"].currentText()
            opts["opacity"] = r["opacity"].value()
            if "own" in r:
                opts["clim"] = [r["lo"].value(), r["hi"].value()] if r["own"].isChecked() else None
        look["show_sinks"] = self.sinks_check.isChecked()
        self.sink_look.write(look)

    def _edited(self):
        if self._updating:
            return
        self.on_edit()


def dspin(lo, hi, dec=3, step=0.1, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    s.setSuffix(suffix)
    s.setMinimumWidth(70)
    return s


class CameraInspector(QtWidgets.QGroupBox):
    def __init__(self, ed):
        super().__init__("Camera")
        self.ed = ed
        lay = self.form = QtWidgets.QFormLayout(self)
        lay.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.header = QtWidgets.QLabel()
        lay.addRow(self.header)
        self.vec = {}
        for name in ("pos", "target", "up"):
            row = QtWidgets.QHBoxLayout()
            boxes = []
            for _ in range(3):
                b = dspin(-1e5, 1e5, 3, 0.5 if name != "up" else 0.05)
                b.valueChanged.connect(self._edited)
                row.addWidget(b)
                boxes.append(b)
            self.vec[name] = boxes
            if name == "up":
                for axis in "XYZ":
                    b = QtWidgets.QToolButton()
                    b.setText("+" + axis)
                    b.setToolTip(f"set the up direction exactly to +{axis} (the camera keeps its view direction)")
                    b.clicked.connect(lambda _=False, a=axis: self._set_up("XYZ".index(a)))
                    row.addWidget(b)
            lay.addRow(name, row)
        self.fov = dspin(1, 150, 2, 1, "°")
        self.dump = dspin(0, 1e5, 2, 1)
        self.dump_label = QtWidgets.QLabel()
        self.clo = dspin(-10, 10, 2, 0.1)
        self.chi = dspin(-10, 10, 2, 0.1)
        self.expo = dspin(-10, 10, 2, 0.25, " dex")
        self.ext = dspin(0, 100, 2, 0.25)
        for w in (self.fov, self.dump, self.clo, self.chi, self.expo, self.ext):
            w.valueChanged.connect(self._edited)
        lay.addRow("fov (vertical)", self.fov)
        drow = QtWidgets.QHBoxLayout()
        drow.addWidget(self.dump)
        drow.addWidget(self.dump_label, 1)
        lay.addRow("dump index", drow)
        crow = QtWidgets.QHBoxLayout()
        crow.addWidget(self.clo)
        crow.addWidget(self.chi)
        lay.addRow("log Σ range [M☉/pc²]", crow)
        lay.addRow("star exposure", self.expo)
        lay.addRow("star extinction ×", self.ext)
        self.ease = QtWidgets.QCheckBox("ease: the camera comes to rest at this key")
        self.ease.setToolTip(
            "zero velocity at this keyframe: the camera slows down into it and starts again from rest\n"
            "(typically the first and last keys of a shot)"
        )
        self.ease.toggled.connect(self._edited)
        lay.addRow("motion", self.ease)

        frow = QtWidgets.QHBoxLayout()
        self.follow_label = QtWidgets.QLabel()
        self.follow_label.setMinimumWidth(150)
        self.follow_label.setTextFormat(Qt.TextFormat.RichText)
        frow.addWidget(self.follow_label, 1)
        self.follow_btns = {}
        for mode, text, tip in (
            ("look", "Look at", "keep the selected star / core at the centre, the camera stays in place"),
            ("ride", "Ride along", "move with the selected star / core, keeping the current camera offset"),
            ("stop", "Stop", "stop following (the camera stays where it is)"),
        ):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, m=mode: ed.follow(m))
            frow.addWidget(b)
            self.follow_btns[mode] = b
        lay.addRow("follow", frow)

        btns = QtWidgets.QHBoxLayout()
        for text, fn in (
            ("◆ Key (K)", ed.key_current),
            ("Delete key", lambda: ed.delete_key(ed.key_index())),
            ("Level horizon", self._level),
            ("Auto Σ range", ed.auto_clim),
        ):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        lay.addRow(btns)
        self._updating = False

    def _level(self):
        self.ed.live.level()
        self.ed.live_changed()
        self.ed.commit()

    def _set_up(self, axis):
        st = self.ed.live
        up = np.zeros(3)
        up[axis] = 1.0
        if abs(st.basis()[0] @ up) > 0.999:
            self.ed.statusBar().showMessage("the camera looks along this axis: pick another up direction", 4000)
            return
        st.up = up
        self.ed.live_changed()
        self.ed.commit()

    def refresh(self):
        ed = self.ed
        on = ed.key_index()
        if on is not None:
            self.header.setText(f"<b style='color:#ffd23c'>◆ keyframe {on + 1}</b> at t = {ed.path.keyframes[on].t:.3f} s — edits change the key")
        elif ed.live_dirty:
            self.header.setText("<b style='color:#ff6e5a'>● live camera, not keyed</b> — K to insert a keyframe")
        else:
            self.header.setText("interpolated camera — edit it then press K to key it")
        st = ed.live
        self._updating = True
        for name in ("pos", "target", "up"):
            v = getattr(st, name)  # up as typed: Camera3d orthogonalises it to the view direction
            for b, x in zip(self.vec[name], v):
                b.setValue(float(x))
        self.fov.setValue(st.fov)
        self.dump.setMaximum(max(len(ed.path.dumps) - 1, 0))
        self.dump.setValue(st.dump)
        if ed.path.dumps:
            self.dump_label.setText(os.path.basename(ed.path.dumps[ed.path.dump_index(st)]))
        self.clo.setValue(st.clim[0])
        self.chi.setValue(st.clim[1])
        self.expo.setValue(st.exposure)
        self.ext.setValue(st.extinction)
        self.ease.setChecked(st.ease)
        self._updating = False
        for w in (self.expo, self.ext):  # per-key star settings: only with stars
            self.form.setRowVisible(w, has_stars(ed.path.look))
        # follow row
        lines = []
        if st.follow is not None:
            mode = "ride along" if st.ride else "look at"
            lines.append(f"<span style='color:#50e6e6'>◎ {ed.sink_label(st.follow)} · {mode}</span>")
        if ed.selected is not None and ed.selected != st.follow:
            lines.append(f"selected: {ed.sink_label(ed.selected)}")
        if not lines:
            lines.append(
                "<span style='color:#888'>click a star / core to select it</span>"
                if ed.tracks is not None
                else f"<span style='color:#888'>{ed.tracks_status}</span>"
            )
        self.follow_label.setText("<br>".join(lines))
        can = ed.tracks is not None and ed.selected is not None
        self.follow_btns["look"].setEnabled(can)
        self.follow_btns["ride"].setEnabled(can)
        self.follow_btns["stop"].setEnabled(st.follow is not None)

    def _edited(self):
        if self._updating:
            return
        # only the edited field: the others would be rounded to the displayed decimals
        st = self.ed.live
        w = self.sender()
        for name, boxes in self.vec.items():
            if w in boxes:
                v = getattr(st, name).copy()
                v[boxes.index(w)] = w.value()
                if name == "up" and np.linalg.norm(v) < 1e-12:
                    return  # transient (0, 0, 0) while typing
                setattr(st, name, v)
        if w is self.fov:
            st.fov = w.value()
        elif w is self.dump:
            self.ed.path.move_dump(st, w.value())  # a following camera moves with its sink
        elif w in (self.clo, self.chi):
            st.clim = (self.clo.value(), self.chi.value())
        elif w is self.expo:
            st.exposure = w.value()
        elif w is self.ext:
            st.extinction = w.value()
        elif w is self.ease:
            st.ease = w.isChecked()
        self.ed.live_changed(from_inspector=True)
        self.ed.commit()


class MovieInspector(QtWidgets.QWidget):
    """The movie editor's right panel: the movie (duration, fps, sizes, label), then what is drawn (LookPanels)."""

    def __init__(self, ed):
        super().__init__()
        self.ed = ed
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        box = QtWidgets.QGroupBox("Movie")
        lay = QtWidgets.QFormLayout(box)
        self.duration = dspin(0.1, 3600, 2, 1, " s")
        self.fps = dspin(1, 240, 2, 1)
        self.res = QtWidgets.QComboBox()
        self.res.addItems(list(RESOLUTIONS))
        self.prev = QtWidgets.QComboBox()
        self.prev.addItems([str(w) for w in PREVIEW_WIDTHS])
        self.look_panels = self.layer_look = LookPanels(self._edited)
        self.label = dspin(4, 400, 0, 2, " px")
        self.label.setToolTip("time label height in pixels of a 1080 px tall frame (scaled with the output height)")
        self.sink_look = self.look_panels.sink_look
        # shortcuts to the sink controls
        sl = self.sink_look
        self.sinks, self.star_racc, self.core_r = sl.mode, sl.thr, sl.radius
        self.psf, self.spike, self.glow = sl.psf, sl.spike, sl.glow
        self.checks = {}
        crow = QtWidgets.QHBoxLayout()
        c = self.checks["time_label"] = QtWidgets.QCheckBox("time label")
        c.toggled.connect(self._edited)
        crow.addWidget(c)
        self.grid = QtWidgets.QCheckBox("thirds grid")
        self.grid.toggled.connect(self._grid)
        crow.addWidget(self.grid)
        crow.addStretch(1)
        self.checks.update(sl.checks)
        for w in (self.duration, self.fps, self.label):
            w.valueChanged.connect(self._edited)
        for w in (self.res, self.prev):
            w.currentIndexChanged.connect(self._edited)
        lay.addRow("duration", self.duration)
        lay.addRow("fps", self.fps)
        lay.addRow("output", self.res)
        lay.addRow("preview width", self.prev)
        lay.addRow("time label size", self.label)
        lay.addRow(crow)
        outer.addWidget(box)
        outer.addWidget(self.look_panels)
        outer.addStretch(1)
        self._updating = False

    def _grid(self, on):
        self.ed.viewfinder.show_grid = on
        self.ed.viewfinder.update()

    def refresh(self):
        ed = self.ed
        path = ed.path
        self._updating = True
        self.duration.setValue(path.duration)
        self.fps.setValue(path.fps)
        res = tuple(path.resolution)
        names = [k for k, v in RESOLUTIONS.items() if v == res]
        if not names:
            name = f"{res[0]}x{res[1]}"
            RESOLUTIONS[name] = res
            self.res.addItem(name)
            names = [name]
        self.res.setCurrentText(names[0])
        self.prev.setCurrentText(str(ed.preview_width))
        self.layer_look.set_layers(ed.dump_layers())
        self.layer_look.set_look(path.look, ed.live.clim)
        self.label.setValue(path.look["label_size"])
        self.checks["time_label"].setChecked(bool(path.look["time_label"]))
        self.label.setEnabled(path.look["time_label"])
        self.core_r.setSpecialValueText(ed.disc_radius_hint(path.look))
        self._updating = False

    def _edited(self):
        if self._updating:
            return
        ed = self.ed
        path = ed.path
        path.duration = self.duration.value()
        path.fps = self.fps.value()
        path.resolution = RESOLUTIONS[self.res.currentText()]
        ed.preview_width = int(self.prev.currentText())
        self.look_panels.write(path.look)
        self.look_panels.set_look(path.look, ed.live.clim)  # the panels of the ticked layers, the controls of the sink mode
        path.look["label_size"] = self.label.value()
        path.look["time_label"] = self.checks["time_label"].isChecked()
        self.core_r.setSpecialValueText(ed.disc_radius_hint(path.look))
        self.label.setEnabled(path.look["time_label"])
        path.invalidate()
        ed.path_edited()
        ed.commit()


# ====================================================================== dialogs


class OrbitDialog(QtWidgets.QDialog):
    def __init__(self, parent, n_dumps, cur_dump):
        super().__init__(parent)
        self.setWindowTitle("Insert orbit from the current camera")
        lay = QtWidgets.QFormLayout(self)
        self.angle = dspin(-3600, 3600, 1, 15, "°")
        self.angle.setValue(360)
        self.duration = dspin(0.1, 3600, 2, 1, " s")
        self.duration.setValue(12)
        self.keys = QtWidgets.QSpinBox()
        self.keys.setRange(0, 400)
        self.keys.setSpecialValueText("auto (every 15°)")
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["camera up", "world z", "world y", "world x"])
        self.radius = dspin(0.01, 100, 3, 0.05)
        self.radius.setValue(1.0)
        self.dump_end = dspin(0, max(n_dumps - 1, 0), 2, 1)
        self.dump_end.setValue(cur_dump)
        lay.addRow("angle", self.angle)
        lay.addRow("duration", self.duration)
        lay.addRow("keyframes", self.keys)
        lay.addRow("axis", self.axis)
        lay.addRow("end distance ×", self.radius)
        lay.addRow("end dump index", self.dump_end)
        lay.addRow(QtWidgets.QLabel("Keys after the playhead inside the orbit time span are replaced."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)


class RenderDialog(QtWidgets.QDialog):
    def __init__(self, parent, outdir, n_frames):
        super().__init__(parent)
        self.setWindowTitle("Render movie")
        lay = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.out = QtWidgets.QLineEdit(outdir)
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(lambda: self.out.setText(QtWidgets.QFileDialog.getExistingDirectory(self, "Output directory", self.out.text()) or self.out.text()))
        row.addWidget(self.out)
        row.addWidget(b)
        self.scale = dspin(0.05, 4, 2, 0.25)
        self.scale.setValue(1.0)
        self.first = QtWidgets.QSpinBox()
        self.last = QtWidgets.QSpinBox()
        for s in (self.first, self.last):
            s.setRange(0, n_frames - 1)
        self.last.setValue(n_frames - 1)
        self.mp4 = QtWidgets.QCheckBox("encode movie.mp4 with ffmpeg when done")
        self.mp4.setChecked(True)
        self.skip = QtWidgets.QCheckBox("skip frames already on disk")
        self.stereo = QtWidgets.QCheckBox("stereo pair (flat screen)")
        self.stereo.setToolTip(
            "two eyes seen this angle apart from the target, looking parallel, target on the screen plane;\n"
            "files alternate: even numbers left eye, odd numbers right eye (no mp4)"
        )
        self.angle = dspin(0.1, 20, 1, 0.5, "°")
        self.angle.setValue(4.0)
        self.angle.setEnabled(False)
        self.stereo.toggled.connect(self.angle.setEnabled)
        self.stereo.toggled.connect(lambda on: self.mp4.setEnabled(not on))
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.stereo)
        srow.addWidget(self.angle)
        lay.addRow("output dir", row)
        lay.addRow("resolution scale", self.scale)
        lay.addRow("first frame", self.first)
        lay.addRow("last frame", self.last)
        lay.addRow(self.mp4)
        lay.addRow(self.skip)
        lay.addRow(srow)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

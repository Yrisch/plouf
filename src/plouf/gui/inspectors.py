# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""What the side panels are made of, shared by both modes (layers and sinks, camera, tracking, overlays), and the orbit and render dialogs."""

import math

import numpy as np
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF

from ..constants import SINK_MODES
from ..data.quantities import label as range_label
from ..path.camera import cmap_weights
from ..path.track import METHODS
from ..path.campath import DEFAULT_LAYER_LOOK, DEFAULT_OVERLAYS, layer_at, layer_look
from ..render.overlays import ANCHORS, ORIENTATIONS
from .section import Section

CMAPS = ["inferno", "magma", "viridis", "plasma", "gist_heat", "afmhot", "cividis", "bone", "gray", "cubehelix", "twilight_shifted", "coolwarm", "RdBu_r"]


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


class SinkLook(Section):
    """
    The sinks' section: drawn or not (its checkbox, used by the owner), and how, in a look (shared
    by the movie panel and the view mode panel): the sink mode and only the controls that mode uses (stars, cores or markers).
    on_edit() is called after any change; write(look) puts the values in a look dict.
    """

    def __init__(self, on_edit, place):
        super().__init__("Sinks", f"{place}/sinks", "draw the sink particles (stars, cores or markers); not drawn: still selectable", checkable=True)
        self._updating = False
        self.on_edit = on_edit
        self.lengths = lambda: ("pc", 1.0, 1.0)  # (display length unit, its value per pc, per code length): Editor.length_factors
        self.form, self.more_form = QtWidgets.QFormLayout(self.body), QtWidgets.QFormLayout(self.more)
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
        self.radius.setToolTip("disc radius; 0 = the sinks' accretion radius from the dump")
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
        self.form.addRow("drawn as", self.mode)
        self.form.addRow("star if r_acc <", self.thr)
        more = self.more_form
        more.addRow(star_row)
        more.addRow("star PSF scale", self.psf)
        more.addRow("spike angle", self.spike)
        more.addRow("bright star glow γ", self.glow)
        more.addRow("cores", drow)
        more.addRow("smallest marker", self.marker_size)

    def set_look(self, look):
        self._updating = True
        self.mode.setCurrentIndex(max(0, self.mode.findData(look["sinks"])))
        label, per_pc, per_code = self.lengths()  # lengths kept in pc / code units, shown in the display unit
        set_length_spin(self.thr, look["star_max_racc_pc"], 1e-5, 10, label, per_pc)
        for k, c in self.checks.items():
            c.setChecked(bool(look[k]))
        self.psf.setValue(look["psf_scale"])
        self.spike.setValue(look["spike_angle"])
        self.glow.setValue(look["glow_gamma"])
        set_length_spin(self.radius, look["core_radius"] or 0.0, 0.0, 10, label, per_code)
        self.marker_size.setValue(look["marker_size"])
        self._updating = False
        self._show(look)

    def write(self, look):
        look["sinks"] = self.mode.currentData()
        label, per_pc, per_code = self.lengths()
        look["star_max_racc_pc"] = self.thr.value() / per_pc
        for k, c in self.checks.items():
            look[k] = c.isChecked()
        look["psf_scale"] = self.psf.value()
        look["spike_angle"] = self.spike.value()
        look["glow_gamma"] = self.glow.value()
        look["core_radius"] = (self.radius.value() / per_code) or None
        look["marker_size"] = self.marker_size.value()

    def _show(self, look):
        """Only the controls of the sink mode, enabled when they have an effect."""
        mode = look["sinks"]
        stars, discs = mode in STAR_MODES, mode in DISC_MODES
        self.set_summary(SINK_MODES[mode] if look.get("show_sinks", True) else "")
        self.form.setRowVisible(self.thr, mode == "cluster")
        form = self.more_form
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
    """Panel title of a layer: "gas" -> "Gas", "dust/0" -> "Dust 0", "dark_matter" -> "Dark matter"."""
    name = name.replace("/", " ").replace("_", " ")
    return name[:1].upper() + name[1:]


class KeyMark(QtWidgets.QAbstractButton):
    """
    The ◆ beside a value that keyframes hold (movie editor): full when the key under the playhead
    sets it (grey between the keys, where nothing is keyed yet), hollow when it is the movie's, the same for
    every key that does not set its own. on_click(on): make it this key's or give it back to the movie; None:
    a value every key has, the mark only says so.
    """

    KEYED, BETWEEN = QColor(255, 210, 60), QColor(140, 140, 152)

    def __init__(self, what, on_click=None):
        super().__init__()
        self.own, self.on_key = on_click is None, False
        self.setFixedSize(18, 18)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setEnabled(on_click is not None)
        if on_click is None:
            self.setToolTip(f"{what}: every key has its own")
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(f"full: this key sets its {what} (changing smoothly from the previous key's);\n"
                            f"hollow: the movie's {what}, for every key that does not set its own. Click to change")  # fmt: skip
            self.clicked.connect(lambda: on_click(not self.own))

    def set_state(self, on_key, own=True):
        self.on_key, self.own = on_key, own
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = self.KEYED if self.on_key and self.own else self.BETWEEN
        p.setPen(QPen(col.lighter(130) if self.isEnabled() and self.underMouse() else col, 1.4))
        p.setBrush(col if self.own else Qt.BrushStyle.NoBrush)
        c, r = QtCore.QRectF(self.rect()).center(), 5.5
        p.drawPolygon(QPolygonF([c + QPointF(0, -r), c + QPointF(r, 0), c + QPointF(0, r), c + QPointF(-r, 0)]))


def marked(field, mark):
    """A field of a form (a widget or a row) with its KeyMark after it, or as it is without one."""
    if mark is None:
        return field
    if isinstance(field, QtWidgets.QWidget):
        row = QtWidgets.QHBoxLayout()
        row.addWidget(field, 1)
        field = row
    field.addWidget(mark)
    return field


class LookPanels(QtWidgets.QWidget):
    """
    What is drawn (shared by the movie editor and the view mode): a section per layer the dumps
    have that plouf can draw, and the sinks'; its checkbox draws it. place: the mode's name
    ("view", "movie"), for what the sections remember.

    A column layer's section: its log Σ range (a per-key value: on the camera state, the gas's
    being state.clim; with an Auto button for the gas), its colormap and (more) its opacity. The
    sinks': the sink look (SinkLook), and the per-key star exposure and extinction.

    keyed (the movie editor): a KeyMark beside each value a key holds; hollow, the colormap's and
    the opacity's controls edit the movie's default (the look), full they set the value at this key
    (state.layers). Without keys (the view mode) they edit the look.

    set_look(look, state) shows a look and a camera state; the controls edit the current
    ones (get_look(), get_state(): the owner may have replaced them since) and call
    on_edit(what), what: "look" or "state".
    """

    def __init__(self, on_edit, get_look, get_state, keyed=False, auto_clim=None, first_shown=None, set_quantity=None, display=None,
                 lengths=None, place="view"):  # fmt: skip
        super().__init__()
        self.place = place
        self._updating = False
        self.on_edit = on_edit
        self.get_look, self.get_state = get_look, get_state
        self.keyed = keyed
        self.auto_clim = auto_clim  # auto_clim(name): fit a layer's Σ range on the camera state
        self.first_shown = first_shown  # first_shown(name): a layer ticked for the first time (its default range fitted)
        self.set_quantity = set_quantity  # set_quantity(name, quantity): draw a layer as a quantity (None: its column), refitted
        self.quantities = {}  # layer name -> [(quantity, unit)] it can be drawn as (set_layers)
        # display(name, quantity, slice) -> (unit label, cgs value of the display unit): ranges are kept
        # in cgs (log10 on a log scale), shown in the display units (data/units.py)
        self.display = display or (lambda name, quantity, slice: ("", 1.0))
        self.look, self.state = None, None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.panels = QtWidgets.QVBoxLayout()
        self.panels.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.panels)
        self.sink_look = SinkLook(lambda: self._look_edit(self.sink_look.write), place)
        if lengths is not None:
            self.sink_look.lengths = lengths
        self.sinks_check = self.sink_look.check
        self.sinks_check.toggled.connect(self._sinks_toggled)
        self.expo = dspin(-10, 10, 2, 0.25, " dex")
        self.expo.setToolTip("star brightness, per key (with auto exposure: added to it)")
        self.ext = dspin(0, 100, 2, 0.25)
        self.ext.setToolTip("extinction of the starlight by the gas in front of the stars, per key (× the physical one)")
        self.star_marks = [KeyMark(what) for what in ("star exposure", "star extinction")] if keyed else [None, None]
        self._expo_row, self._ext_row = (marked(w, m) for w, m in zip((self.expo, self.ext), self.star_marks))
        self.sink_look.form.addRow("star exposure", self._expo_row)
        self.sink_look.more_form.addRow("star extinction ×", self._ext_row)
        self.expo.valueChanged.connect(lambda x: self._state_edit(lambda st: setattr(st, "exposure", x)))
        self.ext.valueChanged.connect(lambda x: self._state_edit(lambda st: setattr(st, "extinction", x)))
        lay.addWidget(self.sink_look)
        self.names = []
        self.rows = {}  # name -> {"section", "show" (its checkbox), "lo", "hi", "cmap", "opacity", ["clim_key", "cmap_key", "opacity_key": their KeyMark]}
        self.set_layers([("gas", "sph")])

    # -- building

    def _row(self, name, kind):
        tip = f"draw this layer ({kind} data): its column density, or one of its quantities"
        section = Section(layer_title(name), f"{self.place}/layers/{name.replace('/', ' ')}", tip, opened=True, checkable=True)
        show = section.check
        form, more = QtWidgets.QFormLayout(section.body), QtWidgets.QFormLayout(section.more)
        r = {"show": show, "section": section}
        quantity = QtWidgets.QComboBox()
        quantity.setToolTip("what the layer is drawn as: its column density, or a quantity averaged along\n"
                            "the line of sight, density weighted (as splash and sarracen); the colour range is refitted")  # fmt: skip
        form.addRow("quantity", quantity)
        r["quantity"] = quantity
        self._fill_quantities(name, quantity)
        quantity.currentIndexChanged.connect(lambda _=0, n=name: self._quantity_chosen(n))
        lo, hi = dspin(-1e6, 1e6, 2, 0.1), dspin(-1e6, 1e6, 2, 0.1)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(lo)
        rr.addWidget(hi)
        if self.auto_clim is not None:
            b = QtWidgets.QPushButton("Auto")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip("colour range from what is in view of this layer" + (" (C)" if name == "gas" else ""))
            b.clicked.connect(lambda _=False, n=name: self.auto_clim(n))
            rr.addWidget(b)
        clim_label = QtWidgets.QLabel(range_label(None, "", "log"))
        if self.keyed:
            r["clim_key"] = KeyMark("colour range", None if name == "gas" else lambda on, n=name: self._key_toggled(n, "clim", on))
        form.addRow(clim_label, marked(rr, r.get("clim_key")))
        lo.setToolTip("colour range of this layer, per key (log10 of the values on a log scale)")
        r.update(lo=lo, hi=hi, clim_label=clim_label)
        cmap = QtWidgets.QComboBox()
        cmap.addItems(CMAPS)
        opacity = dspin(0.0, 1.0, 2, 0.05)
        opacity.setToolTip("over the layers drawn before it: opacity x its colormap position (its faint parts let them show)")
        r.update(cmap=cmap, opacity=opacity)
        for form_, key, w, label in ((form, "cmap", cmap, "colormap"), (more, "opacity", opacity, "opacity")):
            if self.keyed:
                r[f"{key}_key"] = KeyMark(label, lambda on, n=name, k=key: self._key_toggled(n, k, on))
            form_.addRow(label, marked(w, r.get(f"{key}_key")))
        show.toggled.connect(lambda on, n=name: self._look_edit(lambda look: self._show_layer(look, n, on)))
        lo.valueChanged.connect(lambda _=0, n=name: self._clim_edited(n, 0))
        hi.valueChanged.connect(lambda _=0, n=name: self._clim_edited(n, 1))
        cmap.currentIndexChanged.connect(lambda _=0, n=name: self._value_edited(n, "cmap"))
        opacity.valueChanged.connect(lambda _=0, n=name: self._value_edited(n, "opacity"))
        return r

    def _fill_quantities(self, name, combo):
        was = combo.blockSignals(True)
        combo.clear()
        combo.addItem("column density", None)
        for q, unit in self.quantities.get(name, []):
            combo.addItem(f"{q} [{unit}]" if unit else q, q)
        combo.blockSignals(was)

    def _quantity_chosen(self, name):
        if self._updating or self.look is None:
            return
        q = self.rows[name]["quantity"].currentData()
        if self.set_quantity is not None:
            self.set_quantity(name, q)
        else:
            self._look_edit(lambda look: layer_look(look, name).__setitem__("quantity", q))

    def set_layers(self, layers, quantities=None, titles=None):
        """
        The column layers offered (another set of dumps): rows kept by name, new ones made,
        gone ones removed; quantities: {name: [(quantity, unit)]} each can be drawn as;
        titles: {name: what its section is called} (default its name).
        """
        names = [name for name, _ in layers]
        if quantities is not None and quantities != self.quantities:
            self.quantities = dict(quantities)
            for name, r in self.rows.items():
                self._fill_quantities(name, r["quantity"])
            if self.look is not None:
                self.set_look(self.look, self.state)
        if names == self.names:
            self._show_titles(titles)
            return
        for name in set(self.rows) - set(names):
            w = self.rows.pop(name)["section"]
            w.hide()  # gone now: deleteLater may only run once back in the event loop
            w.setParent(None)
            w.deleteLater()
        for name, kind in layers:
            if name not in self.rows:
                self.rows[name] = self._row(name, kind)
        self.names = names
        self._show_titles(titles)
        for name in names:
            self.panels.addWidget(self.rows[name]["section"])  # in the layers' order, before the sinks

    def _show_titles(self, titles):
        for name, r in self.rows.items():
            title = layer_title((titles or {}).get(name, name))
            if title != r["section"].title():
                r["section"].set_title(title)

    # -- showing

    def set_look(self, look, state, key=None):
        """key: the index of the keyframe the state is (movie editor), None: the live / interpolated camera."""
        self.look, self.state = look, state
        self._updating = True
        layers = look.get("layers", {})
        for name, r in self.rows.items():
            opts = {**DEFAULT_LAYER_LOOK, "show": False, **layers.get(name, {})}
            at = layer_at(opts, name, state)
            kv = state.layers.get(name, {})
            r["show"].setChecked(bool(opts["show"]))
            q = opts["quantity"]
            i = r["quantity"].findData(q)
            if i < 0:  # a quantity the dumps shown do not have (another run): listed anyway
                r["quantity"].addItem(q, q)
                i = r["quantity"].count() - 1
            r["quantity"].setCurrentIndex(i)
            unit, cgs = self.display(name, q, state.slice)
            r["clim_label"].setText(range_label(q, unit, opts["scale"], state.slice))
            lo, hi = self._to_display(at["clim"], opts["scale"], cgs)
            r["lo"].setValue(lo)
            r["hi"].setValue(hi)
            if self.keyed:
                r["clim_key"].set_state(key is not None, name == "gas" or "clim" in kv)
            for k in ("cmap", "opacity"):
                own = self.keyed and k in kv
                if self.keyed:
                    r[f"{k}_key"].set_state(key is not None, own)
                v = kv[k] if own else opts[k]
                if k == "cmap":
                    w = cmap_weights(v)
                    name_ = max(w, key=w.get)  # a fade between keys: its main colormap
                    if r["cmap"].findText(name_) < 0:
                        r["cmap"].addItem(name_)
                    r["cmap"].setCurrentText(name_)
                    r["cmap"].setToolTip("" if len(w) == 1 else "fading here: " + ", ".join(f"{n} {x:.0%}" for n, x in w.items()))
                else:
                    r["opacity"].setValue(v)
            what = f"{range_label(q, unit, opts['scale'], state.slice)} {lo:.4g} … {hi:.4g} · {r['cmap'].currentText()}"
            r["section"].set_summary(what if opts["show"] else "")
        self.sinks_check.setChecked(bool(look.get("show_sinks", True)))
        self.expo.setValue(state.exposure)
        self.ext.setValue(state.extinction)
        stars = has_stars(look)
        self.sink_look.form.setRowVisible(self._expo_row, stars)
        self.sink_look.more_form.setRowVisible(self._ext_row, stars)
        if self.keyed:
            for mark in self.star_marks:
                mark.set_state(key is not None)
        self._updating = False
        self.sink_look.set_look(look)

    # -- editing

    def _look_edit(self, fn):
        if self._updating or self.look is None:
            return
        fn(self.get_look())
        self.on_edit("look")

    def _state_edit(self, fn):
        if self._updating or self.state is None:
            return
        fn(self.get_state())
        self.on_edit("state")

    def _sinks_toggled(self, on):
        self._look_edit(lambda look: look.__setitem__("show_sinks", on))

    def _show_layer(self, look, name, on):
        new = name not in look.get("layers", {})
        if not new or on:  # a layer never ticked is not added
            layer_look(look, name)["show"] = on
        if new and on and self.first_shown is not None:
            self.first_shown(name)

    @staticmethod
    def _to_display(clim, scale, cgs):
        if scale == "linear":
            return clim[0] / cgs, clim[1] / cgs
        s = math.log10(cgs)
        return clim[0] - s, clim[1] - s

    def _clim_edited(self, name, which):
        """One end of a layer's range typed (in display units): that end, in cgs, the other one kept as it is."""
        r = self.rows[name]
        look = self.get_look() if self.look is not None else {}
        opts = {**DEFAULT_LAYER_LOOK, **look.get("layers", {}).get(name, {})}
        v = (r["lo"], r["hi"])[which].value()

        def set_clim(st):
            _, cgs = self.display(name, opts["quantity"], st.slice)
            v_cgs = v * cgs if opts["scale"] == "linear" else v + math.log10(cgs)
            c = list(layer_at(opts, name, st)["clim"])
            c[which] = v_cgs
            if name == "gas":
                st.clim = tuple(c)
            else:
                st.layers.setdefault(name, {})["clim"] = tuple(c)

        self._state_edit(set_clim)

    def _value(self, name, k):
        """The value shown of a layer's option (its range: as kept, in cgs)."""
        r = self.rows[name]
        if k == "clim":
            return layer_at(layer_look(self.get_look(), name), name, self.get_state())["clim"]
        return r["cmap"].currentText() if k == "cmap" else r["opacity"].value()

    def _value_edited(self, name, k):
        r = self.rows[name]
        if self.keyed and r[f"{k}_key"].own:
            self._state_edit(lambda st: st.layers.setdefault(name, {}).__setitem__(k, self._value(name, k)))
        else:
            self._look_edit(lambda look: layer_look(look, name).__setitem__(k, self._value(name, k)))

    def _key_toggled(self, name, k, on):
        def toggle(st):
            kv = st.layers.setdefault(name, {})
            if on:
                kv[k] = self._value(name, k)  # the value shown becomes this key's
            else:
                kv.pop(k, None)  # back to the movie's
            if not kv:
                st.layers.pop(name)

        self._state_edit(toggle)


class TrackingPanel(Section):
    """
    Tracking (both modes): the method a click on the data picks a target with (those the
    loaded layers offer, path/track/), the radius of a group, what is selected / followed,
    and Look at / Ride along / Stop. ed: the Editor (methods, radius, labels: shared by the
    modes); owner: the Editor or the ViewMode, whose selection and camera are shown, and
    whose follow(mode) the buttons call; get_look(): its look (sinks not drawn: no Sink).
    """

    def __init__(self, ed, owner, get_look, place, keys_hint=None):
        super().__init__("Tracking", f"{place}/tracking", "what the camera follows")
        self.ed, self.owner, self.get_look = ed, owner, get_look
        self._updating = False
        form = self.form = QtWidgets.QFormLayout(self.body)
        self.method = QtWidgets.QComboBox()
        self.method.setToolTip(
            "what a click on the gas picks to follow:\n"
            "Particle: the particle nearest the gas under the click, followed like a sink (held once accreted);\n"
            "Group: the particles within the radius, followed by the centre of the part picked (held once it is gone);\n"
            "Sink: sinks only (stars and cores are always picked when clicked)"
        )
        self.method.currentIndexChanged.connect(self._method_changed)
        form.addRow("pick", self.method)
        self.radius = dspin(1e-4, 1e4, 3, 0.1, " pc")
        self.radius.setToolTip("radius of the next group picked: the particles within it of the gas under the click")
        self.radius.valueChanged.connect(self._radius_changed)
        form.addRow("group radius", self.radius)
        self.label = QtWidgets.QLabel()
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        form.addRow(self.label)
        row = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for mode, text, tip in (
            ("look", "Look at", "keep the selected target at the centre, the camera stays in place"),
            ("ride", "Ride along", "move with the selected target, keeping the current camera offset"),
            ("stop", "Stop", "stop following (the camera stays where it is)"),
        ):
            b = QtWidgets.QPushButton(text)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip + (keys_hint or {}).get(mode, ""))
            b.clicked.connect(lambda _=False, m=mode: owner.follow(m))
            row.addWidget(b)
            self.buttons[mode] = b
        form.addRow(row)

    def refresh(self):
        ed, owner = self.ed, self.owner
        self._updating = True
        look = self.get_look()
        methods = ed.track_methods(look)
        if [self.method.itemData(i) for i in range(self.method.count())] != methods:
            self.method.clear()
            for m in methods:
                self.method.addItem(METHODS[m], m)
        method = ed.pick_method(look)
        self.method.setCurrentIndex(max(self.method.findData(method), 0))
        label, per_pc, _ = ed.length_factors()
        set_length_spin(self.radius, ed.group_radius(owner.live), 1e-12, 1e6, label, per_pc)  # kept in pc, shown in the display unit
        self.form.setRowVisible(self.radius, method == "group")
        self._updating = False
        st, sel = owner.live, owner.selected
        lines = []
        if st.follow is not None:
            mode = "ride along" if st.ride else "look at"
            lines.append(f"<span style='color:#50e6e6'>◎ {owner.target_label(st.follow)} · {mode}</span>")
        if sel is not None and sel != st.follow:
            lines.append(f"selected: {owner.target_label(sel)}")
        if not lines:
            what = {"particle": "a particle", "group": "a group of particles"}.get(method)
            titles = ed.layer_titles()
            title = lambda name: layer_title(titles.get(name, name)).lower()  # noqa: E731
            others = " or ".join(title(name) for name in ed.followable_layers())
            where = title(ed.pick_layer(look)) if what else ""
            if "sink" in methods:
                hint = f"click a star / core, or the {where} for {what}" if what else "click a star / core"
            elif what:
                hint = f"click the {where} for {what}"
            else:
                hint = f"nothing to follow: draw the {others}" if others else "nothing to follow"
                hint += " (sinks not drawn)" if ed.has_sinks() else ""
            if ed.tracks is None and not what:
                hint = ed.tracks_status
            lines.append(f"<span style='color:#888'>{hint}</span>")
        now = f"◎ {owner.target_label(st.follow)}" if st.follow is not None else owner.target_label(sel) + " selected" if sel is not None else ""
        self.set_summary(now or "nothing followed")
        self.label.setText("<br>".join(lines))
        can = ed.path.has(sel)
        self.buttons["look"].setEnabled(can)
        self.buttons["ride"].setEnabled(can)
        self.buttons["stop"].setEnabled(st.follow is not None)

    def _method_changed(self):
        if self._updating or self.method.currentData() is None:
            return
        self.ed.track_method = self.method.currentData()
        self.ed.tracking_changed()

    def _radius_changed(self, x):
        if not self._updating:
            self.ed.group_radius_pc = x / self.ed.length_factors()[1]
            self.ed.tracking_changed()


def set_length_spin(spin, value, lo, hi, label, per):
    """A spin box of a length kept in other units: range lo..hi and value scaled by per (display units per kept unit), suffix the display unit."""
    spin.setSuffix(f" {label}")
    spin.setDecimals(int(min(max(3 - math.floor(math.log10(max(hi * per, 1e-300))) + 3, 1), 10)))
    spin.setRange(lo * per, hi * per)
    spin.setSingleStep(max(hi * per, 1e-300) / 1000)
    spin.setValue(value * per)


def dspin(lo, hi, dec=3, step=0.1, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    s.setSuffix(suffix)
    s.setMinimumWidth(70)
    return s


class CameraPanel(Section):
    """
    Where the camera is, in numbers (both modes): its position, target and up vector [code units]. Its
    fov and distance, or frame height, are in the tools (frame.ViewTools). ed: the Editor; owner:
    the mode, whose live camera they edit; keyed: with the marks of the values each key has.
    """

    def __init__(self, ed, owner, place, keyed=False, opened=False):
        super().__init__("Camera", f"{place}/camera", "where the camera is, in numbers", opened=opened)
        self.set_summary("position, target, up")
        self._updating = False
        self.form = QtWidgets.QFormLayout(self.body)
        self.ed, self.owner = ed, owner
        self.marks = []
        self.boxes = {}  # "pos", "target", "up" -> its 3 spin boxes
        for name in ("pos", "target", "up"):
            row = QtWidgets.QHBoxLayout()
            self.boxes[name] = [dspin(-1e5, 1e5, 3, 0.5 if name != "up" else 0.05) for _ in range(3)]
            for i, b in enumerate(self.boxes[name]):
                b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)  # share the panel's width
                b.valueChanged.connect(lambda x, n=name, i=i: self._edited(n, i, x))
                row.addWidget(b, 1)
            if name == "up":
                for i, axis in enumerate("XYZ"):
                    b = QtWidgets.QToolButton()
                    b.setText("+" + axis)
                    b.setToolTip(f"set the up direction exactly to +{axis} (the camera keeps its view direction)")
                    b.clicked.connect(lambda _=False, i=i: self._set_up(i))
                    row.addWidget(b)
            if keyed:
                self.marks.append(KeyMark({"pos": "position", "up": "up direction"}.get(name, name)))
            self.form.addRow(name, marked(row, self.marks[-1] if keyed else None))

    def set_state(self, state, on_key=False):
        self._updating = True
        for mark in self.marks:
            mark.set_state(on_key)
        for name, boxes in self.boxes.items():  # up as typed: Camera3d orthogonalises it to the view direction
            for b, x in zip(boxes, getattr(state, name)):
                b.setValue(float(x))
        self._updating = False

    def _edited(self, name, i, x):
        """One number typed: only it changes, the others are not rounded to what is displayed."""
        if self._updating:
            return
        v = getattr(self.owner.live, name).copy()
        v[i] = x
        if name == "up" and np.linalg.norm(v) < 1e-12:
            return  # transient (0, 0, 0) while typing
        setattr(self.owner.live, name, v)
        self.owner.live_changed()
        self.owner.commit()

    def _set_up(self, axis):
        st = self.owner.live
        up = np.zeros(3)
        up[axis] = 1.0
        if abs(st.basis()[0] @ up) > 0.999:
            self.ed.statusBar().showMessage("the camera looks along this axis: pick another up direction", 4000)
            return
        st.up = up
        self.owner.live_changed()
        self.owner.commit()


class CameraLength(QtWidgets.QDoubleSpinBox):
    """
    A length of the live camera in the display unit, changed by moving the camera along its line
    of sight: name is "distance" (to the target) or "frame_height", the scale of an orthographic
    camera, shown in place of the fov and the distance, which mean nothing else then.
    ed: the Editor (units); owner: the mode, whose live camera it edits.
    """

    TIPS = {
        "distance": "distance from the camera to its target (wheel)",
        "frame_height": "height of the picture (wheel): the scale of an orthographic view",
    }

    def __init__(self, ed, owner, name):
        super().__init__()
        self._updating = False
        self.ed, self.owner, self.name = ed, owner, name
        self.setKeyboardTracking(False)
        self.setToolTip(self.TIPS[name])
        self.valueChanged.connect(self._edited)

    def set_state(self, state):
        self._updating = True
        unit, _, per_code = self.ed.length_factors()
        x = getattr(state, self.name)
        set_length_spin(self, x, 1e-3 * x, 1e3 * x, unit, per_code)
        self.setSingleStep(0.05 * x * per_code)
        self._updating = False

    def _edited(self, value):
        if self._updating:
            return
        st = self.owner.live
        st.dolly(value / self.ed.length_factors()[2] / getattr(st, self.name))
        self.owner.live_changed()
        self.owner.commit()


class OverlaysBox(Section):
    """
    The marks drawn over the picture (render/overlays.py), in a look: a section per overlay, its checkbox
    and its options. Shared by the movie editor and the view mode; they edit get_look() (the
    owner may have replaced it since set_look) and call on_edit(). author: whose watermark it is
    (gui/author.py), told of the ones entered.
    """

    NAMES = {  # overlay -> (checkbox text, tip)
        "time": ("time", "the simulation time"),
        "watermark": ("watermark", "who made the picture: a text, then a ©"),
        "scale_bar": ("scale bar", "a round length in the display unit; in perspective, exact on the plane through the target"),
        "colorbar": ("colorbars", "the colour range of each layer drawn, in the display units"),
    }

    def __init__(self, on_edit, get_look, author, place):
        super().__init__("Overlays", f"{place}/overlays", "what is written over the picture, in the renders and the instant views")
        self._updating = False
        self.on_edit, self.get_look, self.author = on_edit, get_look, author
        lay = QtWidgets.QVBoxLayout(self.body)
        lay.setContentsMargins(12, 6, 0, 6)  # apart from the header above, and the section below
        lay.setSpacing(2)
        self.rows = {}  # overlay -> {"show", "size", "anchor", "orientation", "opacity"}
        for name in DEFAULT_OVERLAYS:
            text, tip = self.NAMES[name]
            section = Section(text, f"{place}/overlays/{name}", tip, checkable=True, inner=True)
            show = section.check
            size, opacity = dspin(4, 400, 0, 2, " px"), dspin(0.0, 1.0, 2, 0.05)
            size.setToolTip("height in pixels of a 1080 px tall frame (scaled with the output height)")
            anchor = QtWidgets.QComboBox()
            anchor.addItems(ANCHORS)
            orientation = QtWidgets.QComboBox()
            orientation.addItems(ORIENTATIONS)
            orientation.setToolTip("vertical: its texts read upwards")
            form = QtWidgets.QFormLayout(section.body)
            if name == "watermark":
                self.text = self._watermark_text()
                form.addRow("text", self.text)
            form.addRow("size", size)
            form.addRow("position", anchor)
            form.addRow("orientation", orientation)
            form.addRow("opacity", opacity)
            lay.addWidget(section)
            self.rows[name] = {"show": show, "size": size, "anchor": anchor, "orientation": orientation, "opacity": opacity}
            show.toggled.connect(lambda x, n=name: self._edit(n, "show", x))
            size.valueChanged.connect(lambda x, n=name: self._edit(n, "size", x))
            anchor.currentTextChanged.connect(lambda x, n=name: self._edit(n, "anchor", x))
            orientation.currentTextChanged.connect(lambda x, n=name: self._edit(n, "orientation", x))
            opacity.valueChanged.connect(lambda x, n=name: self._edit(n, "opacity", x))

    def _watermark_text(self):
        """The line where the watermark's text is entered."""
        text = QtWidgets.QLineEdit()
        text.setPlaceholderText("no watermark")
        text.setToolTip("your name, group, ...: a © is added at its end")
        text.editingFinished.connect(self._sign)
        text.returnPressed.connect(text.clearFocus)
        return text

    def _sign(self):
        """The watermark's text was entered: remembered for the next looks."""
        text = self.text.text().strip()
        self.text.setModified(False)
        if self._updating or text == self.get_look()["overlays"]["watermark"]["text"]:
            return
        self.author.remember(text)
        self._edit("watermark", "text", text)

    def _show_watermark(self, look):
        text = look["overlays"]["watermark"]["text"]
        if self.text.text() != text and not (self.text.hasFocus() and self.text.isModified()):  # (not while typing)
            self.text.setText(text)

    def set_look(self, look):
        self._updating = True
        self._show_watermark(look)
        for name, r in self.rows.items():
            opts = look["overlays"][name]
            r["show"].setChecked(bool(opts["show"]))
            r["size"].setValue(opts["size"])
            r["anchor"].setCurrentText(opts["anchor"])
            r["orientation"].setCurrentText(opts["orientation"])
            r["opacity"].setValue(opts["opacity"])
        self._updating = False
        self._summarize(look)

    def _edit(self, name, option, value):
        if self._updating:
            return
        opts = self.get_look()["overlays"][name]
        opts[option] = value
        if name == "watermark" and option == "show" and value and not opts["text"]:
            opts["text"] = self.author.name()  # nothing to show yet: signed by the author
            self._show_watermark(self.get_look())
        self._summarize(self.get_look())
        self.on_edit()

    def _summarize(self, look):
        self.set_summary(", ".join(self.NAMES[n][0] for n in self.rows if look["overlays"][n]["show"]) or "none")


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

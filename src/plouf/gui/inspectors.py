# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Camera and movie & look panels, orbit and render dialogs."""

import math
import os

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from ..constants import SINK_MODES
from ..data.quantities import label as range_label
from ..path.camera import cmap_weights
from ..path.track import METHODS
from ..path.campath import DEFAULT_LAYER_LOOK, DEFAULT_OVERLAYS, layer_at, layer_look
from ..render.overlays import ANCHORS, ORIENTATIONS
from .section import Section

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
    """Panel title of a layer: "gas" -> "Gas", "dust/0" -> "Dust 0"."""
    return name.replace("/", " ")[:1].upper() + name.replace("/", " ")[1:]


class LookPanels(QtWidgets.QWidget):
    """
    What is drawn (shared by the movie editor and the view mode): a section per layer the dumps
    have that plouf can draw, and the sinks'; its checkbox draws it. place: the mode's name
    ("view", "movie"), for what the sections remember.

    A column layer's section: its log Σ range (a per-key value: on the camera state, the gas's
    being state.clim; with an Auto button for the gas), its colormap and (more) its opacity. The
    sinks': the sink look (SinkLook), and the per-key star exposure and extinction.

    keyed (the movie editor): the colormap and the opacity each have a "key" checkbox:
    unticked the control edits the movie's default (the look), ticked it sets the value at
    this key (state.layers). Without keys (the view mode) they edit the look.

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
        self.key_label = QtWidgets.QLabel()
        self.key_label.setTextFormat(Qt.TextFormat.RichText)
        self.key_label.setWordWrap(True)
        self.key_label.setVisible(keyed)
        lay.addWidget(self.key_label)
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
        self.sink_look.form.addRow("star exposure", self.expo)
        self.sink_look.more_form.addRow("star extinction ×", self.ext)
        self.expo.valueChanged.connect(lambda x: self._state_edit(lambda st: setattr(st, "exposure", x)))
        self.ext.valueChanged.connect(lambda x: self._state_edit(lambda st: setattr(st, "extinction", x)))
        lay.addWidget(self.sink_look)
        self.names = []
        self.rows = {}  # name -> {"section", "show" (its checkbox), "lo", "hi", "cmap", "opacity", ["cmap_key", "opacity_key"]}
        self.set_layers([("gas", "sph")])

    # -- building

    def _row(self, name, kind):
        tip = f"draw the {name} layer ({kind} data): its column density, or one of its quantities"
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
            b.setToolTip(f"colour range from the {name} in view" + (" (C)" if name == "gas" else ""))
            b.clicked.connect(lambda _=False, n=name: self.auto_clim(n))
            rr.addWidget(b)
        clim_label = QtWidgets.QLabel(range_label(None, "", "log"))
        form.addRow(clim_label, rr)
        lo.setToolTip("colour range of this layer, per key (log10 of the values on a log scale)")
        r.update(lo=lo, hi=hi, clim_label=clim_label)
        cmap = QtWidgets.QComboBox()
        cmap.addItems(CMAPS)
        opacity = dspin(0.0, 1.0, 2, 0.05)
        opacity.setToolTip("over the layers drawn before it: opacity x its colormap position (its faint parts let them show)")
        r.update(cmap=cmap, opacity=opacity)
        for form_, key, w, label in ((form, "cmap", cmap, "colormap"), (more, "opacity", opacity, "opacity")):
            if self.keyed:
                kb = QtWidgets.QCheckBox("key")
                kb.setToolTip(f"ticked: this key sets the {label} (fading from the previous key's over the segment);\n"
                              f"unticked: the movie's {label}, for every key that does not set its own")  # fmt: skip
                row = QtWidgets.QHBoxLayout()
                row.addWidget(w, 1)
                row.addWidget(kb)
                form_.addRow(label, row)
                kb.toggled.connect(lambda on, n=name, k=key: self._key_toggled(n, k, on))
                r[f"{key}_key"] = kb
            else:
                form_.addRow(label, w)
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

    def set_layers(self, layers, quantities=None):
        """
        The column layers offered (another set of dumps): rows kept by name, new ones made,
        gone ones removed; quantities: {name: [(quantity, unit)]} each can be drawn as.
        """
        names = [name for name, _ in layers]
        if quantities is not None and quantities != self.quantities:
            self.quantities = dict(quantities)
            for name, r in self.rows.items():
                self._fill_quantities(name, r["quantity"])
            if self.look is not None:
                self.set_look(self.look, self.state)
        if names == self.names:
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
        for name in names:
            self.panels.addWidget(self.rows[name]["section"])  # in the layers' order, before the sinks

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
            for k in ("cmap", "opacity"):
                own = self.keyed and k in kv
                if self.keyed:
                    r[f"{k}_key"].setChecked(own)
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
        self.sink_look.form.setRowVisible(self.expo, stars)
        self.sink_look.more_form.setRowVisible(self.ext, stars)
        if self.keyed:
            self.key_label.setText(
                f"<span style='color:#ffd23c'>◆ keyframe {key + 1}</span>: Σ ranges, star exposure and the values ticked "
                "<i>key</i> are this key's" if key is not None
                else "<span style='color:#999'>Σ ranges, star exposure and values ticked <i>key</i> are per key: "
                "they are keyed with the camera (K)</span>"
            )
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
        r = self.rows[name]
        return r["cmap"].currentText() if k == "cmap" else r["opacity"].value()

    def _value_edited(self, name, k):
        r = self.rows[name]
        if self.keyed and r[f"{k}_key"].isChecked():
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
            if "sink" in methods:
                hint = f"click a star / core, or the gas for {what}" if what else "click a star / core"
            else:
                hint = f"click the gas for {what}" if what else "nothing to follow (sinks not drawn)"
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


class CameraInspector(QtWidgets.QGroupBox):
    def __init__(self, ed):
        super().__init__("Camera")
        self.ed = ed
        lay = self.form = QtWidgets.QFormLayout(self)
        lay.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.header = QtWidgets.QLabel()
        lay.addRow(self.header)
        self.vectors = CameraVectors(ed, ed, lay)
        self.vec = self.vectors.boxes
        self.fov = dspin(1, 150, 2, 1, "°")
        self.dump = dspin(0, 1e5, 2, 1)
        self.dump_label = QtWidgets.QLabel()
        for w in (self.fov, self.dump):
            w.valueChanged.connect(self._edited)
        lay.addRow("fov (vertical)", self.fov)
        self.frame_height = CameraLength(ed, ed, "frame_height")
        lay.addRow("frame height", self.frame_height)
        drow = QtWidgets.QHBoxLayout()
        drow.addWidget(self.dump)
        drow.addWidget(self.dump_label, 1)
        lay.addRow("dump index", drow)
        self.ease = QtWidgets.QCheckBox("ease: the camera comes to rest at this key")
        self.ease.setToolTip(
            "zero velocity at this keyframe: the camera slows down into it and starts again from rest\n"
            "(typically the first and last keys of a shot)"
        )
        self.ease.toggled.connect(self._edited)
        lay.addRow("motion", self.ease)
        self.modes = CameraModes(ed, "; switched at this key")
        lay.addRow("view", self.modes)

        btns = QtWidgets.QHBoxLayout()
        for text, fn in (
            ("◆ Key (K)", ed.key_current),
            ("Delete key", lambda: ed.delete_key(ed.key_index())),
            ("Level horizon", self._level),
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
        self.vectors.set_state(st)
        self.fov.setValue(st.fov)
        self.dump.setMaximum(max(len(ed.path.dumps) - 1, 0))
        self.dump.setValue(st.dump)
        if ed.path.dumps:
            self.dump_label.setText(os.path.basename(ed.path.dumps[ed.path.dump_index(st)]))
        self.ease.setChecked(st.ease)
        self.modes.set_state(st)
        self.frame_height.set_state(st)
        self.form.setRowVisible(self.frame_height, st.ortho)
        self.form.setRowVisible(self.fov, not st.ortho)
        self._updating = False

    def _edited(self):
        if self._updating:
            return
        # only the edited field: the others would be rounded to the displayed decimals
        st = self.ed.live
        w = self.sender()
        if w is self.fov:
            st.fov = w.value()
        elif w is self.dump:
            self.ed.path.move_dump(st, w.value())  # a following camera moves with its sink
        elif w is self.ease:
            st.ease = w.isChecked()
        self.ed.live_changed(from_inspector=True)
        self.ed.commit()


class CameraVectors:
    """
    The camera's position, target and up vector [code units], as rows added to a camera panel's
    form (both modes). ed: the Editor; owner: the mode, whose live camera they edit.
    """

    def __init__(self, ed, owner, form):
        self._updating = False
        self.ed, self.owner = ed, owner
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
            form.addRow(name, row)

    def set_state(self, state):
        self._updating = True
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
        "distance": "distance from the camera to its target",
        "frame_height": "height of the picture (wheel, + / -): the scale of an orthographic view",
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


class CameraModes(QtWidgets.QWidget):
    """
    How the camera draws (the movie editor's; the view mode has them in frame.ViewTools): orthographic or in
    perspective, a slice or whole columns. owner: the mode (set_ortho, set_slice on its live
    camera); note: added to the tips.
    """

    def __init__(self, owner, note=""):
        super().__init__()
        self._updating = False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ortho = QtWidgets.QCheckBox("orthographic: parallel lines of sight")
        self.ortho.setToolTip("the view from infinity: an object has the same size at any depth, lengths are exact\n"
                              f"everywhere; what is at the target keeps its size{note}")  # fmt: skip
        self.slice = QtWidgets.QCheckBox("slice: the plane through the target")
        self.slice.setToolTip("draw the layers on the plane through the target facing the camera (their density, or\n"
                              f"quantity, there), with the sinks near it; the colour ranges are refitted{note}")  # fmt: skip
        self.ortho.toggled.connect(lambda on: None if self._updating else owner.set_ortho(on))
        self.slice.toggled.connect(lambda on: None if self._updating else owner.set_slice(on))
        lay.addWidget(self.ortho)
        lay.addWidget(self.slice)

    def set_state(self, state):
        self._updating = True
        self.ortho.setChecked(state.ortho)
        self.slice.setChecked(state.slice)
        self._updating = False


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


class MovieInspector(QtWidgets.QWidget):
    """The movie editor's right panel: the movie (duration, fps, sizes), then what is drawn (LookPanels, OverlaysBox)."""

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
        self.look_panels = self.layer_look = LookPanels(self._panel_edited, lambda: ed.path.look, lambda: ed.live,
                                                        keyed=True, auto_clim=ed.auto_clim, first_shown=ed.first_shown,
                                                        set_quantity=ed.set_quantity, display=ed.layer_display,
                                                        lengths=ed.length_factors, place="movie")  # fmt: skip
        self.overlays = OverlaysBox(self._edited, lambda: ed.path.look, ed.author, "movie")
        self.sink_look = self.look_panels.sink_look
        # shortcuts to the sink controls
        sl = self.sink_look
        self.sinks, self.star_racc, self.core_r = sl.mode, sl.thr, sl.radius
        self.psf, self.spike, self.glow = sl.psf, sl.spike, sl.glow
        self.checks = sl.checks
        self.grid = QtWidgets.QCheckBox("thirds grid")
        self.grid.toggled.connect(self._grid)
        for w in (self.duration, self.fps):
            w.valueChanged.connect(self._edited)
        for w in (self.res, self.prev):
            w.currentIndexChanged.connect(self._edited)
        lay.addRow("duration", self.duration)
        lay.addRow("fps", self.fps)
        lay.addRow("output", self.res)
        lay.addRow("preview width", self.prev)
        lay.addRow(self.grid)
        outer.addWidget(box)
        outer.addWidget(self.look_panels)
        outer.addWidget(self.overlays)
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
        self.overlays.set_look(path.look)
        self.core_r.setSpecialValueText(ed.disc_radius_hint(path.look))
        self._updating = False
        self.refresh_state()

    def refresh_state(self):
        """The panels of the layers with the live camera's per-key values (called when it changes)."""
        ed = self.ed
        self.look_panels.set_layers(ed.dump_layers(), ed.dump_quantities())
        self.look_panels.set_look(ed.path.look, ed.live, ed.key_index())
        self.core_r.setSpecialValueText(ed.disc_radius_hint(ed.path.look))

    def _panel_edited(self, what):
        ed = self.ed
        if what == "state":  # a per-key value: the live camera (the key under the playhead)
            ed.live_changed(from_inspector=True)
            ed.commit()
            return
        self._edited()

    def _edited(self):
        if self._updating:
            return
        ed = self.ed
        path = ed.path
        path.duration = self.duration.value()
        path.fps = self.fps.value()
        path.resolution = RESOLUTIONS[self.res.currentText()]
        ed.preview_width = int(self.prev.currentText())
        self.core_r.setSpecialValueText(ed.disc_radius_hint(path.look))
        path.invalidate()
        ed.path_edited()
        ed.commit()
        self.refresh_state()  # the panels of the ticked layers, the controls of the sink mode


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

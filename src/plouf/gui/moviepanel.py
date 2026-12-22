# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The movie editor's side panel. First what makes a movie: the camera, the keyframe under the playhead, the
movie itself; then what the camera follows, what is drawn, the overlays (inspectors.py, as in the view mode).
"""

import os

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from .inspectors import CameraPanel, KeyMark, LookPanels, OverlaysBox, TrackingPanel, dspin, marked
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


class KeyframePanel(Section):
    """What the playhead is on (a key, whose values are then edited, or between them), the dump shown there and how the camera passes."""

    def __init__(self, ed):
        super().__init__("Keyframe", "movie/keyframe", "the keyframe under the playhead: when it is on one, every edit is that key's", opened=True)
        self.ed = ed
        self._updating = False
        form = QtWidgets.QFormLayout(self.body)
        self.status = QtWidgets.QLabel()
        form.addRow(self.status)
        self.dump = dspin(0, 1e5, 2, 1)
        self.dump.setToolTip("the simulation dump shown here (index; between the keys it goes from one's to the next's)")
        self.dump.valueChanged.connect(self._dump_edited)
        self.dump_name = QtWidgets.QLabel()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.dump)
        row.addWidget(self.dump_name, 1)
        self.ease = QtWidgets.QCheckBox("ease: comes to rest at this key")
        self.ease.setToolTip(
            "zero velocity at this keyframe: the camera slows down into it and starts again from rest\n"
            "(typically the first and last keys of a shot)"
        )
        self.ease.toggled.connect(self._ease_edited)
        self.marks = [KeyMark("dump"), KeyMark("ease")]
        form.addRow("dump index", marked(row, self.marks[0]))
        form.addRow("motion", marked(self.ease, self.marks[1]))
        row = QtWidgets.QHBoxLayout()
        self.key_button, self.delete_button = QtWidgets.QPushButton("◆ Key (K)"), QtWidgets.QPushButton("Delete key")
        for b, fn in ((self.key_button, ed.key_current), (self.delete_button, lambda: ed.delete_key(ed.key_index()))):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b)
        form.addRow(row)

    def refresh(self):
        ed = self.ed
        i, n = ed.key_index(), len(ed.path.keyframes)
        if i is not None:
            what, colour, hint = f"◆ {i + 1} / {n}", "#ffd23c", f"t = {ed.path.keyframes[i].t:.3f} s"
        elif ed.live_dirty:
            what, colour, hint = "● not keyed", "#ff6e5a", "K: key this camera here"
        else:
            what, colour, hint = "between keys" if n else "no key yet", "#999", "edit, then K to key it"
        self.status.setText(f"<b style='color:{colour}'>{what}</b> · {hint}")
        self.set_summary(what)
        self._updating = True
        self.dump.setMaximum(max(len(ed.path.dumps) - 1, 0))
        self.dump.setValue(ed.live.dump)
        self.dump_name.setText(os.path.basename(ed.path.dumps[ed.path.dump_index(ed.live)]) if ed.path.dumps else "")
        self.ease.setChecked(ed.live.ease)
        for mark in self.marks:
            mark.set_state(i is not None)
        self.delete_button.setEnabled(i is not None)
        self._updating = False

    def _dump_edited(self, x):
        if not self._updating:
            self.ed.path.move_dump(self.ed.live, x)  # a following camera moves with its sink
            self.ed.live_changed()
            self.ed.commit()

    def _ease_edited(self, on):
        if not self._updating:
            self.ed.live.ease = on
            self.ed.live_changed()
            self.ed.commit()


class MoviePanel(QtWidgets.QWidget):
    """The side panel of the movie editor. What a key holds is marked ◆ (KeyMark)."""

    def __init__(self, ed):
        super().__init__()
        self.ed = ed
        self._updating = False
        self.keyframe = KeyframePanel(ed)
        self.look_panels = LookPanels(self._panel_edited, lambda: ed.path.look, lambda: ed.live,
                                      keyed=True, auto_clim=ed.auto_clim, first_shown=ed.first_shown,
                                      set_quantity=ed.set_quantity, display=ed.layer_display,
                                      lengths=ed.length_factors, place="movie")  # fmt: skip
        self.sink_look = self.look_panels.sink_look
        self.camera = CameraPanel(ed, ed, "movie", keyed=True, opened=True)
        level = QtWidgets.QPushButton("Level horizon")
        level.setToolTip("remove the roll: +Z upwards")
        level.clicked.connect(self._level)
        self.camera.form.addRow(level)
        self.tracking = TrackingPanel(ed, ed, lambda: ed.path.look, "movie")
        self.overlays = OverlaysBox(self._edited, lambda: ed.path.look, ed.author, "movie")
        self.movie = self._movie_section()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        for w in (self.camera, self.keyframe, self.movie, self.tracking, self.look_panels, self.overlays):
            lay.addWidget(w)
        lay.addStretch(1)

    def _movie_section(self):
        section = Section("Movie", "movie/movie", "the movie rendered: its duration, fps and size; the size of the previews", opened=True)
        self.duration = dspin(0.1, 3600, 2, 1, " s")
        self.fps = dspin(1, 240, 2, 1)
        self.res = QtWidgets.QComboBox()
        self.res.addItems(list(RESOLUTIONS))
        self.prev = QtWidgets.QComboBox()
        self.prev.addItems([str(w) for w in PREVIEW_WIDTHS])
        self.grid = QtWidgets.QCheckBox("thirds grid")
        self.grid.toggled.connect(self._grid)
        for w in (self.duration, self.fps):
            w.valueChanged.connect(self._edited)
        for w in (self.res, self.prev):
            w.currentIndexChanged.connect(self._edited)
        form = QtWidgets.QFormLayout(section.body)
        form.addRow("duration", self.duration)
        form.addRow("fps", self.fps)
        form.addRow("output", self.res)
        form.addRow("preview width", self.prev)
        form.addRow(self.grid)
        return section

    def _level(self):
        self.ed.live.level()
        self.ed.live_changed()
        self.ed.commit()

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
        self._updating = False
        self.movie.set_summary(f"{path.duration:g} s · {path.fps:g} fps · {res[0]}×{res[1]}")
        self.keyframe.refresh()
        self.look_panels.set_layers(ed.dump_layers(), ed.dump_quantities(), ed.layer_titles())
        self.sink_look.setVisible(ed.has_sinks())
        self.look_panels.set_look(path.look, ed.live, ed.key_index())
        self.sink_look.radius.setSpecialValueText(ed.disc_radius_hint(path.look))
        self.camera.set_state(ed.live, ed.key_index() is not None)
        self.tracking.refresh()
        self.overlays.set_look(path.look)

    def _panel_edited(self, what):
        if what == "state":  # a per-key value: the live camera (the key under the playhead)
            self.ed.live_changed()
            self.ed.commit()
        else:
            self._edited()

    def _edited(self):
        """The movie's settings or its look edited."""
        if self._updating:
            return
        ed = self.ed
        path = ed.path
        path.duration = self.duration.value()
        path.fps = self.fps.value()
        path.resolution = RESOLUTIONS[self.res.currentText()]
        ed.preview_width = int(self.prev.currentText())
        path.invalidate()
        ed.path_edited()
        ed.commit()

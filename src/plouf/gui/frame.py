# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The frame of a mode's page: tools on top, the view, a bar for the time under it, and the side
panel (sections, gui/section.py) at the full height on the right.
"""

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QPointF, Qt

from .inspectors import CameraLength, dspin
from .qtutil import AXIS_COLORS

# views along an axis, by their key: name, side of the target the camera is on, its up, and the
# simulation axes seen rightwards and upwards
AXIS_VIEWS = {
    "1": ("Front", (0, -1, 0), (0, 0, 1), "XZ"),
    "3": ("Side", (1, 0, 0), (0, 0, 1), "YZ"),
    "7": ("Top", (0, 0, 1), (0, 1, 0), "XY"),
}
STYLE = """
QToolButton { color: palette(button-text); background: #3a3b46; border: 1px solid #50515e; border-radius: 4px; padding: 5px 12px; font-size: 11pt; }
QToolButton[main="true"] { background: #474957; border-color: #6a6c7e; padding: 3px 10px; font-size: 11pt; font-weight: bold; }
QToolButton:hover { background: #565869; }
QToolButton:checked { background: #1f3f73; border: 2px solid #7fb0ff; color: white; }
QToolButton:disabled { color: #80808a; }
QToolButton:checked:disabled { background: #34456a; color: #b4bccc; }
QToolButton::menu-indicator { image: none; }
"""  # (checked: dark enough for the icons' colours)
ICON = QtCore.QSize(37, 26)  # (some room before the text)


def axis_view_of(state):
    """The key in AXIS_VIEWS of the view a camera has, None if it is not along an axis."""
    _, right, up = state.basis()
    for key, (_, _, _, axes) in AXIS_VIEWS.items():
        h, v = ("XYZ".index(a) for a in axes)
        if right[h] > 1 - 1e-9 and up[v] > 1 - 1e-9:
            return key
    return None


def axes_icon(axes):
    """The two axes seen, rightwards and upwards, in their colours."""
    k = 3  # drawn larger: sharp on any screen
    pix = QtGui.QPixmap(ICON * k)
    pix.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.scale(k, k)
    font = p.font()
    font.setPixelSize(10)
    font.setBold(True)
    p.setFont(font)
    o, length = QPointF(5, 20), 14
    for name, d, label in ((axes[0], QPointF(length, 0), QPointF(length + 8, 0)), (axes[1], QPointF(0, -length), QPointF(8, 1 - length))):
        col = QtGui.QColor(*AXIS_COLORS[name])
        p.setPen(QtGui.QPen(col, 2))
        end = o + d
        p.drawLine(o, end - d * 0.2)
        side = QPointF(d.y(), d.x()) * 0.2
        p.setBrush(col)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QtGui.QPolygonF([end + d * 0.12, end - d * 0.25 + side, end - d * 0.25 - side]))
        p.setPen(col)
        box = QtCore.QRectF(p.fontMetrics().tightBoundingRect(name.lower()))  # centred as drawn: the tail of a y stays inside
        p.drawText(o + label - box.center(), name.lower())
    p.end()
    icon = QtGui.QIcon()
    icon.addPixmap(pix)
    return icon


def band(widget):
    """Give a bar of the frame its background, the one of the sections' headers."""
    widget.setAutoFillBackground(True)
    widget.setBackgroundRole(QtGui.QPalette.ColorRole.Button)


def build_frame(page, tools, view, bar, panel):
    """Lay out a mode's page; returns the scroll area of its panel (as wide as the panel needs)."""
    scroll = QtWidgets.QScrollArea()
    scroll.setWidget(panel)
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    scroll.setFixedWidth(panel.sizeHint().width() + 24)
    band(tools)
    band(bar)
    grid = QtWidgets.QGridLayout(page)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(0)
    grid.addWidget(tools, 0, 0, 1, 2)
    grid.addWidget(view, 1, 0)
    grid.addWidget(bar, 2, 0)
    grid.addWidget(scroll, 1, 1, 2, 1)
    grid.setColumnStretch(0, 1)
    grid.setRowStretch(1, 1)
    return scroll


class ViewTools(QtWidgets.QWidget):
    """
    The tools of a view: where the camera looks from (first of all: the axis views, lit when the
    camera is on one), how it draws, its fov and distance (orthographic: the frame height), what
    is saved. ed: the Editor; owner: the mode (axis_view, recentre, set_ortho, set_slice on its
    own live camera).
    """

    def __init__(self, ed, owner):
        super().__init__()
        self._updating = False
        self.owner = owner
        self.setStyleSheet(STYLE)
        self._row = QtWidgets.QHBoxLayout(self)
        self._row.setContentsMargins(8, 6, 8, 6)
        self._row.setSpacing(6)
        self.axis_views = {}
        for key, (text, side, _, axes) in AXIS_VIEWS.items():
            a = next(i for i, x in enumerate(side) if x)
            tip = f"look from {'+' if side[a] > 0 else '-'}{'XYZ'[a]}: {axes[0].lower()} to the right, {axes[1].lower()} up ({key})"
            b = self.axis_views[key] = self._button(text, tip, lambda _=False, k=key: owner.axis_view(k))
            b.setProperty("main", "true")
            b.setCheckable(True)
            b.setIcon(axes_icon(axes))
            b.setIconSize(ICON)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._row.addSpacing(18)
        self._button("Recentre", "target the centre of the gas (O)", lambda: owner.recentre())
        self._row.addSpacing(18)
        self.ortho = self._toggle("Orthographic", owner.set_ortho,
                                  "parallel lines of sight, the view from infinity: an object has the same size at any depth,\n"
                                  "lengths are exact everywhere; what is at the target keeps its size")  # fmt: skip
        self.slice = self._toggle("Slice", owner.set_slice,
                                  "draw the layers on the plane through the target facing the camera (their density, or\n"
                                  "quantity, there), with the sinks near it; the colour ranges are refitted")  # fmt: skip
        self._row.addSpacing(18)
        self.fov = dspin(1, 150, 1, 1, "°")
        self.fov.setToolTip("vertical field of view (wheel, + / -)")
        self.fov.valueChanged.connect(self._fov_edited)
        self.dist = CameraLength(ed, owner, "distance")
        self.frame_height = CameraLength(ed, owner, "frame_height")
        self._perspective = self._field("fov", self.fov, 74) + self._field("distance", self.dist, 108)
        self._parallel = self._field("frame height", self.frame_height, 108)
        for w in self._parallel:
            w.hide()  # one or the other (set_state): the window is not made wide enough for both
        self._row.addStretch(1)
        self.save = self._button("Save ▾", "write what is shown in a file")
        self.save.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.save.setMenu(QtWidgets.QMenu(self.save))

    def _button(self, text, tip, fn=None):
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the keys stay the view's
        if fn is not None:
            b.clicked.connect(fn)
        self._row.addWidget(b)
        return b

    def _field(self, text, spin, width):
        label = QtWidgets.QLabel(text)
        spin.setFixedWidth(width)
        spin.setMinimumHeight(28)
        self._row.addWidget(label)
        self._row.addWidget(spin)
        return [label, spin]

    def _fov_edited(self, value):
        if self._updating:
            return
        self.owner.live.fov = value
        self.owner.live_changed()
        self.owner.commit()

    def _toggle(self, text, fn, tip):
        b = self._button(text, tip)
        b.setCheckable(True)
        b.toggled.connect(lambda on: None if self._updating else fn(on))
        return b

    def set_state(self, state):
        self._updating = True
        self.ortho.setChecked(state.ortho)
        self.slice.setChecked(state.slice)
        self.fov.setValue(state.fov)
        self.dist.set_state(state)
        self.frame_height.set_state(state)
        for w in self._perspective:
            w.setVisible(not state.ortho)
        for w in self._parallel:
            w.setVisible(state.ortho)
        now = axis_view_of(state)
        for key, b in self.axis_views.items():
            b.setChecked(key == now)
        self._updating = False

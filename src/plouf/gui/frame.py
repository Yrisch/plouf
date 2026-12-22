# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The frame of a mode's page: tools on top, the view, a bar for the time under it, and the side
panel (sections, gui/section.py) at the full height on the right, which can be resized and hidden.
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


def build_frame(page, tools, view, bar, panel, key):
    """Lay out a mode's page; returns its SideSplit (the panel's width and whether it is shown, remembered under key)."""
    band(tools)
    band(bar)
    left = QtWidgets.QWidget()
    col = QtWidgets.QVBoxLayout(left)
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(0)
    col.addWidget(view, 1)
    col.addWidget(bar)
    side = SideSplit(left, panel, key)
    lay = QtWidgets.QVBoxLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(tools)
    lay.addWidget(side, 1)
    return side


class SideHandle(QtWidgets.QSplitterHandle):
    """The edge of the side panel: dragged, it resizes it; clicked, it hides or shows it."""

    def __init__(self, split):
        super().__init__(Qt.Orientation.Horizontal, split)
        self._from = None  # where it was pressed, None once dragged
        self.setToolTip("click: hide or show the panel; drag: resize it")

    def mousePressEvent(self, ev):
        self._from = ev.globalPosition()
        self.splitter().drag_started()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._from is not None and (ev.globalPosition() - self._from).manhattanLength() < 4:
            return  # maybe a click
        self._from = None
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        if self._from is not None:
            self.splitter().show_panel(not self.splitter().panel_shown)

    def enterEvent(self, ev):
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        hot = self.underMouse()
        p.fillRect(self.rect(), QtGui.QColor(70, 72, 84) if hot else self.palette().button().color())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(235, 235, 240) if hot else QtGui.QColor(200, 200, 212))
        x, y, d = self.width() / 2, self.height() / 2, 3 if self.splitter().panel_shown else -3  # the way the panel goes
        p.drawPolygon(QtGui.QPolygonF([QPointF(x - d, y - 7), QPointF(x + d, y), QPointF(x - d, y + 7)]))


class SideSplit(QtWidgets.QSplitter):
    """A mode's view and its side panel, scrolled, on the right: resized and hidden by its edge (SideHandle)."""

    WIDEST = 800  # px of the panel

    def __init__(self, left, panel, key):
        super().__init__(Qt.Orientation.Horizontal)
        self._key = f"panel/{key}"
        self.setHandleWidth(10)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidget(panel)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        narrowest = panel.sizeHint().width() + 24  # all of it, with the scroll bar
        self.scroll.setMinimumWidth(narrowest)
        self.scroll.setMaximumWidth(self.WIDEST)
        self.addWidget(left)
        self.addWidget(self.scroll)
        self.setCollapsible(0, False)
        settings = self._settings()
        self.panel_width = min(max(settings.value(f"{self._key}/width", narrowest, type=int), narrowest), self.WIDEST)
        self._width_before = self.panel_width  # when its edge was taken
        self.panel_shown = settings.value(f"{self._key}/shown", True, type=bool)
        self.splitterMoved.connect(self._dragged)

    @staticmethod
    def _settings():
        return QtCore.QSettings("plouf", "plouf")

    def createHandle(self):
        return SideHandle(self)

    def show_panel(self, on=True):
        self.panel_shown = bool(on)
        self._settings().setValue(f"{self._key}/shown", self.panel_shown)
        self._apply()

    def _apply(self):
        w = self.panel_width if self.panel_shown else 0
        self.setSizes([max(self.width() - self.handleWidth() - w, 1), w])
        self.handle(1).update()

    def drag_started(self):
        self._width_before = self.panel_width

    def _dragged(self, *_):
        w = self.sizes()[1]
        self.panel_shown = w > 0  # (dragged to the edge of the window: hidden, to come back as wide as it was)
        self.panel_width = w if w > 0 else self._width_before
        self._settings().setValue(f"{self._key}/shown", self.panel_shown)
        self._settings().setValue(f"{self._key}/width", self.panel_width)
        self.handle(1).update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._apply()  # the view takes the change, not the panel


class BarButton(QtWidgets.QPushButton):
    """
    A button of the bar under the view. Its symbols are drawn, not written: whole and the same whatever the fonts.
    symbols: any of ▶ ◀ ◆ ⏸ and | side by side.
    """

    WIDTHS = {"▶": 9, "◀": 9, "◆": 11, "⏸": 9, "|": 4}  # px

    def __init__(self, symbols):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space is a shortcut of the mode, not "press the button"
        self.show_symbols(symbols)

    def show_symbols(self, symbols):
        self.symbols = symbols
        self.setFixedSize(max(42, self._length() + 18), 26)
        self.update()

    def _length(self):
        return sum(self.WIDTHS[c] for c in self.symbols)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.palette().buttonText())
        x, y = (self.width() - self._length()) / 2, self.height() / 2
        for c in self.symbols:
            w = self.WIDTHS[c]
            if c == "|":
                p.drawRect(QtCore.QRectF(x + 1, y - 5, 2, 10))
            elif c == "⏸":
                for dx in (0, 5.5):
                    p.drawRect(QtCore.QRectF(x + dx, y - 5, 3.5, 10))
            else:
                a, b = x + 0.5, x + w - 0.5
                pts = {"▶": ((a, y - 5), (b, y), (a, y + 5)), "◀": ((b, y - 5), (a, y), (b, y + 5)),
                       "◆": ((a, y), (x + w / 2, y - 5), (b, y), (x + w / 2, y + 5))}[c]  # fmt: skip
                p.drawPolygon(QtGui.QPolygonF([QPointF(*q) for q in pts]))
            x += w


def bar_button(row, symbols, fn, tip):
    """A button of the bar under the view, added to its layout."""
    b = BarButton(symbols)
    b.setToolTip(tip)
    b.clicked.connect(fn)
    row.addWidget(b)
    return b


class ViewTools(QtWidgets.QWidget):
    """
    The tools of a view: where the camera looks from (first of all: the axis views, lit when the
    camera is on one), how it draws, its fov and distance (orthographic: the frame height), what
    is saved. ed: the Editor; owner: the mode, whose live camera they act on (LiveCamera).
    keys: the shortcuts of the view mode are named in the tips. Shorter where there is no room
    for all of it.
    """

    def __init__(self, ed, owner, keys=False):
        super().__init__()
        self._updating = False
        self.owner = owner
        self._at = None  # where the next button goes in the row (add_tools), None: at its end
        self._compact, self._saved = False, 0  # shortened; the width it saves [px] (_measure)
        self.setStyleSheet(STYLE)
        self._row = QtWidgets.QHBoxLayout(self)
        self._row.setContentsMargins(8, 6, 8, 6)
        self._row.setSpacing(6)
        self._row.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetNoConstraint)  # minimumSizeHint: the short one
        self.axis_views = {}
        for key, (text, side, _, axes) in AXIS_VIEWS.items():
            a = next(i for i, x in enumerate(side) if x)
            tip = f"the camera looks from {'+' if side[a] > 0 else '-'}{'XYZ'[a]}: {axes[0].lower()} to the right, {axes[1].lower()} up" + (f" ({key})" if keys else "")
            b = self.axis_views[key] = self._button(text, tip, lambda _=False, k=key: owner.axis_view(k))
            b.setProperty("main", "true")
            b.setCheckable(True)
            b.setIcon(axes_icon(axes))
            b.setIconSize(ICON)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._row.addSpacing(18)
        self._button("Recentre", "target the centre of the gas" + (" (O)" if keys else ""), lambda: owner.recentre())
        self._row.addSpacing(18)
        self.ortho = self._toggle("Orthographic", owner.set_ortho,
                                  "parallel lines of sight, the view from infinity: an object has the same size at any depth,\n"
                                  "lengths are exact everywhere; what is at the target keeps its size")  # fmt: skip
        self.slice = self._toggle("Slice", owner.set_slice,
                                  "draw the layers on the plane through the target facing the camera (their density, or\n"
                                  "quantity, there), with the sinks near it; the colour ranges are refitted")  # fmt: skip
        self._row.addSpacing(18)
        self.fov = dspin(1, 150, 1, 1, "°")
        self.fov.setToolTip("vertical field of view (Ctrl+wheel)")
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
        self._measure()

    def add_tools(self, *tools):
        """The mode's own tools, before Save: (text, tip, fn) each; returns their buttons."""
        self._at = self._row.indexOf(self.save) - 1  # before the stretch
        self._row.insertSpacing(self._at, 18)
        self._at += 1
        buttons = [self._button(*t) for t in tools]
        self._at = None
        self._measure()
        return buttons

    # -- shorter where there is no room

    def _measure(self):
        w = self._row.sizeHint().width()
        self._shorten(True)
        self._saved = w - self._row.sizeHint().width()
        self._shorten(False)

    def _shorten(self, on):
        """The axis views by their picture only."""
        self._compact = on
        style = Qt.ToolButtonStyle.ToolButtonIconOnly if on else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        for b in self.axis_views.values():
            b.setToolButtonStyle(style)
        self.ortho.setText("Ortho" if on else "Orthographic")

    def _fit(self):
        full = self._row.sizeHint().width() + (self._saved if self._compact else 0)
        if (full > self.width()) != self._compact:
            self._shorten(not self._compact)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit()

    def minimumSizeHint(self):
        s = self._row.sizeHint()
        return QtCore.QSize(s.width() - (0 if self._compact else self._saved), s.height())

    def _button(self, text, tip, fn=None):
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the keys stay the view's
        if fn is not None:
            b.clicked.connect(lambda: fn())
        if self._at is None:
            self._row.addWidget(b)
        else:
            self._row.insertWidget(self._at, b)
            self._at += 1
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
        self._fit()

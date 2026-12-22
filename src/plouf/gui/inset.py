# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Two views in the room of one: the main one fills it, the other is a small window in its corner (movie editor)."""

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QPointF, Qt

MARGIN = 10  # px from the corner to the inset
FRACTIONS = (0.15, 0.6)  # width of the inset / of the whole, smallest and largest
MIN_WIDTH = 220  # px of the inset: its name and buttons
TEXTS_HEIGHT = 110  # px at the top of the main view where it writes (Viewfinder's HUD and messages)
STYLE = """
QToolButton { color: palette(button-text); background: rgba(48, 49, 58, 225); border: 1px solid #6a6c7e; border-radius: 3px; padding: 2px 7px; }
QToolButton:hover { background: #565869; }
"""


class Grip(QtWidgets.QWidget):
    """The corner of the inset, dragged to resize it: the one towards the middle of the view (set_corner)."""

    def __init__(self, parent, on_drag):
        super().__init__(parent)
        self.on_drag = on_drag  # on_drag(position in the parent)
        self.corner = (True, True)
        self.setFixedSize(18, 18)
        self.setToolTip("drag to resize")

    def set_corner(self, right, low):
        self.corner = (right, low)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor if right == low else Qt.CursorShape.SizeBDiagCursor)
        self.update()

    def mousePressEvent(self, ev):
        pass  # (not the view's under it)

    def mouseMoveEvent(self, ev):
        self.on_drag(self.mapToParent(ev.position()))

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(190, 190, 205), 1.5))
        right, low = self.corner
        at = lambda x, y: QPointF(x if right else 18 - x, y if low else 18 - y)  # noqa: E731
        for d in (4, 8, 12):
            p.drawLine(at(15, 15 - d), at(15 - d, 15))


class TitleBar(QtWidgets.QWidget):
    """Over the top of the inset, which is seen through it: its name and its buttons; dragged, it moves the inset."""

    TINT = QtGui.QColor(48, 49, 58, 120)

    def __init__(self, parent, on_drag, buttons):
        super().__init__(parent)
        self.on_drag = on_drag  # on_drag(where its top left corner goes in the parent)
        self._from = None  # where it was taken
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("drag to move")
        self.label = QtWidgets.QLabel()
        self.row = QtWidgets.QHBoxLayout(self)
        self.row.setSpacing(4)
        self.row.addWidget(self.label, 1)
        for b in buttons:
            b.setCursor(Qt.CursorShape.ArrowCursor)
            self.row.addWidget(b)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._from = ev.position()

    def mouseMoveEvent(self, ev):
        if self._from is not None:
            self.on_drag(self.mapToParent(ev.position() - self._from))

    def mouseReleaseEvent(self, ev):
        self._from = None

    def paintEvent(self, ev):
        QtGui.QPainter(self).fillRect(self.rect(), self.TINT)


class InsetViews(QtWidgets.QWidget):
    """
    main, inset: (name, widget) of the two views, which can be swapped; the inset is moved, resized, hidden
    and shown (remembered in the settings under key). The views know from hud_room = (left, right, top) the
    px taken at their top, by the inset or by its title bar, for their texts.
    """

    def __init__(self, main, inset, key):
        super().__init__()
        self._key = key
        settings = self._settings()
        self.fraction = self._within(settings.value(f"{key}/size", 0.33, type=float), *FRACTIONS)
        # where it is, 0 to 1 of the free room (left to right, top to bottom): it stays in its corner when the window is resized
        self.spot = [self._within(settings.value(f"{key}/{k}", 0.0, type=float), 0.0, 1.0) for k in "xy"]
        self.inset_shown = settings.value(f"{key}/shown", True, type=bool)
        self.views = [main, inset]
        self.setMinimumSize(320, 240)
        self.plate = QtWidgets.QWidget(self)  # the edge of the inset
        self.plate.setAutoFillBackground(True)
        self.plate.setBackgroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        for _, w in self.views:
            w.setParent(self)
            w.setMinimumSize(1, 1)
            w.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)  # (a repaint of the main one leaves the inset alone)
        self.setStyleSheet(STYLE)
        self.swap_button = self._button("Swap", "exchange the two views", self.swap)
        self.hide_button = self._button("Hide", "", lambda: self.show_inset(False))
        self.title_bar = TitleBar(self, self._move_to, (self.swap_button, self.hide_button))
        self.show_button = self._button("", "", lambda: self.show_inset(True))
        self.show_button.setParent(self)
        self.grip = Grip(self, self._resize_to)
        self._turn_grip()
        self._place()

    @staticmethod
    def _settings():
        return QtCore.QSettings("plouf", "plouf")

    @staticmethod
    def _within(x, lo, hi):
        return min(max(x, lo), hi)

    @staticmethod
    def _button(text, tip, fn):
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.clicked.connect(lambda: fn())
        return b

    def swap(self):
        self.views.reverse()
        self._place()

    def show_inset(self, on=True):
        self.inset_shown = bool(on)
        self._settings().setValue(f"{self._key}/shown", self.inset_shown)
        self._place()
        if not on:
            self.views[0][1].setFocus()

    # -- where it is

    def _box(self):
        w = min(max(round(self.fraction * self.width()), MIN_WIDTH), max(self.width() - 2 * MARGIN, 1))
        h = min(round(w * 9 / 16), max(self.height() - 2 * MARGIN, 1))
        return self._at_spot(w, h)

    def _at_spot(self, w, h):
        free = (self.width() - w - 2 * MARGIN, self.height() - h - 2 * MARGIN)
        return QtCore.QRect(*(MARGIN + round(f * max(x, 0)) for f, x in zip(self.spot, free)), w, h)

    def _set_spot(self, x, y, w, h):
        """The spot that puts the top left corner of a w x h box there, within the view."""
        for i, (at, free) in enumerate(((x, self.width() - w - 2 * MARGIN), (y, self.height() - h - 2 * MARGIN))):
            if free > 0:
                self.spot[i] = self._within((at - MARGIN) / free, 0.0, 1.0)
            self._settings().setValue(f"{self._key}/{'xy'[i]}", self.spot[i])

    def _turn_grip(self):
        self.grip.set_corner(self.spot[0] <= 0.5, self.spot[1] <= 0.5)

    def _move_to(self, corner):
        box = self._box()
        self._set_spot(corner.x(), corner.y(), box.width(), box.height())
        self._turn_grip()
        self._place()

    def _resize_to(self, corner):
        """The grip dragged there: the opposite corner of the inset stays, and its shape is kept."""
        old, (right, low) = self._box(), self.grip.corner
        x0, y0 = old.x() if right else old.x() + old.width(), old.y() if low else old.y() + old.height()
        room_w = (self.width() - x0 if right else x0) - MARGIN
        room_h = (self.height() - y0 if low else y0) - MARGIN
        w = max(abs(corner.x() - x0) if (corner.x() > x0) == right else 0,
                abs(corner.y() - y0) * 16 / 9 if (corner.y() > y0) == low else 0)  # fmt: skip
        w = min(w, room_w, room_h * 16 / 9)
        self.fraction = self._within(w / max(self.width(), 1), *FRACTIONS)
        self._settings().setValue(f"{self._key}/size", self.fraction)
        new = self._box()
        self._set_spot(x0 if right else x0 - new.width(), y0 if low else y0 - new.height(), new.width(), new.height())
        self._place()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place()

    def _place(self):
        (_, main), (name, inset) = self.views
        on = self.inset_shown
        main.setGeometry(self.rect())
        main.show()
        right, low = self.grip.corner
        self.title_bar.label.setText(name)
        self.title_bar.row.setContentsMargins(8 if low or right else 22, 3, 22 if right and not low else 4, 3)  # beside the grip
        box, bar = self._box(), self.title_bar.sizeHint().height()
        self.plate.setGeometry(box.adjusted(-1, -1, 1, 1))
        self.title_bar.setGeometry(box.x(), box.y(), box.width(), bar)
        inset.setGeometry(box)
        g = self.grip.width()
        self.grip.move(box.right() + 1 - g if right else box.left(), box.bottom() + 1 - g if low else box.top())
        self.hide_button.setToolTip(f"hide the {name.lower()}")
        self.show_button.setText(name)
        self.show_button.setToolTip(f"show the {name.lower()} again")
        self.show_button.adjustSize()
        self.show_button.move(self._at_spot(self.show_button.width(), self.show_button.height()).topLeft())
        for x in (self.plate, inset, self.title_bar, self.grip):
            x.setVisible(on)
            x.raise_()
        self.show_button.setVisible(not on)
        self.show_button.raise_()
        self._leave_room(main, self.plate.geometry() if on else self.show_button.geometry())
        inset.hud_room = (0, 0, bar)

    def _leave_room(self, main, over):
        """The texts at the top of the main view go beside what is over it there."""
        room = (0, 0, 0)
        if over.top() < TEXTS_HEIGHT:
            left = over.center().x() < self.width() / 2
            room = (over.right() + 1, 0, 0) if left else (0, self.width() - over.left(), 0)
        if main.hud_room != room:
            main.hud_room = room
            main.update()

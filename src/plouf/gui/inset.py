# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Two views in the room of one: the main one fills it, the other is a small window in its corner (movie editor)."""

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QPointF, Qt

MARGIN = 10  # px from the corner to the inset
FRACTIONS = (0.15, 0.6)  # width of the inset / of the whole, smallest and largest
STYLE = """
QToolButton { color: palette(button-text); background: rgba(48, 49, 58, 225); border: 1px solid #6a6c7e; border-radius: 3px; padding: 2px 7px; }
QToolButton:hover { background: #565869; }
"""


class Grip(QtWidgets.QWidget):
    """The corner of the inset, dragged to resize it."""

    def __init__(self, parent, on_drag):
        super().__init__(parent)
        self.on_drag = on_drag  # on_drag(position in the parent)
        self.setFixedSize(18, 18)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.setToolTip("drag to resize")

    def mousePressEvent(self, ev):
        pass  # (not the view's under it)

    def mouseMoveEvent(self, ev):
        self.on_drag(self.mapToParent(ev.position()))

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(190, 190, 205), 1.5))
        for d in (4, 8, 12):
            p.drawLine(QPointF(15, 15 - d), QPointF(15 - d, 15))


class InsetViews(QtWidgets.QWidget):
    """
    main, inset: (name, widget) of the two views, which can be swapped; the inset is hidden, shown and
    resized (remembered in the settings under key). A view knows from hud_room = (left, right) the px taken
    at its top by what is over it, for its texts.
    """

    def __init__(self, main, inset, key):
        super().__init__()
        self._key = key
        settings = self._settings()
        self.fraction = min(max(settings.value(f"{key}/size", 0.33, type=float), FRACTIONS[0]), FRACTIONS[1])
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
        self.controls = QtWidgets.QWidget(self)
        row = QtWidgets.QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.swap_button = self._button("Swap", "exchange the two views", self.swap)
        self.hide_button = self._button("Hide", "", lambda: self.show_inset(False))
        row.addWidget(self.swap_button)
        row.addWidget(self.hide_button)
        self.show_button = self._button("", "", lambda: self.show_inset(True))
        self.show_button.setParent(self)
        self.grip = Grip(self, self._resize_to)
        self._place()

    @staticmethod
    def _settings():
        return QtCore.QSettings("plouf", "plouf")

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

    def _resize_to(self, corner):
        """The corner of the inset dragged there, its shape kept."""
        w = max(corner.x() - MARGIN, (corner.y() - MARGIN) * 16 / 9)
        self.fraction = min(max(w / max(self.width(), 1), FRACTIONS[0]), FRACTIONS[1])
        self._settings().setValue(f"{self._key}/size", self.fraction)
        self._place()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place()

    def _place(self):
        (_, main), (name, inset) = self.views
        on = self.inset_shown
        main.setGeometry(self.rect())
        main.show()
        w = max(round(self.fraction * self.width()), 200)
        box = QtCore.QRect(MARGIN, MARGIN, w, min(round(w * 9 / 16), max(self.height() - 2 * MARGIN, 1)))
        inset.setGeometry(box)
        self.plate.setGeometry(box.adjusted(-1, -1, 1, 1))
        self.controls.adjustSize()
        self.controls.move(box.right() - self.controls.width() - 4, box.top() + 5)
        self.grip.move(box.right() - self.grip.width() + 1, box.bottom() - self.grip.height() + 1)
        self.hide_button.setToolTip(f"hide the {name.lower()}")
        self.show_button.setText(name)
        self.show_button.setToolTip(f"show the {name.lower()} in the corner")
        self.show_button.adjustSize()
        self.show_button.move(MARGIN, MARGIN)
        for x in (self.plate, inset, self.controls, self.grip):
            x.setVisible(on)
            x.raise_()
        self.show_button.setVisible(not on)
        self.show_button.raise_()
        main.hud_room = ((self.plate if on else self.show_button).geometry().right() + 1, 0)
        inset.hud_room = (0, self.controls.width() + 4)
        main.update()
        inset.update()

# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The foldable section the side panels are made of (both modes): what is used often in its body,
the rest behind its "⋯" button; folded, its header still says the essential (set_summary).
What is left open is remembered.
"""

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPalette


class ElidedLabel(QtWidgets.QLabel):
    """A label cut with "…" where there is no room for it (it never widens the panel); whole in its tip."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.setForegroundRole(QPalette.ColorRole.PlaceholderText)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, ev):
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)


class Section(QtWidgets.QWidget):
    """
    key: its name in the settings, where its state is kept (e.g. "view/overlays": each mode has
    its own); opened: the first time. checkable: a checkbox in the header (check), for a thing that is
    drawn or not: nothing under the header when it is unticked. inner: a section in another's body,
    its header without the band of the outer ones.

    Give body a layout, and more one if there are options to put behind "⋯".
    """

    def __init__(self, title, key, tip="", opened=False, checkable=False, inner=False):
        super().__init__()
        self._title, self._key = title, f"sections/{key}"
        settings = self._settings()
        self.opened = settings.value(self._key, opened, type=bool)
        self.more_opened = settings.value(self._key + "/more", False, type=bool)
        self._summary = ""
        self.header = QtWidgets.QWidget()
        self.header.setAutoFillBackground(not inner)
        self.header.setBackgroundRole(QPalette.ColorRole.Button)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setToolTip(tip)
        self.header.installEventFilter(self)  # a click anywhere on it folds / unfolds
        row = QtWidgets.QHBoxLayout(self.header)
        row.setContentsMargins(6, 3, 6, 3)
        self._arrow = QtWidgets.QLabel()
        self._arrow.setFixedWidth(12)
        row.addWidget(self._arrow)
        self.check = None
        if checkable:
            self.check = QtWidgets.QCheckBox(title)
            self.check.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space is a shortcut of both modes
            self.check.setToolTip(tip)
            self.check.toggled.connect(self._refold)
            row.addWidget(self.check)
        else:
            row.addWidget(QtWidgets.QLabel(title))
        self._name = row.itemAt(row.count() - 1).widget()
        self._label = ElidedLabel()
        row.addWidget(self._label, 1)
        self._dots = QtWidgets.QToolButton()
        self._dots.setText("⋯")
        self._dots.setCheckable(True)
        self._dots.setAutoRaise(True)
        self._dots.setChecked(self.more_opened)
        self._dots.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._dots.setToolTip("more options")
        self._dots.toggled.connect(self.open_more)
        row.addWidget(self._dots)
        self.header.setMinimumHeight(self.header.sizeHint().height())  # the same with or without a checkbox, the dots
        self.body, self.more = QtWidgets.QWidget(), QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        for w in (self.header, self.body, self.more):
            lay.addWidget(w)
        self._refold()

    @staticmethod
    def _settings():
        return QtCore.QSettings("plouf", "plouf")

    def title(self):
        return self._title

    def set_title(self, title):
        self._title = title
        self._name.setText(title)

    def set_summary(self, text):
        """What the header says while the section is folded."""
        self._summary = text
        self._refold()

    def open(self, on=True):
        self.opened = bool(on)
        self._settings().setValue(self._key, self.opened)
        self._refold()

    def open_more(self, on=True):
        self.more_opened = bool(on)
        self._settings().setValue(self._key + "/more", self.more_opened)
        self._refold()

    def _refold(self):
        shown = self.opened and (self.check is None or self.check.isChecked())
        self._arrow.setText("▾" if shown else "▸")
        self._label.setText("" if shown else self._summary)
        self.body.setVisible(shown)
        self._dots.setVisible(shown and self.more.layout() is not None)
        self.more.setVisible(shown and self.more_opened and self.more.layout() is not None)
        self.updateGeometry()

    def showEvent(self, ev):
        self._refold()  # (more may have been given its layout since)
        super().showEvent(ev)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
            if self.check is not None and not self.check.isChecked():
                self.check.click()  # nothing to unfold: tick it
                self.open()
            else:
                self.open(not self.opened)
            return True
        return False

    def sizeHint(self):
        """As wide as it is unfolded: the panel does not change width with it."""
        s = super().sizeHint()
        return QtCore.QSize(max(s.width(), *(w.sizeHint().width() for w in (self.body, self.more))), s.height())

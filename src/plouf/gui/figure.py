# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The scientific figure of the view mode: the window of the view it shows (ExportWindow, adjusted
on the view like a screenshot's) and its options (FigureBox). The figure is drawn by
render/figure.py, in the render process.
"""

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QPointF, QRectF, Qt

from ..path.camera import window_state
from ..render.figure import DEFAULT_FIGURE
from .inspectors import dspin

HANDLE_PX = 9.0  # the window is grabbed this close to its edges
MIN_SIZE = 0.05  # of the window, × the view's height
CURSORS = {
    (0, 0): Qt.CursorShape.SizeAllCursor,
    (1, 0): Qt.CursorShape.SizeHorCursor,
    (0, 1): Qt.CursorShape.SizeVerCursor,
    (1, 1): Qt.CursorShape.SizeFDiagCursor,
    (1, -1): Qt.CursorShape.SizeBDiagCursor,
}


def _clip(x, lo, hi):
    return max(lo, min(x, hi))


class ExportWindow:
    """
    A rectangle of the view: its centre (x, y; from the view's, y down) and size (w, h), in
    units of the view's height, so it keeps its shape when the view is resized. aspect: the
    view's (width / height). A handle is the part grabbed: (-1, 0 or 1 in x, in y), the edges
    it moves; (0, 0) the inside, moving the window.
    """

    def __init__(self, aspect):
        self.x = self.y = 0.0
        self.w, self.h = 0.8 * aspect, 0.8
        self.square = self.centred = False

    def fit(self, aspect):
        """Keep it in the view, and square / centred if asked."""
        if self.centred:
            self.x = self.y = 0.0
        if self.square:
            self.w = self.h = min(self.w, self.h, aspect, 1.0)
        self.w, self.h = _clip(self.w, MIN_SIZE, aspect), _clip(self.h, MIN_SIZE, 1.0)
        self.x = _clip(self.x, (self.w - aspect) / 2, (aspect - self.w) / 2)
        self.y = _clip(self.y, (self.h - 1) / 2, (1 - self.h) / 2)

    def handle(self, x, y, tol):
        """What is grabbed at a point of the view (None: nothing, outside)."""
        dx, dy = x - self.x, y - self.y
        if abs(dx) > self.w / 2 + tol or abs(dy) > self.h / 2 + tol:
            return None
        side = lambda d, size: 0 if abs(d) < size / 2 - tol else (1 if d > 0 else -1)  # noqa: E731
        return side(dx, self.w), side(dy, self.h)

    def move(self, dx, dy, aspect):
        self.x, self.y = self.x + dx, self.y + dy
        self.fit(aspect)

    def resize(self, handle, x, y, aspect):
        """Bring the edges of a handle to (x, y); the opposite ones stay, or move as much on the other side when it is centred."""
        sizes, rooms, fixed = [], [], []
        for hd, p, c, size, view in ((handle[0], x, self.x, self.w, aspect), (handle[1], y, self.y, self.h, 1.0)):
            if self.centred or not hd:  # grows on both sides of its centre
                sizes.append(2 * abs(p - c) if hd else size)
                rooms.append(view - 2 * abs(c))
                fixed.append(None)
            else:
                edge = c - hd * size / 2
                sizes.append(hd * (p - edge))
                rooms.append(view / 2 - hd * edge)
                fixed.append(edge)
        if self.square:
            sizes = [max(s for s, hd in zip(sizes, handle) if hd)] * 2
            rooms = [min(rooms)] * 2
        self.w, self.h = (_clip(s, MIN_SIZE, r) for s, r in zip(sizes, rooms))
        if fixed[0] is not None:
            self.x = fixed[0] + handle[0] * self.w / 2
        if fixed[1] is not None:
            self.y = fixed[1] + handle[1] * self.h / 2
        self.fit(aspect)


def width_spin(vm):
    """The width of the exports of the view mode [px] (vm.export_width, shown by every such box)."""
    spin = QtWidgets.QSpinBox()
    spin.setRange(64, 16384)
    spin.setSingleStep(160)
    spin.setSuffix(" px")
    spin.setKeyboardTracking(False)
    spin.setValue(vm.export_width)
    spin.setToolTip("width in pixels of what is saved: the image, or the picture of a scientific figure")
    spin.valueChanged.connect(vm.set_export_width)
    return spin


class FigureBox(QtWidgets.QGroupBox):
    """
    The figure being prepared in the view mode vm (hidden otherwise, on: False). While it is,
    the view is orthographic and shows the window; closing it gives the camera back.
    """

    def __init__(self, vm):
        super().__init__("Scientific figure")
        self.vm = vm
        self.area = None  # ExportWindow, kept from one figure to the next
        self._camera = None  # the camera before
        self._drag = None  # (handle, x, y): the window being moved or resized
        form = QtWidgets.QFormLayout(self)
        self.square = QtWidgets.QCheckBox("square")
        self.centred = QtWidgets.QCheckBox("centred")
        self.centred.setToolTip("keep the window centred on the camera's target")
        for box, name in ((self.square, "square"), (self.centred, "centred")):
            box.toggled.connect(lambda on, n=name: self._constrain(n, on))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.square)
        row.addWidget(self.centred)
        form.addRow("window", row)
        self.picture_width = width_spin(vm)
        form.addRow("picture width", self.picture_width)
        self.title_edit = QtWidgets.QLineEdit()
        self.title_edit.setPlaceholderText("no title")
        self.title_edit.returnPressed.connect(self.title_edit.clearFocus)
        form.addRow("title", self.title_edit)
        self.time_opacity = dspin(0.0, 1.0, 2, 0.1)
        self.time_opacity.setToolTip("of the time written on the picture (0: not written)")
        self.time_opacity.setValue(DEFAULT_FIGURE["time_opacity"])
        form.addRow("time opacity", self.time_opacity)
        self.font_size = dspin(4, 48, 1, 1, " pt")
        self.font_size.setToolTip("of every text, for a picture whose longest side is 6 inches (15 cm)")
        self.font_size.setValue(DEFAULT_FIGURE["font_size"])
        form.addRow("font size", self.font_size)
        self.background = QtWidgets.QComboBox()
        self.background.addItems(["white", "dark"])
        form.addRow("background", self.background)
        row = QtWidgets.QHBoxLayout()
        self.save_button, self.close_button = QtWidgets.QPushButton("Save figure…"), QtWidgets.QPushButton("Close (Esc)")
        self.save_button.setToolTip("render the window and write the figure (PNG, PDF or SVG)")
        self.close_button.setToolTip("back to the camera before the figure")
        for b, fn in ((self.save_button, self.save), (self.close_button, self.close_figure)):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(fn)
            row.addWidget(b)
        form.addRow(row)
        self.on = False
        self.hide()

    def options(self):
        """The options of render/figure.py."""
        return {"title": self.title_edit.text().strip(), "time_opacity": self.time_opacity.value(),
                "font_size": self.font_size.value(), "dark": self.background.currentText() == "dark"}  # fmt: skip

    # ------------------------------------------------------------------ open, save, close

    def open_figure(self):
        if self.on or not self.vm.dumps:
            return
        self.on = True
        self._camera = self.vm.live.copy()
        if self.area is None:
            self.area = ExportWindow(self.vm.aspect())
        self._show()
        self.vm.set_ortho(True)

    def close_figure(self):
        """The camera of before again; if another dump is shown now, only its projection (the camera may have followed something there)."""
        if not self.on:
            return
        self.on, self._drag = False, None
        live, cam = self.vm.live, self._camera
        if live.dump == cam.dump:
            live.pos, live.target, live.up, live.fov = cam.pos, cam.target, cam.up, cam.fov
        self._show()
        self.vm.set_ortho(cam.ortho)

    def _show(self):
        self.setVisible(self.on)
        self.vm.tools.ortho.setEnabled(not self.on)  # a figure is orthographic
        self.vm.canvas.setMouseTracking(self.on)  # the cursor tells what would be grabbed
        self.vm.canvas.unsetCursor()

    def picture_size(self):
        """(width, height) in px of the picture the window gives: the export's width, the window's shape."""
        self.area.fit(self.vm.aspect())
        nx = int(self.vm.export_width)
        return nx, max(1, round(nx * self.area.h / self.area.w))

    def save(self):
        vm, w = self.vm, self.area
        nx, ny = self.picture_size()
        # a slice shows the sinks near it, in frame heights: those of the view, not of the smaller window
        look = {**vm.look, "slice_sinks": vm.look["slice_sinks"] / w.h}
        name = vm.dump_name()
        vm.ed.export_image("Save figure", f"{name}_figure.png", vm, vm.dump_path(), look, nx, ny,
                           state=window_state(vm.live, w.x, w.y, w.h), figure=self.options())  # fmt: skip

    # ------------------------------------------------------------------ the window on the view (called by the canvas)

    def _constrain(self, name, on):
        setattr(self.area, name, on)
        self.area.fit(self.vm.aspect())
        self.vm.canvas.update()

    def _at(self, pos, rect):
        """A point of the widget in the window's units."""
        return (pos.x() - rect.center().x()) / rect.height(), (pos.y() - rect.center().y()) / rect.height()

    def press(self, pos, rect):
        """A press on the view: True if it grabs the window (elsewhere the view is navigated as usual)."""
        x, y = self._at(pos, rect)
        handle = self.area.handle(x, y, HANDLE_PX / rect.height())
        self._drag = None if handle is None else (handle, x, y)
        return handle is not None

    def drag(self, pos, rect):
        """The mouse moved: True if it is moving the window."""
        x, y = self._at(pos, rect)
        canvas, aspect = self.vm.canvas, rect.width() / rect.height()
        if self._drag is None:
            h = self.area.handle(x, y, HANDLE_PX / rect.height())
            canvas.unsetCursor() if h is None else canvas.setCursor(CURSORS.get(h) or CURSORS[(-h[0], -h[1])])
            return False
        handle, x0, y0 = self._drag
        if handle == (0, 0):
            self.area.move(x - x0, y - y0, aspect)
        else:
            self.area.resize(handle, x, y, aspect)
        self._drag = (handle, x, y)
        canvas.update()
        return True

    def release(self):
        """True if the window was being moved."""
        was, self._drag = self._drag is not None, None
        return was

    def paint(self, p, rect):
        """The window on the view, with the size of its picture: the rest is dimmed."""
        w, H = self.area, rect.height()
        text = "{} × {} px".format(*self.picture_size())  # (keeps the window in the view)
        c = rect.center()
        box = QRectF(c.x() + (w.x - w.w / 2) * H, c.y() + (w.y - w.h / 2) * H, w.w * H, w.h * H)
        outside = QtGui.QPainterPath()
        outside.addRect(QRectF(rect))
        inside = QtGui.QPainterPath()
        inside.addRect(box)
        p.fillPath(outside.subtracted(inside), QtGui.QColor(0, 0, 0, 130))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i or j:
                    q = QPointF(box.center().x() + i * box.width() / 2, box.center().y() + j * box.height() / 2)
                    p.fillRect(QRectF(q - QPointF(3, 3), QtCore.QSizeF(6, 6)), QtGui.QColor(255, 255, 255))
        fm = p.fontMetrics()
        tag = QRectF(0, 0, fm.horizontalAdvance(text) + 12, fm.height() + 4)
        above = box.top() - rect.top() >= tag.height() + 6
        tag.moveCenter(QPointF(c.x() + w.x * H, box.top() + (-1 if above else 1) * (tag.height() / 2 + 6)))  # else inside
        p.fillRect(tag, QtGui.QColor(0, 0, 0, 170))
        p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)

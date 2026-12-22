# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Viewfinder: what the camera sees (instant particle proxy, then the real render).

The view mode's canvas (gui/viewmode.py) is a Viewfinder too: its ``ed`` is then the
view mode, which provides the same small interface (live, look, sample, preview, sinks...).
"""

import collections
import copy
import json
import math
import os
import time

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen

from ..path.camera import ZNEAR, normalize, project
from ..path.campath import normalize_look
from ..data.units import time_label
from ..render.compose import sinks_in_slice
from ..render.overlays import patches
from ..render.proxy import proxy_frame, sample_cgs, splat_layer
from .keymaps import KEYMAPS, key_char, keymap_hint
from .qtutil import draw_dots, fit_rect, rgb32_to_qimage, rgba_to_qimage
from .workers import LatestWorker


PROXY_PIXELS = 1920 * 1080  # the proxy at rest: the view's resolution (device pixels), up to this
PROXY_FAST_PIXELS = 400_000  # while the view changes (moving, playing): coarser, and half of the sample
PROXY_SETTLE_MS = 200  # the view unchanged this long: the proxy is redrawn at rest resolution
FPS_WINDOW_S = 1.0  # frame rate: the new images shown in the last second


class Viewfinder(QtWidgets.QWidget):
    MESSAGE_TOP = 40  # px from the top: under the HUD's two lines

    def __init__(self, ed):
        super().__init__()
        self.ed = ed
        self.setMinimumSize(320, 180)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._drag = None
        self._press = None
        self._proxy = (None, None)  # (key, QImage): the last proxy drawn by the worker
        self._proxy_cam = None  # the camera (CamState) of that proxy
        self._shown_cam = None  # the camera of the image painted last (proxy or render): the marks follow it
        self._proxy_asked = None  # key of the last proxy asked to the worker
        self._proxy_want = None  # key of the proxy of the current view
        self._worker = LatestWorker(self._proxy_done, name="proxy")
        self.destroyed.connect(self._worker.close)
        self.show_fps = False  # count the images shown (frame rate in the HUD; nothing counted when off)
        self._shown = collections.deque(maxlen=240)  # perf_counter time of each new image shown
        self._last_img = None
        self._overlays = (None, [])  # (what they show, [(x, y, QImage)]): the overlays drawn last
        self.proxy_ms = None  # time the worker took to draw the last proxy [ms]
        self._view = None  # what the proxy shows, to tell a changing view from a still one
        self._cancelled = set()  # render requests already cancelled
        self._fast = False
        self._settle = QTimer(self, singleShot=True, interval=PROXY_SETTLE_MS)
        self._settle.timeout.connect(self._settled)
        self.show_grid = False
        self.hud_room = (0, 0, 0)  # px at the left and right of the top, and from the top, under something else (inset.InsetViews)

    def _settled(self):
        self._fast = False
        self.update()

    def look(self):
        return self.ed.path.look

    def proxy_size(self, rect, fast):
        """Proxy image size for a view rect: its device pixels, within the pixel budget."""
        dpr = self.devicePixelRatioF()
        w, h = max(rect.width() * dpr, 1.0), max(rect.height() * dpr, 1.0)
        k = min(1.0, math.sqrt((PROXY_FAST_PIXELS if fast else PROXY_PIXELS) / (w * h)))
        return max(16, int(w * k)), max(9, int(h * k))

    def proxy_image(self, rect=None):
        """
        The instant view of the particle sample. While the view changes it is drawn coarser
        and from half of the sample; PROXY_SETTLE_MS after the last change, at the view's
        resolution (with the sample's smoothing lengths: sharp where the gas is dense).

        Drawn in a background thread (LatestWorker), so the GUI never waits for it: this
        returns the last proxy drawn (maybe of a view just left, None before the first) and
        asks for the current one; the widget repaints when it is ready (proxy_ready).
        """
        ed = self.ed
        if ed.sample is None:
            return None
        if rect is None:
            rect = fit_rect(self.width(), self.height(), ed.aspect())
        st = ed.live
        view = (json.dumps(st.to_dict()), ed.sample_id, json.dumps(self.look(), sort_keys=True))
        if view != self._view:
            if self._view is not None:
                self._fast = True
                self._settle.start()
            self._view = view
        fast = self._fast or ed.playing
        nx, ny = self.proxy_size(rect, fast)
        key = (view, nx, ny, fast)
        self._proxy_want = key
        if self._proxy[0] != key and self._proxy_asked != key:
            self._proxy_asked = key
            self._worker.submit(key, self._proxy_job(nx, ny, fast))
        return self._proxy[1]

    def proxy_ready(self):
        """The proxy of the current view is drawn."""
        return self._proxy[0] is not None and self._proxy[0] == self._proxy_want

    def view_changed(self):
        """
        The camera or the look changed: ask for the new proxy now, repaint when it is drawn
        (_proxy_done). Repainting at once would only show the previous image again: while
        dragging that was a repaint per mouse move (~3 ms of GUI thread each) for nothing, and
        it kept the worker waiting for the GIL (proxies 2-3x slower, ~9 fps instead of ~21).
        """
        self._drop_stale_render()
        ed = self.ed
        if ed.sample is None or ed.preview_valid():
            self.update()  # nothing to wait for
            return
        self.proxy_image()
        if self.proxy_ready():
            self.update()  # already drawn (back to a view just left)

    def _proxy_job(self, nx, ny, fast):
        """The proxy drawing for the worker thread: a snapshot of everything it reads (the GUI goes on changing them)."""
        ed = self.ed
        st = ed.live.copy()
        look = copy.deepcopy(self.look())
        sinks = sinks_in_slice(ed.display_sinks(), st, look, ny)  # a new dict per dump / look (cached, never modified); a slice: those near it
        layers = normalize_look(look)["layers"]
        gas = {"pos": ed.sample, "weight": ed.weight, "size": getattr(ed, "sample_size", None), **getattr(ed, "sample_values", {})}
        others = {k: v for k, v in getattr(ed, "layer_samples", {}).items() if k in layers and layers[k]["show"]}  # the other layers drawn
        # (samples are replaced, never modified in place)
        stars = None
        if look.get("show_stars", True) and sinks is not None and len(sinks["star_pos"]):
            # drawn on the proxy with the gas, from the same snapshot: they cannot lag behind it
            stars = (sinks["star_pos"], sinks["star_mass"], ed.live_exposure(nx, ny), ed.pc_per_unit())

        def job(stale):
            t0 = time.perf_counter()
            k = 2 if fast else 1  # half of the sample: twice the mass, kernels 2^(1/3) wider
            gq = layers.get("gas", {}).get("quantity")
            sig = splat_layer(gas, st, nx, ny, k, gq)
            if sig is None:
                return None  # its quantity's values not read yet: the last image stays
            planes, units = {}, {"gas": sample_cgs(gas, gq, st.slice)}  # maps in code units, ranges in cgs
            for name, s in others.items():
                plane = splat_layer(s, st, nx, ny, k, layers[name]["quantity"])
                if plane is not None:
                    planes[name] = plane
                    units[name] = sample_cgs(s, layers[name]["quantity"], st.slice)
            if not fast and stale():
                return None  # a full proxy the view moved on from: the coarse one asked now comes sooner
            # a coarse proxy is always finished and shown, even if the view moved on meanwhile:
            # while dragging a newer view is always waiting, so dropping those would show nothing
            img = rgb32_to_qimage(proxy_frame(sig, st, look, sinks, planes, units))
            if stars is not None:
                self._draw_stars(img, st, *stars)
            return img, (time.perf_counter() - t0) * 1e3, st

        return job

    def _proxy_done(self, key, result):
        img, self.proxy_ms, self._proxy_cam = result
        self._proxy = (key, img)
        self.update()

    def paintEvent(self, ev):
        ed = self.ed
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(30, 30, 34))
        rect = fit_rect(self.width(), self.height(), ed.aspect())
        p.fillRect(rect, QColor(0, 0, 0))
        self._drop_stale_render()
        mode = self._paint_image(p, rect)
        self._paint_marks(p, rect)
        self._paint_hud(p, rect, mode)
        self._paint_message(p, rect)

    def _drop_stale_render(self):
        """The render in progress is for a view that is gone (moved, next dump, playing): cancel it."""
        ed = self.ed
        if not ed.pending or ed.render_client is None:
            return
        rid = next(iter(ed.pending))
        if rid not in self._cancelled and ed.look_key() not in ed.pending.values():
            self._cancelled.add(rid)
            ed.render_client.cancel()
            ed.refine_timer.start()  # that of the new view, once it settles (the window resized: nothing else asks)

    def _paint_image(self, p, rect):
        """The real render if it is up to date, else the proxy. Returns the HUD text of what is shown."""
        ed = self.ed
        if ed.preview_valid():
            p.drawImage(rect, ed.preview_img)
            self._count_frame(ed.preview_img)
            self._shown_cam = ed.live  # the render is of the current view (preview_valid)
            self._paint_overlays(p, rect)
            name = ed.preview_info.get("engine", "render").upper()
            return f"{name} {ed.preview_img.width()}×{ed.preview_img.height()} · {ed.preview_info.get('total', 0):.2f} s"
        img = self.proxy_image(rect)
        self._shown_cam = self._proxy_cam if img is not None else None
        if img is not None:
            p.drawImage(rect, img)  # the stars are on it (_draw_stars)
            self._paint_overlays(p, rect)
            self._count_frame(img)
        mode = "PROXY" + ("  ·  rendering…" if ed.render_client and ed.render_client.busy else "")
        if ed.proxy_status():
            mode += "  ·  " + ed.proxy_status()
        return mode

    def _paint_overlays(self, p, rect):
        """
        The look's overlays over the proxy or the preview render, at the view's own resolution:
        the text stays sharp and still whatever the image's (exports and movies have them drawn
        by compose). Redrawn only when what they show changes.
        """
        dpr = self.devicePixelRatioF()
        nx, ny = max(1, round(rect.width() * dpr)), max(1, round(rect.height() * dpr))
        look, legend = self.look(), self.ed.legend(self._shown_cam or self.ed.live)
        key = (json.dumps(look["overlays"], sort_keys=True), legend, nx, ny)
        if self._overlays[0] != key:
            self._overlays = (key, [(x, y, rgba_to_qimage(px)) for x, y, px in patches(look, legend, nx, ny)])
        p.save()
        p.setClipRect(rect)
        for x, y, img in self._overlays[1]:
            p.drawImage(QRectF(rect.left() + x / dpr, rect.top() + y / dpr, img.width() / dpr, img.height() / dpr), img)
        p.restore()

    def _count_frame(self, img):
        """A paint showing img: a new frame if it is not the image painted last (repaints of the same image do not count)."""
        if self.show_fps and img is not self._last_img:
            self._last_img = img
            self._shown.append(time.perf_counter())

    def fps(self):
        """New images shown per second over the last FPS_WINDOW_S (0 when the view is still)."""
        now = time.perf_counter()
        ts = [t for t in self._shown if now - t < FPS_WINDOW_S]
        if len(ts) < 2:
            return 0.0
        return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)

    def _paint_marks(self, p, rect):
        """Selected / followed sink rings and the thirds grid (editor only, never in the renders)."""
        ed = self.ed
        cam = self._shown_cam or ed.live  # the rings on the sinks of the image shown, which may lag the live camera
        for sink, col, rad in ((ed.selected, QColor(255, 255, 255, 200), 8.0), (ed.live.follow, QColor(80, 230, 230), 11.0)):
            pt = ed.target_position(sink, cam.dump)
            if pt is None:
                continue
            sx, sy, z = project(cam, pt[None], rect.width(), rect.height())
            if z[0] > ZNEAR:
                p.setPen(QPen(col, 1.5))
                p.drawEllipse(QPointF(rect.left() + sx[0], rect.top() + sy[0]), rad, rad)

        if self.show_grid:
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            for f in (1 / 3, 2 / 3):
                x = rect.left() + rect.width() * f
                y = rect.top() + rect.height() * f
                p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.setPen(QPen(QColor(255, 255, 255, 40), 1, Qt.PenStyle.DashLine))
            p.drawRect(rect.adjusted(rect.width() * 0.05, rect.height() * 0.05, -rect.width() * 0.05, -rect.height() * 0.05))

    def _hud_ends(self, rect):
        """The lines written at the top of the picture: their ends in x, and the y they start from."""
        left, right, top = self.hud_room
        return max(rect.left(), left) + 8, min(rect.right(), self.width() - right) - 8, max(rect.top(), top)

    def _bottom_room(self, rect):
        """Width for the line written at the bottom left of the picture: to its end, or to the overlays on its right."""
        dpr = self.devicePixelRatioF()
        over = [x / dpr for x, y, img in self._overlays[1] if (y + img.height()) / dpr > rect.height() - 24 and x / dpr > rect.width() / 3]
        return min([rect.width(), *over]) - 16

    def _paint_hud(self, p, rect, mode):
        ed = self.ed
        left, right, top = self._hud_ends(rect)
        p.setPen(QColor(220, 220, 220))
        f = p.font()
        f.setPointSizeF(9)
        p.setFont(f)
        p.drawText(QPointF(left, top + 16), mode)
        if self.hasFocus():
            p.setPen(QColor(160, 160, 170))
            p.drawText(QPointF(left, top + 32), keymap_hint(ed.keyboard))
            p.setPen(QColor(220, 220, 220))
        meta = ed.meta
        frame = int(round(ed.t * ed.path.fps))
        info = [f"t = {ed.t:6.2f} s", f"frame {frame}"]
        if ed.path.dumps:
            di = ed.path.dump_index(ed.live)
            info.append(f"dump {di} {os.path.basename(ed.path.dumps[di])}")
        if meta:
            info.append(time_label(meta["time"], meta["units"], self.look().get("units"))[4:])
        room, sep = self._bottom_room(rect), "  ·  "
        while len(info) > 1 and p.fontMetrics().horizontalAdvance(sep.join(info)) > room:
            info.pop()
        p.drawText(QPointF(rect.left() + 8, rect.bottom() - 8), sep.join(info))
        on = ed.key_index()
        if on is not None:
            p.setPen(QColor(255, 210, 60))
            txt = f"◆ editing keyframe {on + 1}"
        elif ed.live_dirty:
            p.setPen(QColor(255, 110, 90))
            txt = "● camera not keyed — press K"
        else:
            p.setPen(QColor(160, 160, 170))
            txt = "interpolated"
        p.drawText(QPointF(right - p.fontMetrics().horizontalAdvance(txt), top + 16), txt)
        if ed.live.follow is not None:
            p.setPen(QColor(80, 230, 230))
            txt = f"◎ {ed.target_label(ed.live.follow)} · {'ride along' if ed.live.ride else 'look at'}"
            p.drawText(QPointF(right - p.fontMetrics().horizontalAdvance(txt), top + 32), txt)

    def _paint_message(self, p, rect):
        """The window's last message, while it lasts: the window has no status bar (Editor.show_status_bar)."""
        bar = self.window().statusBar()
        if not bar.isHidden() or not bar.currentMessage():
            return
        left, right, top = self._hud_ends(rect)
        fm = p.fontMetrics()
        text = fm.elidedText(bar.currentMessage(), Qt.TextElideMode.ElideRight, int(0.8 * (right - left)))
        box = QRectF(0, 0, fm.horizontalAdvance(text) + 24, fm.height() + 10)
        box.moveCenter(QPointF((left + right) / 2, top + self.MESSAGE_TOP + box.height() / 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 190))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor(230, 230, 235))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_stars(self, img, st, pos, mass, exposure, pc_per_unit):
        """
        The stars of the proxy on its image (worker thread: a QImage, no widget): the dots of
        the renders without PSF (StarLight.dots), sizes relative to the image width (the
        same on screen, the image filling the view); a few brightness levels and
        temperature bins, each drawn in one call.
        """
        W, H = img.width(), img.height()
        sx, sy, z = project(st, pos, W, H)
        ok = (z > ZNEAR) & (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        if not ok.any():
            return
        sl = self.ed.starlight  # its photometry only reads tables
        lum, T = sl.luminosities(mass[ok])
        F = sl.fluxes(st, pos[ok], lum, None, pc_per_unit)
        b, _, _, _ = sl.dots(F, exposure)
        scale = W / sl.DOT_REF_WIDTH
        level = np.minimum((b * 6).astype(int), 5)
        tbin = np.clip(np.digitize(np.log10(T), np.linspace(3.4, 4.5, 7)), 0, 7)
        cols = np.clip(sl.colours(10 ** np.linspace(3.3, 4.6, 8)), 0, 1) ** (1 / 2.2)
        X, Y = sx[ok], sy[ok]
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for lv in range(6):
            for tb in range(8):
                m = (level == lv) & (tbin == tb) & (b > 0.5 / 255)
                if m.any():
                    v = (lv + 0.5) / 6
                    r = (sl.DOT_R0 + sl.DOT_R1 * v) * scale
                    draw_dots(p, X[m], Y[m], r, QColor.fromRgbF(*cols[tb], sl.DOT_A0 + sl.DOT_A1 * v))
        p.end()

    # -- events

    def mousePressEvent(self, ev):
        self.setFocus()
        mods = ev.modifiers()
        b = ev.button()
        x, y = ev.position().x(), ev.position().y()
        if b == Qt.MouseButton.MiddleButton or (b == Qt.MouseButton.LeftButton and mods & Qt.KeyboardModifier.ShiftModifier):
            self._drag = ("pan", x, y, None)
        elif b == Qt.MouseButton.RightButton or (b == Qt.MouseButton.LeftButton and mods & Qt.KeyboardModifier.ControlModifier):
            self._drag = ("look", x, y, None)
        elif b == Qt.MouseButton.LeftButton:
            # orbit around the camera up as set by the user (+Z: classic level turntable)
            self._drag = ("orbit", x, y, normalize(self.ed.live.up))
            self._press = (x, y, False)

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        kind, x0, y0, extra = self._drag
        x, y = ev.position().x(), ev.position().y()
        dx, dy = x - x0, y - y0
        if self._press and not self._press[2]:
            if math.hypot(x - self._press[0], y - self._press[1]) <= 3:
                return  # maybe a click: do not move the camera yet
            dx, dy = x - self._press[0], y - self._press[1]
            self._press = (self._press[0], self._press[1], True)
        self._drag = (kind, x, y, extra)
        live = self.ed.live
        H = fit_rect(self.width(), self.height(), self.ed.aspect()).height()
        if kind == "orbit":
            live.turntable(dx * 0.005, dy * 0.005, world_up=extra)
        elif kind == "pan":
            k = 2 * math.tan(math.radians(live.fov) / 2) / H
            live.pan(-dx * k, dy * k)
        elif kind == "look":
            k = math.radians(live.fov) / H
            live.look(dx * k, -dy * k)
        self.ed.live_changed()

    def mouseReleaseEvent(self, ev):
        if self._press and not self._press[2]:  # click without drag: select a star / core
            rect = fit_rect(self.width(), self.height(), self.ed.aspect())
            x, y = self._press[0] - rect.left(), self._press[1] - rect.top()
            self.ed.select_target(self.ed.pick_target(self.ed.live, rect.width(), rect.height(), x, y))
        elif self._drag is not None:
            self.ed.commit()
        self._press = None
        self._drag = None

    def wheelEvent(self, ev):
        steps = ev.angleDelta().y() / 120
        mods = ev.modifiers()
        live = self.ed.live
        if mods & Qt.KeyboardModifier.ControlModifier:
            live.zoom(0.93**steps)
        elif mods & Qt.KeyboardModifier.AltModifier and not live.ortho:  # (orthographic: nothing to see of it)
            # dolly zoom: keep the target plane the same size on screen
            steps = (ev.angleDelta().x() or ev.angleDelta().y()) / 120
            new_fov = float(np.clip(live.fov * 0.93**steps, 2.0, 140.0))
            w = live.distance * math.tan(math.radians(live.fov) / 2)
            live.fov = new_fov
            live.dolly(w / math.tan(math.radians(new_fov) / 2) / live.distance)
        else:
            live.dolly(0.9**steps)
        self.ed.live_changed()
        self.ed.commit_soon()

    def focusInEvent(self, ev):
        self.update()
        super().focusInEvent(ev)

    def focusOutEvent(self, ev):
        self.update()
        super().focusOutEvent(ev)

    def keyPressEvent(self, ev):
        c = key_char(ev)
        km = KEYMAPS[self.ed.keyboard]
        fast = 5.0 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        live = self.ed.live
        if c in km["fly"]:
            f, r, u = km["fly"][c]
            s = 0.02 * fast
            live.fly(f * s, r * s, u * s)
        elif c in km["roll"]:
            live.roll(km["roll"][c] * math.radians(2 * fast))
        else:
            return super().keyPressEvent(ev)
        self.ed.live_changed()

    def keyReleaseEvent(self, ev):
        c = key_char(ev)
        km = KEYMAPS[self.ed.keyboard]
        if not ev.isAutoRepeat() and (c in km["fly"] or c in km["roll"]):
            self.ed.commit()
        super().keyReleaseEvent(ev)

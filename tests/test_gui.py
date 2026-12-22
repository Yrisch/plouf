# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Editor tests, offscreen. The shamrock render process is replaced by a stub, so they need
neither shamrock nor a GPU: they cover the GUI logic on the synthetic dumps.
"""

import argparse
import os
import time
import types

import numpy as np
import pytest
from conftest import sink_pos

from plouf.constants import LOG_MSUN_PC2

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
from PyQt6 import QtCore, QtGui  # noqa: E402
from PyQt6.QtCore import QPointF, Qt, pyqtSignal  # noqa: E402

pytestmark = pytest.mark.gui


class StubRenderClient(QtCore.QObject):
    """Stands for gui.workers.RenderClient: records the render requests, never answers."""

    loaded = pyqtSignal(object)
    frame = pyqtSignal(object)
    saved = pyqtSignal(object)
    error = pyqtSignal(object)
    status = pyqtSignal(str)
    cancelled = pyqtSignal(object)

    def __init__(self, sycl, sample_n, engine="auto"):
        super().__init__()
        self.cancels = 0
        self.requests = []
        self.busy = False
        self.tracks_path = None
        self.name = "stub"

    def request(self, state, dump, nx, ny, look, save=None, exposure=None, fmt=None, figure=None):
        self.requests.append(dict(state=state.to_dict(), dump=dump, nx=nx, ny=ny, look=dict(look), save=save, exposure=exposure,
                                  fmt=fmt, figure=figure))  # fmt: skip
        return len(self.requests)

    def answer(self, i=-1):
        """Reply to request i with a blank frame, as the render process would."""
        r = self.requests[i]
        rid = len(self.requests) + i + 1 if i < 0 else i + 1
        rgb = np.zeros((r["ny"], r["nx"], 3), np.uint8)
        info = {"total": 0.1, "engine": "stub"}
        if r["save"]:
            self.saved.emit({"id": rid, "file": r["save"], "info": info})  # (written by the render process: test_native_sph.py)
        else:
            self.frame.emit({"id": rid, "rgb": rgb, "info": info})

    def cancel(self):
        self.cancels += 1

    def send_tracks(self, path):
        self.tracks_path = path

    def close(self):
        pass


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path_factory.mktemp("config"))  # QSettings of the tests only
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait(app, cond, tmax=20.0):
    t = time.perf_counter()
    while not cond() and time.perf_counter() - t < tmax:
        app.processEvents()
        time.sleep(0.002)
    return cond()


def make_editor(qapp, sim, monkeypatch, path=None):
    from plouf.gui import app as gui_app
    from plouf.gui import author

    monkeypatch.setattr(gui_app, "RenderClient", StubRenderClient)
    monkeypatch.setattr(author, "system_name", lambda: "A. Tester")
    args = argparse.Namespace(dumps=sim.dumps, path=path, sycl="0:0", sample=1000, keyboard="qwerty", format=None,
                              proxy_cache=100, engine="auto")  # fmt: skip
    ed = gui_app.Editor(args)
    ed.resize(1200, 800)
    ed.show()
    return ed


def close_editor(qapp, ed):
    ed.commit()
    ed.saved = ed.history[ed.hpos]  # no "save?" dialog
    ed.close()
    ed.deleteLater()
    qapp.processEvents()


@pytest.fixture
def editor(qapp, sim, monkeypatch):
    """The movie editor."""
    ed = make_editor(qapp, sim, monkeypatch)
    ed.set_mode("movie")
    assert wait(qapp, lambda: ed.path.tracks is not None and ed.sample is not None)
    yield ed
    close_editor(qapp, ed)


@pytest.fixture
def viewer(qapp, sim, monkeypatch):
    """The editor in its default mode: view / navigate."""
    ed = make_editor(qapp, sim, monkeypatch)
    vm = ed.viewmode
    assert wait(qapp, lambda: ed.path.tracks is not None and vm.sample is not None)
    yield vm
    close_editor(qapp, ed)


def test_startup_reads_tracks_and_proxy(editor, sim):
    assert editor.path.tracks.nsink == 4
    assert editor.proxy_path == sim.dumps[0]
    assert len(editor.sample) == 1000
    assert editor.live_dirty and not editor.path.keyframes  # a first camera framing the gas
    assert editor.render_client.tracks_path is not None  # the render process gets the tracks too
    assert editor.render_client.requests  # a first preview was asked


def test_key_delete_undo_redo(editor):
    editor.key_current()
    editor.set_time(1.0)
    editor.live.dolly(0.5)
    editor.live_changed()
    editor.key_current()
    assert [k.t for k in editor.path.keyframes] == [0.0, 1.0]
    editor.delete_key(editor.key_index())
    assert len(editor.path.keyframes) == 1
    editor.undo()
    assert len(editor.path.keyframes) == 2
    editor.redo()
    assert len(editor.path.keyframes) == 1


def test_editing_on_a_key_changes_the_key(editor):
    editor.key_current()
    editor.live.fov = 30.0
    editor.live_changed()
    assert editor.path.keyframes[0].state.fov == 30.0 and not editor.live_dirty


def test_play_to_next_key_stops_on_it(qapp, editor):
    editor.key_current()
    editor.set_time(0.3)
    editor.live.dolly(0.8)
    editor.key_current()
    editor.set_time(0.0)
    editor.play_to_next_key()
    assert editor.playing
    assert wait(qapp, lambda: not editor.playing, 5)
    assert editor.t == 0.3 and editor.key_index() == 1


def test_select_and_follow(editor):
    editor.live.dump = 1.0
    editor.select_target(0)
    assert "sink #0" in editor.target_label(0)
    editor.path.look["sinks"] = "cluster"
    assert "star #0" in editor.target_label(0)
    editor.follow("look")
    assert editor.live.follow == 0 and not editor.live.ride
    np.testing.assert_allclose(editor.live.target, sink_pos(0, 1.0), atol=1e-6)
    off = editor.live.pos - editor.live.target
    editor.follow("ride")
    assert editor.live.ride
    np.testing.assert_allclose(editor.live.pos - editor.live.target, off, atol=1e-9)
    editor.follow("stop")
    assert editor.live.follow is None


def test_click_selects_a_sink(qapp, editor):
    vf = editor.viewfinder
    st = editor.live
    st.target = sink_pos(2, st.dump)
    editor.live_changed()
    qapp.processEvents()
    from plouf.gui.qtutil import fit_rect

    r = fit_rect(vf.width(), vf.height(), editor.aspect())
    c = QPointF(r.center())
    for kind in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonRelease):
        ev = QtGui.QMouseEvent(kind, c, vf.mapToGlobal(c), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier)  # fmt: skip
        QtWidgets.QApplication.sendEvent(vf, ev)
    assert editor.selected == 2  # the core at the centre of the view


@pytest.mark.parametrize("layout, forward", [("qwerty", Qt.Key.Key_W), ("azerty", Qt.Key.Key_Z)])
def test_fly_keys_follow_the_keyboard_layout(editor, layout, forward):
    editor.set_keyboard(layout)
    d = editor.live.basis()[0]
    p0, dist = editor.live.pos.copy(), editor.live.distance
    ev = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, forward, Qt.KeyboardModifier.NoModifier, "")
    QtWidgets.QApplication.sendEvent(editor.viewfinder, ev)
    np.testing.assert_allclose(editor.live.pos - p0, d * 0.02 * dist, atol=1e-9)


def test_axis_gizmo_reorients_the_world_view(qapp, editor):
    w = editor.world
    ends = {axis: e for e, _, axis, _, _ in w._gizmo_ends()}
    pt = ends[(2, 1)]  # +Z end
    for kind in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonRelease):
        ev = QtGui.QMouseEvent(kind, pt, w.mapToGlobal(pt), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier)  # fmt: skip
        QtWidgets.QApplication.sendEvent(w, ev)
    assert wait(qapp, lambda: not w._anim_timer.isActive(), 5)
    np.testing.assert_allclose(-w.view.basis()[0], [0, 0, 1], atol=1e-9)  # looking down from +Z


def test_movie_panel_edits_the_look(editor):
    editor.panel.sink_look.checks["star_psf"].setChecked(False)
    editor.panel.sink_look.checks["auto_exposure"].setChecked(True)
    assert editor.path.look["star_psf"] is False and editor.path.look["auto_exposure"] is True
    editor.request_refine()
    assert editor.render_client.requests[-1]["look"]["star_psf"] is False
    assert not editor.panel.sink_look.spike.isEnabled()  # spikes are part of the PSF
    editor.panel.sink_look.checks["star_psf"].setChecked(True)
    editor.panel.sink_look.spike.setValue(22.5)
    assert editor.path.look["spike_angle"] == 22.5
    editor.panel.sink_look.glow.setValue(0.4)
    assert editor.path.look["glow_gamma"] == 0.4


def test_overlays_box_edits_the_look_in_both_modes(qapp, viewer):
    """The same box in both modes, each on its own look; the instant views draw what it says."""
    ed = viewer.ed
    for box, look in ((viewer.panel.overlays, lambda: viewer.look), (ed.panel.overlays, lambda: ed.path.look)):
        r = box.rows["time"]
        r["size"].setValue(60)
        r["anchor"].setCurrentText("top left")
        r["orientation"].setCurrentText("vertical")
        r["opacity"].setValue(0.5)
        assert look()["overlays"]["time"] == {"show": True, "size": 60, "anchor": "top left", "orientation": "vertical", "opacity": 0.5}
        r["show"].setChecked(False)
        assert look()["overlays"]["time"]["show"] is False
    cv = viewer.canvas
    viewer.look["overlays"]["watermark"]["show"] = False
    viewer.preview_key = None  # the proxy is shown, not a render
    assert wait(qapp, lambda: cv.proxy_image() is not None)
    cv.grab()
    assert cv._overlays[1] == []
    viewer.panel.overlays.rows["time"]["show"].setChecked(True)
    cv.grab()
    assert len(cv._overlays[1]) == 1
    drawn = cv._overlays[1]
    viewer.live.turntable(0.3, 0.1)
    viewer.live_changed()
    cv.grab()
    assert cv._overlays[1] is drawn  # not drawn again for a camera move
    assert ed.legend(viewer.live).time == viewer.dump_time_text(0, 2)


def test_watermark_signs_the_new_looks(qapp, viewer, tmp_path):
    """On by default with the author's name in both modes; the last one entered is remembered, and saved in the path; older paths have none."""
    from plouf.gui.author import Author

    ed, box = viewer.ed, viewer.panel.overlays
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    ed.author.settings = settings
    for look in (viewer.look, ed.path.look):
        w = look["overlays"]["watermark"]
        assert w["show"] and w["text"] == "A. Tester"
    box.text.setText("My Group")
    box.text.editingFinished.emit()
    assert viewer.look["overlays"]["watermark"]["text"] == "My Group" and ed.path.look["overlays"]["watermark"]["text"] == "A. Tester"
    assert Author(settings).name() == "My Group"  # another session
    ed.new_path()
    assert ed.path.look["overlays"]["watermark"]["text"] == "My Group"
    f = str(tmp_path / "p.json")
    ed.path.save(f)
    settings.clear()
    ed.saved = ed.history[ed.hpos]
    ed.open_path(f)
    assert ed.path.look["overlays"]["watermark"]["text"] == "My Group"  # the path's, whoever opens it
    # an older path: unticked; ticking it signs it
    ed.path.look["overlays"]["watermark"].update(show=False, text="")
    settings.clear()
    ed.panel.refresh()
    ed.panel.overlays.rows["watermark"]["show"].setChecked(True)
    assert ed.path.look["overlays"]["watermark"]["text"] == "A. Tester" == ed.panel.overlays.text.text()


def test_system_name(monkeypatch):
    """git's user, else the account's full name, else its login."""
    import subprocess
    from types import SimpleNamespace

    from plouf.gui import author

    def name(git, full="Full Name,room,phone"):
        def run(*a, **k):
            if isinstance(git, Exception):
                raise git
            return SimpleNamespace(returncode=0 if git else 1, stdout=git)

        monkeypatch.setattr(subprocess, "run", run)
        monkeypatch.setattr("pwd.getpwnam", lambda u: SimpleNamespace(pw_gecos=full))
        monkeypatch.setattr("getpass.getuser", lambda: "login")
        author.system_name.cache_clear()
        return author.system_name()

    try:
        assert name("Git Name\n") == "Git Name"
        assert name("") == "Full Name" == name(FileNotFoundError()) == name(subprocess.TimeoutExpired("git", 2))
        assert name("", full="") == "login"
    finally:
        author.system_name.cache_clear()


def test_the_instant_views_and_the_renders_write_the_same_legend(qapp, viewer, sim, monkeypatch):
    """Editor.legend against FrameRenderer.render's, for the units, a slice and a quantity."""
    from plouf.render import frame
    from plouf.scenes import LayerScenes

    ed, vm = viewer.ed, viewer
    written = []
    monkeypatch.setattr(frame, "compose", lambda planes, state, look, sinks, stars, legend, shape: written.append(legend))
    sc = LayerScenes("native")
    sc.load(sim.dumps[1])
    ed.path.look["show_sinks"] = vm.look["show_sinks"] = False
    vm.live.dump = 1.0

    def same():
        frame.FrameRenderer(sc).render(vm.live, 32, 18, vm.look)
        assert vm.legend(vm.live) == written[-1]
        return written[-1]

    a = same()
    assert a.time == "t = 0.10 Myr" and a.length_unit == "pc" and a.height == pytest.approx(vm.live.frame_height, rel=1e-6)
    assert [b.label for b in a.colorbars] == ["log Σ [M☉/pc²]"]
    ed.set_units(length="au", column="g/cm²")
    b = same()
    assert b.length_unit == "au" and b.colorbars[0].label == "log Σ [g/cm²]"
    assert (b.colorbars[0].lo, b.colorbars[0].hi) == pytest.approx(vm.live.clim)  # stored in cgs
    vm.live.slice = True
    assert same().colorbars[0].label == "log ρ [g/cm³]"
    vm.look["layers"]["gas"].update(quantity="density", scale="linear")
    vm.live.clim = (0.0, 1e-20)
    c = same().colorbars[0]
    assert c.label == "density [g/cm³]" and (c.lo, c.hi) == pytest.approx((0.0, 1e-20))
    vm.look["layers"]["gas"]["show"] = False
    assert same().colorbars == ()


def test_movie_export_goes_through_the_render_process(editor, tmp_path, monkeypatch):
    f = str(tmp_path / "frame.png")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (f, "")))
    editor.export_frame()
    r = editor.render_client.requests[-1]
    assert r["save"] == f and (r["nx"], r["ny"]) == tuple(editor.path.resolution)


def test_up_buttons_set_up_exactly(editor):
    editor.live.up = np.array([0.1, 0.2, 0.9])
    editor.panel.camera._set_up(2)
    np.testing.assert_array_equal(editor.live.up, [0, 0, 1])


def test_proxy_follows_the_dump(qapp, editor, sim):
    editor.key_current()
    editor.live.dump = 3
    editor.live_changed()
    assert wait(qapp, lambda: editor.proxy_path == sim.dumps[3])
    vf = editor.viewfinder
    vf.proxy_image()  # drawn in the background
    assert wait(qapp, vf.proxy_ready)
    img = vf.proxy_image()
    assert img is not None and img.width() > 0


def test_retime_segment_from_the_editor_and_by_shift_dragging_a_key(qapp, editor):
    for t, dolly in ((0.0, None), (1.0, 0.7), (2.0, 0.7)):
        editor.set_time(t)
        if dolly:
            editor.live.dolly(dolly)
        editor.key_current()
    editor.set_time(0.5)
    editor.set_segment_duration(editor.path.segment_at(editor.t), 3.0)
    assert [k.t for k in editor.path.keyframes] == [0, 3, 4] and editor.path.duration == 12
    editor.undo()
    assert [k.t for k in editor.path.keyframes] == [0, 1, 2]

    tl = editor.timeline
    qapp.processEvents()
    x1, x2 = tl.tx(1.0), tl.tx(3.0)  # shift-drag key 2 from 1 s to 3 s: key 3 follows
    for kind, x, buttons in ((QtCore.QEvent.Type.MouseButtonPress, x1, Qt.MouseButton.LeftButton),
                             (QtCore.QEvent.Type.MouseMove, x2, Qt.MouseButton.LeftButton),
                             (QtCore.QEvent.Type.MouseButtonRelease, x2, Qt.MouseButton.NoButton)):  # fmt: skip
        pt = QPointF(x, 40)
        ev = QtGui.QMouseEvent(kind, pt, tl.mapToGlobal(pt), Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.ShiftModifier)
        QtWidgets.QApplication.sendEvent(tl, ev)
    assert [k.t for k in editor.path.keyframes] == pytest.approx([0, 3, 4])
    assert editor.path.keyframes[0].stretch == pytest.approx(3.0)
    assert editor.history[editor.hpos] == editor.path.to_dict()  # committed for undo


def test_render_dialog_stereo_option(qapp):
    from plouf.gui.inspectors import RenderDialog

    dlg = RenderDialog(None, "/tmp/out", 10)
    assert not dlg.angle.isEnabled() and dlg.mp4.isEnabled()
    dlg.stereo.setChecked(True)
    assert dlg.angle.isEnabled() and not dlg.mp4.isEnabled() and dlg.angle.value() == 4.0


def test_a_camera_path_picked_in_the_dumps_dialog_is_opened(qapp, editor, sim, tmp_path, monkeypatch):
    """The dialog shown at startup without dumps: picking a path file opens it, not as a dump."""
    from plouf.path.camera import CamState
    from plouf.path.campath import CameraPath, Keyframe

    p = CameraPath(keyframes=[Keyframe(0, CamState(pos=[0, -3, 1], target=[0, 0, 0], up=[0, 0, 1], dump=2))], dumps=sim.dumps[:3])
    f = str(tmp_path / "p.json")
    p.save(f)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([f], "")))
    editor.add_dumps()
    assert editor.path_file == f and editor.path.dumps == sim.dumps[:3] and len(editor.path.keyframes) == 1
    assert wait(qapp, lambda: editor.render_client.requests[-1]["dump"] == sim.dumps[2], 5)  # rendered from its dumps

    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a)))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([f, sim.dumps[0]], "")))
    editor.add_dumps()
    assert warned and editor.path.dumps == sim.dumps[:3]  # mixed selection: nothing changes


def test_dumps_from_a_folder(qapp, editor, sim, tmp_path, monkeypatch):
    from plouf.gui.app import expand_dumps

    editor.path.dumps = sim.dumps[:1]
    pick = lambda folder: monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder)))  # noqa: E731
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a)))
    pick("")
    editor.add_dump_folder()  # cancelled
    pick(tmp_path)
    editor.add_dump_folder()  # none there
    assert len(warned) == 1 and editor.path.dumps == sim.dumps[:1]
    pick(sim.dir)
    editor.add_dump_folder()
    assert editor.path.dumps == sim.dumps
    assert wait(qapp, lambda: editor.path.tracks is not None and editor.path.tracks.ndump == len(sim.dumps))
    assert expand_dumps([str(sim.dir)]) == sim.dumps and expand_dumps([sim.dumps[2]]) == [sim.dumps[2]]


def test_dumps_without_gas(qapp, tmp_path, monkeypatch):
    """The main layer is what there is (here dark matter), under its own name; the stars are a layer to tick."""
    from collisionless import CollisionlessReader, write_run

    from plouf.data.readers import READERS
    from plouf.gui import app as gui_app

    monkeypatch.setitem(READERS, "collisionless", CollisionlessReader)
    cache = gui_app.ProxyCache  # read by threads: the worker processes do not know this format
    monkeypatch.setattr(gui_app, "ProxyCache", lambda *a, **k: cache(*a, **{**k, "processes": False}))
    dumps = [write_run(tmp_path / f"run_{i}.npz", time=1.0 + i) for i in range(2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        vm = ed.viewmode
        assert wait(qapp, lambda: ed.path.tracks is not None and vm.sample is not None)
        assert ed.dump_layers() == [("gas", "particles"), ("stars", "particles")] and ed.main_layer() == "dark_matter"
        rows = vm.panel.look_panels.rows
        assert rows["gas"]["section"].title() == "Dark matter" and rows["stars"]["section"].title() == "Stars"
        assert ed.path.tracks.nsink == 0 and "sink" not in ed.track_methods() and "group" in ed.track_methods()
        assert vm.panel.sink_look.isHidden() and ed.panel.sink_look.isHidden()  # nothing to say about sinks
        assert not vm.layer_samples
        rows["stars"]["show"].setChecked(True)
        assert wait(qapp, lambda: "stars" in vm.layer_samples)
        assert ed.proxy_layers() == (["stars"], {})
        ed.path.dumps = []
        vm.panel.refresh()
        assert rows["gas"]["section"].title() == "Gas"  # nothing loaded
    finally:
        close_editor(qapp, ed)


def test_a_grid_in_the_window(qapp, tmp_path, monkeypatch):
    """
    Gas cells, dark matter and stars: framed, with an instant view and ranges of their own; what is not on a grid can be followed
    once drawn. Without an instant view (a new kind of data), the real render is asked for at once, again if the window is resized meanwhile.
    """
    from ramses import octree, write_output

    from plouf.data import previews
    from plouf.gui import app as gui_app
    from plouf.path.camera import project

    tree = octree(lambda x, level: x[..., 0] < 0.5, 2, 3)
    rng = np.random.default_rng(4)
    clump = 0.5 + 0.02 * rng.normal(size=(3, 300))
    p = [*clump, *np.zeros((3, 300)), np.full(300, 1e-3), np.arange(1, 301, dtype="<i4"), np.full(300, 3, "<i4"), np.where(np.arange(300) < 100, -1.0, 0.0), np.zeros(300)]
    dumps = [write_output(tmp_path, i, tree, lambda x, level: [1 + x[:, 0], *np.zeros((3, len(x))), x[:, 1]], p, nstar=100, time=0.1 * i) for i in (1, 2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        vm, rows = ed.viewmode, ed.viewmode.panel.look_panels.rows
        assert ed.dump_layers() == [("gas", "amr"), ("dark_matter", "particles"), ("stars", "particles")]
        assert wait(qapp, lambda: vm.sample is not None and ed.path.tracks is not None)
        np.testing.assert_allclose(vm.live.target, [0.5, 0.5, 0.5], atol=0.13)  # (cells of 1/4 and 1/8)
        assert vm.sample_values["whole"] and ed.track_methods(vm.look) == []  # nothing on a grid to follow
        vm.panel.refresh()
        assert "draw the dark matter or stars" in vm.panel.tracking.label.text()
        rows["dark_matter"]["show"].setChecked(True)
        assert wait(qapp, lambda: "dark_matter" in vm.layer_samples and vm.look["layers"]["dark_matter"]["clim"] is not None)
        assert vm.look["layers"]["dark_matter"]["clim"] != list(vm.live.clim)  # fitted on it
        assert ed.track_methods(vm.look) == ["particle", "group"] and ed.pick_layer(vm.look) == "dark_matter"
        assert "click the dark matter for" in vm.panel.tracking.label.text()
        sx, sy, _ = project(vm.live, np.full((1, 3), 0.5), 320, 180)
        key = vm.pick_target(vm.live, 320, 180, sx[0], sy[0])
        assert ed.targets[key]["layer"] == "dark_matter"
        np.testing.assert_allclose(ed.targets[key]["center"], 0.5, atol=0.05)
        vm.select_target(key)
        assert wait(qapp, lambda: ed.path.has(key))
        rows["stars"]["show"].setChecked(True)
        assert ed.pick_layer(vm.look) == "stars"  # the uppermost
        ed.set_mode("movie")  # its first range fitted too (the brightest columns: the frames differ)
        assert wait(qapp, lambda: ed.sample is not None)
        assert ed.live.clim[1] == pytest.approx(vm.live.clim[1], abs=0.3)
    finally:
        close_editor(qapp, ed)

    monkeypatch.delitem(previews.PREVIEWS, "amr")
    cache = gui_app.ProxyCache  # read by threads: the worker processes have their own list
    monkeypatch.setattr(gui_app, "ProxyCache", lambda *a, **k: cache(*a, **{**k, "processes": False}))
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        vm, client = ed.viewmode, ed.render_client
        assert wait(qapp, lambda: dumps[0] in ed.proxy.missing and client.requests)
        n = len(client.requests)
        ed.resize(ed.width() + 160, ed.height() + 90)
        qapp.processEvents()
        vm.canvas.repaint()
        assert wait(qapp, lambda: len(client.requests) > n, 3)
        nx, ny = vm.preview_size()
        assert (client.requests[-1]["nx"], client.requests[-1]["ny"]) == (nx, ny)
        quantity = vm.panel.look_panels.rows["gas"]["quantity"]
        assert "pressure" in [quantity.itemData(i) for i in range(quantity.count())]
    finally:
        close_editor(qapp, ed)


def test_the_sinks_section_is_there_if_a_dump_has_sinks(qapp, tmp_path, monkeypatch):
    """Those formed and gone between the first and the last dump count too, once the trajectories are read."""
    from phantom import write_dump

    x = np.random.default_rng(0).normal(size=(4, 200))
    gas = {"x": x[0], "y": x[1], "z": x[2], "h": np.full(200, 0.3)}
    sink = {"x": np.zeros(1), "y": np.zeros(1), "z": np.zeros(1), "m": np.ones(1), "h": np.full(1, 0.01)}
    dumps = [str(tmp_path / f"d_{i}") for i in range(3)]
    for i, d in enumerate(dumps):
        write_dump(d, float(i), gas, sink if i == 1 else None)
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps[::2]), monkeypatch)
    try:
        sections = [ed.viewmode.panel.sink_look, ed.panel.sink_look]
        assert sections[0].isHidden()  # the first and the last dump have none
        assert wait(qapp, lambda: ed.path.tracks is not None)
        assert all(s.isHidden() for s in sections) and "sink" not in ed.track_methods()
        ed.set_dumps(dumps)
        assert wait(qapp, lambda: ed.path.tracks is not None and ed.path.tracks.ndump == 3)
        assert not any(s.isHidden() for s in sections) and "sink" in ed.track_methods()
    finally:
        close_editor(qapp, ed)


def test_ramses_outputs_in_the_window(qapp, tmp_path, monkeypatch):
    """Outputs of a cosmological run: picked by a file of theirs, each with its own age and units in the texts of the views."""
    from ramses import octree, write_output

    tree = octree(lambda x, level: x[..., 0] < 0.5, 2, 3)
    rng = np.random.default_rng(1)
    p = [*rng.random((3, 500)), *np.zeros((3, 500)), np.ones(500), np.arange(1, 501, dtype="<i4"), np.full(500, 3, "<i4")]
    dumps = [write_output(tmp_path, i, tree, particles=p, time=-0.5 / i, units={"unit_l": 1e26 * a, "unit_d": 1e-29 / a**3, "unit_t": 4e17 * a**2},
                          info={"H0": 70.0, "omega_m": 0.3, "omega_l": 0.7, "aexp": a}) for i, a in ((1, 0.5), (2, 1.0))]  # fmt: skip
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps[:1]), monkeypatch)
    try:
        vm = ed.viewmode
        picked = [os.path.join(d, f) for d in dumps for f in ("info_00001.txt", "amr_00002.out00001") if os.path.exists(os.path.join(d, f))]
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: (picked, "")))
        ed.add_dumps()
        assert ed.path.dumps == dumps
        assert wait(qapp, lambda: ed.path.tracks is not None and ed.path.tracks.ndump == 2 and vm.sample is not None)
        assert vm.panel.look_panels.rows["gas"]["section"].title() == "Dark matter"
        look = vm.look
        ages, heights = [], []
        for i in range(2):
            vm.set_dump(i)
            leg = ed.legend(vm.live, look)
            assert ed.dump_time_text(i) == leg.time
            ages.append(leg.time)
            heights.append(leg.height)
        assert ages == ["t = 5.75 Gyr", "t = 13.47 Gyr"]  # of the universe
        assert heights[1] == pytest.approx(2 * heights[0])  # the box has grown
    finally:
        close_editor(qapp, ed)


# ---------------------------------------------------------------------- view / navigate mode


def test_starts_in_view_mode(viewer, sim):
    ed = viewer.ed
    assert ed.mode == "view" and ed.stack.currentWidget() is viewer
    assert not ed.movie_menus[0].menuAction().isVisible()
    assert all(not a.isEnabled() for a in ed.movie_actions) and all(not s.isEnabled() for s in ed.movie_shortcuts)
    assert viewer.proxy_path == sim.dumps[0] and viewer.live.dump == 0
    assert ed.sample is None  # the movie editor's proxy is not read until it is shown


def test_path_option_starts_in_the_movie_editor(qapp, sim, monkeypatch, tmp_path):
    ed = make_editor(qapp, sim, monkeypatch, path=str(tmp_path / "new.json"))
    try:
        assert ed.mode == "movie" and ed.stack.currentWidget() is ed.movie_page
        assert all(a.isEnabled() for a in ed.movie_actions) and not any(a.isEnabled() for a in ed.viewmode.actions.values())
    finally:
        close_editor(qapp, ed)


def test_view_keys_are_splash_like_and_follow_the_layout(viewer):
    keys = {n: [k.toString() for k in a.shortcuts()] for n, a in viewer.actions.items()}
    assert "Space" in keys["next"] and "B" in keys["prev"] and "P" in keys["play"]
    assert keys["view1"] == ["1"]
    viewer.ed.set_keyboard("azerty")
    assert [k.toString() for k in viewer.actions["view1"].shortcuts()] == ["1", "&"]


def test_step_through_the_dumps(qapp, viewer, sim):
    viewer.actions["next"].trigger()
    assert viewer.dump_index() == 1
    assert wait(qapp, lambda: viewer.proxy_path == sim.dumps[1])  # its gas is shown
    viewer.actions["prev"].trigger()
    assert viewer.dump_index() == 0
    viewer.actions["next10"].trigger()
    assert viewer.dump_index() == 4  # clamped to the last dump
    viewer.actions["first"].trigger()
    assert viewer.dump_index() == 0
    assert viewer.player.slider.value() == 0


def test_space_and_b_keys(qapp, viewer):
    from PyQt6.QtTest import QTest

    ed = viewer.ed
    ed.activateWindow()
    if not QTest.qWaitForWindowActive(ed, 2000):
        pytest.skip("no active window on this Qt platform: shortcuts are not delivered")
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Space)
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Space)
    assert viewer.dump_index() == 2
    QTest.keyClick(viewer.canvas, Qt.Key.Key_B)
    assert viewer.dump_index() == 1
    assert not ed.playing  # the movie editor's Space is off in the view mode


def test_zoom_and_axis_views(viewer):
    fov = viewer.live.fov
    viewer.actions["zoom_in"].trigger()
    assert viewer.live.fov < fov
    d = viewer.live.distance
    viewer.actions["view7"].trigger()
    np.testing.assert_allclose(viewer.live.basis()[0], [0, 0, -1], atol=1e-12)  # looking down from +Z
    assert viewer.live.distance == pytest.approx(d)


def test_follow_a_sink_through_the_dumps(viewer):
    viewer.select_target(0)
    viewer.follow("ride")
    off = viewer.live.pos - viewer.live.target
    np.testing.assert_allclose(viewer.live.target, sink_pos(0, 0), atol=1e-6)
    viewer.step_dump(2)
    np.testing.assert_allclose(viewer.live.target, sink_pos(0, 2), atol=1e-6)  # the star stays in the centre
    np.testing.assert_allclose(viewer.live.pos - viewer.live.target, off, atol=1e-9)
    viewer.actions["look_at"].trigger()  # T while following: stop
    assert viewer.live.follow is None
    viewer.actions["look_at"].trigger()
    assert viewer.live.follow == 0 and not viewer.live.ride
    p = viewer.live.pos.copy()
    viewer.step_dump(1)
    np.testing.assert_allclose(viewer.live.pos, p)  # look at: the camera stays, it turns
    np.testing.assert_allclose(viewer.live.target, sink_pos(0, 3), atol=1e-6)


def test_play_through_the_dumps_stops_at_the_end(qapp, viewer):
    viewer.player.rate.setValue(60)
    viewer.actions["play"].trigger()
    assert viewer.playing and viewer.player.buttons["play"].symbols == "⏸"
    assert wait(qapp, lambda: not viewer.playing, 10)
    assert viewer.dump_index() == 4


def test_modes_have_independent_cameras(qapp, viewer):
    ed = viewer.ed
    ed.set_mode("movie")
    assert wait(qapp, lambda: ed.sample is not None)
    movie = ed.live.copy()
    ed.set_mode("view")
    viewer.live.dolly(0.3)
    viewer.step_dump(3)
    viewer.live_changed()
    assert ed.live.same_view(movie)
    ed.set_mode("movie")
    ed.live.fov = 20.0
    ed.live_changed()
    assert viewer.live.fov != 20.0 and viewer.dump_index() == 3


def test_view_renders_and_saves_images(qapp, viewer, sim, tmp_path, monkeypatch):
    be = viewer.render_client
    viewer.step_dump(2)
    viewer.request_refine()
    r = be.requests[-1]
    assert r["dump"] == sim.dumps[2] and r["fmt"] == "phantom" and r["save"] is None
    assert r["nx"] == int(viewer.canvas.width() * viewer.render_scale)
    be.answer()
    assert viewer.preview_valid()
    viewer.toggle_help()
    assert not viewer.canvas.grab().isNull()  # the HUD and the key help paint

    f = str(tmp_path / "view.png")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (f, "")))
    viewer.panel.export_width.setValue(320)
    viewer.actions["save_image"].trigger()
    r = be.requests[-1]
    assert r["save"] == f and r["nx"] == 320 and r["ny"] == round(320 / viewer.aspect())
    be.answer()
    assert f in viewer.ed.statusBar().currentMessage()


def test_export_window():
    """gui/figure.py ExportWindow: grabbed, moved and resized, in the view, square and centred when asked."""
    from plouf.gui.figure import MIN_SIZE, ExportWindow

    asp = 1.6
    w = ExportWindow(asp)
    box = lambda: (w.x - w.w / 2, w.x + w.w / 2, w.y - w.h / 2, w.y + w.h / 2)  # noqa: E731
    assert w.handle(0, 0, 0.02) == (0, 0) and w.handle(0.64, 0, 0.02) == (1, 0) and w.handle(-0.65, -0.41, 0.02) == (-1, -1)
    assert w.handle(0.7, 0, 0.02) is None
    w.resize((1, 1), 0.2, 0.1, asp)
    assert box() == pytest.approx((-0.64, 0.2, -0.4, 0.1))  # the opposite corner stays
    w.resize((-1, 0), 5.0, 0.3, asp)
    assert w.w == MIN_SIZE and box()[1] == pytest.approx(0.2)  # not past the opposite edge
    w.move(10, 10, asp)
    assert box()[1] == pytest.approx(asp / 2) and box()[3] == pytest.approx(0.5)  # stays in the view
    rng = np.random.default_rng(0)
    for square in (False, True):
        for centred in (False, True):
            w.square, w.centred = square, centred
            w.fit(asp)
            for _ in range(200):
                h = tuple(rng.integers(-1, 2, 2))
                before = box()
                if h == (0, 0):
                    w.move(*rng.normal(size=2), asp)
                else:
                    w.resize(h, *rng.normal(scale=0.5, size=2), asp)
                    if not centred:
                        for i, hd in enumerate(h):
                            if hd:
                                k = 2 * i + (0 if hd > 0 else 1)
                                assert box()[k] == pytest.approx(before[k])
                x0, x1, y0, y1 = box()
                assert x0 >= -asp / 2 - 1e-9 and x1 <= asp / 2 + 1e-9 and y0 >= -0.5 - 1e-9 and y1 <= 0.5 + 1e-9
                assert min(w.w, w.h) >= MIN_SIZE and (not square or w.w == w.h) and (not centred or w.x == w.y == 0)
    w.fit(0.5)  # the view got narrower
    assert w.w == w.h <= 0.5


def test_scientific_figure(qapp, viewer, sim, tmp_path, monkeypatch):
    """Opened: orthographic, the window on the view; saved: that window at full resolution; closed: the camera of before."""
    from PyQt6.QtTest import QTest

    be, box, cv = viewer.ed.render_client, viewer.panel.figure, viewer.canvas
    before = viewer.live.copy()
    assert box.isHidden() and not viewer.live.ortho
    viewer.actions["figure"].trigger()
    assert box.on and not box.isHidden() and viewer.live.ortho and not viewer.tools.ortho.isEnabled()
    assert viewer.live.frame_height == pytest.approx(before.frame_height)

    def drag(*pts, button=Qt.MouseButton.LeftButton):
        p = [QtCore.QPoint(round(cv.width() / 2 + x * cv.height()), round(cv.height() / 2 + y * cv.height())) for x, y in pts]
        QTest.mousePress(cv, button, pos=p[0])
        for q in p[1:]:
            QTest.mouseMove(cv, q)
        QTest.mouseRelease(cv, button, pos=p[-1])

    w, cam = box.area, viewer.live.copy()
    drag((w.w / 2, 0.4), (0.3, 0.2))  # its corner
    assert (w.x + w.w / 2, w.y + w.h / 2) == pytest.approx((0.3, 0.2), abs=0.01)
    x, y = w.x, w.y
    drag((x, y), (x + 0.1, y + 0.05))  # its inside
    assert (w.x, w.y) == pytest.approx((x + 0.1, y + 0.05), abs=0.01)
    assert viewer.live.same_view(cam)
    drag((w.x, 0.45), (w.x + 0.1, 0.45), (w.x + 0.2, 0.45))  # out of it: the view turns
    assert not viewer.live.same_view(cam)
    assert wait(qapp, lambda: cv.grab() and cv.proxy_ready())
    assert cv._overlays[1] == []  # the overlays are not in the figure, nor on the view now

    viewer.panel.export_width.setValue(1000)
    size = box.picture_size()  # written on the window
    assert size == (1000, round(1000 * w.h / w.w))
    box.square.setChecked(True)
    box.centred.setChecked(True)
    assert w.w == w.h and w.x == w.y == 0
    box.title_edit.setText("My figure")
    box.time_opacity.setValue(0.5)
    box.font_size.setValue(14)
    box.background.setCurrentText("dark")
    viewer.panel.export_width.setValue(400)
    asked = {}
    f = str(tmp_path / "fig")

    def dialog(parent, title, name, filters):
        asked.update(name=name, filters=filters)
        return f, "PDF (*.pdf)"

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(dialog))
    n = len(be.requests)
    box.save_button.click()
    r = be.requests[-1]
    assert len(be.requests) == n + 1 and r["save"] == f + ".pdf" and (r["nx"], r["ny"]) == (400, 400) == box.picture_size()
    assert asked == {"name": "sim_00000_figure.png", "filters": "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"}
    assert r["figure"] == {"title": "My figure", "time_opacity": 0.5, "font_size": 14, "dark": True}
    assert r["state"]["ortho"] and np.allclose(r["state"]["target"], viewer.live.target)
    from plouf.path.camera import CamState

    assert CamState.from_dict(r["state"]).frame_height == pytest.approx(w.h * viewer.live.frame_height)
    assert r["look"]["slice_sinks"] * w.h == pytest.approx(viewer.look["slice_sinks"])  # the sinks a slice of the view shows
    (tmp_path / "fig.pdf").write_text("mine")  # a name completed into an existing file: not overwritten
    box.save_button.click()
    assert len(be.requests) == n + 1 and "already exists" in viewer.ed.statusBar().currentMessage()

    viewer.actions["deselect"].trigger()  # Esc
    assert not box.on and box.isHidden() and viewer.tools.ortho.isEnabled()
    assert viewer.live.same_view(before)
    assert wait(qapp, lambda: cv.grab() and cv.proxy_ready())
    cv.grab()
    assert cv._overlays[1]  # back
    # another dump meanwhile: only the projection comes back
    viewer.open_figure()
    viewer.live.dolly(0.5)
    viewer.set_dump(2)
    pos = viewer.live.pos.copy()
    box.close_button.click()
    assert not viewer.live.ortho and viewer.live.dump == 2 and np.allclose(viewer.live.pos, pos)


def test_opening_a_path_switches_to_the_movie_editor(viewer, sim, tmp_path):
    from plouf.path.camera import CamState
    from plouf.path.campath import CameraPath, Keyframe

    p = CameraPath(keyframes=[Keyframe(0, CamState(pos=[0, -3, 1], target=[0, 0, 0], up=[0, 0, 1]))], dumps=sim.dumps)
    f = str(tmp_path / "p.json")
    p.save(f)
    viewer.ed.open_path(f)
    assert viewer.ed.mode == "movie" and viewer.ed.mode_actions["movie"].isChecked()


def test_proxy_follows_the_view_size_and_is_coarser_while_moving(qapp, viewer):
    from plouf.gui.qtutil import fit_rect
    from plouf.gui.viewfinder import PROXY_FAST_PIXELS, PROXY_PIXELS

    cv = viewer.canvas
    assert wait(qapp, lambda: viewer.sample is not None)  # (the first view's ranges are fitted then: a change of view)
    viewer.ed.resize(1800, 1000)
    qapp.processEvents()
    rect = fit_rect(cv.width(), cv.height(), viewer.aspect())
    cv.proxy_image(rect)
    assert wait(qapp, lambda: not cv._fast)  # at rest again
    w, h = cv.proxy_size(rect, False)
    dpr = cv.devicePixelRatioF()
    assert abs(w - min(rect.width() * dpr, (PROXY_PIXELS * rect.width() / rect.height()) ** 0.5)) <= 1  # not 480 px

    def drawn():  # the proxy is drawn in a background thread: ask, wait for it, take it
        cv.proxy_image(rect)
        fast = cv._fast
        assert wait(qapp, cv.proxy_ready)
        return cv._proxy[1], fast

    img, fast = drawn()
    assert img.width() == w and not fast  # at rest
    viewer.live.dolly(0.9)
    img, fast = drawn()  # the view changed: coarse
    assert img.width() * img.height() <= PROXY_FAST_PIXELS * 1.01 and fast
    assert wait(qapp, lambda: not cv._fast, 3)  # settled
    assert drawn()[0].width() == w


def test_proxy_updates_while_dragging(qapp, viewer, monkeypatch):
    """The view changes faster than a proxy is drawn (dragging): proxies keep being shown, not only at the end."""
    from plouf.gui.qtutil import fit_rect
    from plouf.render import proxy

    splat = proxy.splat_sph

    def slow_splat(*a, **k):  # a proxy as slow as a real sample's (tens of ms)
        time.sleep(0.03)
        return splat(*a, **k)

    monkeypatch.setattr(proxy, "splat_sph", slow_splat)
    cv = viewer.canvas
    rect = fit_rect(cv.width(), cv.height(), viewer.aspect())
    shown = set()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.6:  # a mouse move every 5 ms
        viewer.live.turntable(0.002, 0.0)
        viewer.live_changed()
        cv.proxy_image(rect)
        qapp.processEvents()
        if cv._proxy[0] is not None:
            shown.add(cv._proxy[0])
        time.sleep(0.005)
    assert len(shown) >= 5  # ~20 coarse proxies drawn during the drag, each shown


def test_frame_rate_option_counts_the_new_images_shown(qapp, viewer, monkeypatch):
    """View → Show frame rate: off by default (nothing counted), then the new images per second, saved in the settings."""
    from plouf.gui import viewfinder

    ed, cv = viewer.ed, viewer.canvas
    assert not ed.fps_action.isChecked() and not cv.show_fps
    cv.proxy_image()
    assert wait(qapp, cv.proxy_ready)  # a first proxy to show
    cv.repaint()
    assert not cv._shown  # off: nothing counted
    ed.fps_action.trigger()
    assert cv.show_fps and ed.settings.value("show_fps", type=bool)
    cv.repaint()
    cv.repaint()  # the same image again: not a new frame
    assert len(cv._shown) == 1
    for _ in range(5):  # the view changes: each new proxy drawn is a frame
        viewer.live.turntable(0.01, 0.0)
        viewer.live_changed()
        assert wait(qapp, lambda: cv.proxy_ready() and cv._proxy[1] is not cv._last_img)
        cv.repaint()
    assert len(cv._shown) == 6 and cv.fps() > 0 and cv.proxy_ms is not None
    assert "fps" in cv.fps_text() and "proxy" in cv.fps_text()
    monkeypatch.setattr(viewfinder.time, "perf_counter", lambda t=time.perf_counter() + 2: t)
    assert cv.fps() == 0.0  # still for more than the window
    ed.fps_action.trigger()
    assert not cv.show_fps and not ed.settings.value("show_fps", type=bool)


def test_view_repaints_when_a_new_proxy_is_drawn_not_per_mouse_move(qapp, viewer, monkeypatch):
    """A camera change asks for its proxy; the view repaints when it is drawn (not to show the previous image again)."""
    from plouf.render import proxy

    splat = proxy.splat_sph
    monkeypatch.setattr(proxy, "splat_sph", lambda *a, **k: (time.sleep(0.02), splat(*a, **k))[1])
    cv = viewer.canvas
    cv.proxy_image()
    assert wait(qapp, cv.proxy_ready)
    qapp.processEvents()
    paints = []
    paint = cv.paintEvent

    def counted(ev):  # a Qt virtual: must return None (PyQt aborts otherwise)
        paints.append(cv._proxy[1])
        paint(ev)

    monkeypatch.setattr(cv, "paintEvent", counted)
    for _ in range(40):  # mouse moves every 2 ms, faster than the proxies
        viewer.live.turntable(0.002, 0.0)
        viewer.live_changed()
        qapp.processEvents()
        time.sleep(0.002)
    assert wait(qapp, cv.proxy_ready)
    qapp.processEvents()
    images = {id(i) for i in paints}
    assert 2 <= len(images) and len(paints) <= len(images) + 3  # one paint per new image, not 40
    assert paints[-1] is cv._proxy[1]  # the last view is shown


def test_proxy_stars_are_drawn_with_the_gas_not_ahead_of_it(qapp, viewer):
    """The star dots are on the proxy image, from its camera: a newer camera (proxy not drawn yet) does not move them."""
    from plouf.path.camera import project

    cv = viewer.canvas
    viewer.set_dump(3)  # every sink alive
    viewer.look.update(sinks="stars", show_gas=False, show_cores=False)  # only the stars, on black
    for o in viewer.look["overlays"].values():
        o["show"] = False
    viewer.live.exposure = 3.0  # bright dots
    viewer.live_changed()
    assert wait(qapp, lambda: viewer.proxy_path == viewer.dump_path() and cv.proxy_ready())
    sinks = viewer.display_sinks()
    assert len(sinks["star_pos"]) >= 2

    def stars_at(img, cam):
        """Bright pixels of img near the stars seen by cam, and elsewhere."""
        a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())
        lum = a[:, : 4 * img.width()].reshape(img.height(), img.width(), 4)[..., :3].max(axis=2)
        sx, sy, _ = project(cam, sinks["star_pos"], img.width(), img.height())
        near = np.zeros(lum.shape, bool)
        for x, y in zip(sx, sy):
            if np.isfinite(x) and 0 <= x < img.width() and 0 <= y < img.height():
                near[max(int(y) - 6, 0) : int(y) + 7, max(int(x) - 6, 0) : int(x) + 7] = True
        return (lum[near] > 60).sum(), (lum[~near] > 60).sum()

    old = cv._proxy_cam
    on, off = stars_at(cv._proxy[1], old)
    assert on > 0 and off == 0  # the stars are on the proxy image, where its camera sees them
    viewer.live.turntable(0.6, 0.0)  # a new view; its proxy is not drawn yet
    cv._worker.close()  # (and will not be: the screen keeps showing the previous image)
    viewer.live_changed()
    viewer.ed.statusBar().clearMessage()
    shot = cv.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGB32)
    from plouf.gui.qtutil import fit_rect

    r = fit_rect(cv.width(), cv.height(), viewer.aspect()).toAlignedRect()
    view = shot.copy(r)
    p = QtGui.QPainter(view)  # blank the HUD text bands (white text, top and bottom)
    p.fillRect(0, 0, view.width(), 40, QtGui.QColor(0, 0, 0))
    p.fillRect(0, view.height() - 24, view.width(), 24, QtGui.QColor(0, 0, 0))
    p.end()
    on, off = stars_at(view, old)
    assert on > 0 and off == 0  # on screen: the stars of the image shown, not of the live camera
    assert stars_at(view, viewer.live)[1] > 0  # (the live camera would put them elsewhere)


def test_sink_mode_in_the_panels(viewer):
    panel = viewer.panel
    assert viewer.look["sinks"] == "markers" and panel.sink_look.thr.isHidden()
    panel.sink_look.mode.setCurrentIndex(panel.sink_look.mode.findData("cluster"))
    assert viewer.look["sinks"] == "cluster" and not panel.sink_look.thr.isHidden()
    panel.sink_look.thr.setValue(0.05)
    assert viewer.look["star_max_racc_pc"] == 0.05
    sk = viewer.display_sinks()
    assert sorted(sk["star_id"]) == [0, 1, 2]  # the 0.02 pc core is now under the threshold
    ed = viewer.ed
    assert ed.path.look["sinks"] == "markers"  # the movie's look is independent
    ed.panel.sink_look.mode.setCurrentIndex(ed.panel.sink_look.mode.findData("stars"))
    assert ed.path.look["sinks"] == "stars" and viewer.look["sinks"] == "cluster"


@pytest.mark.parametrize("mode, stars, discs, threshold, markers", [
    ("markers", False, True, False, True),
    ("cluster", True, True, True, False),
    ("stars", True, False, False, False),
])  # fmt: skip
def test_sink_panels_show_only_the_controls_of_the_mode(viewer, mode, stars, discs, threshold, markers):
    ed = viewer.ed
    ed.set_mode("movie")
    for panel, sl, expo in ((viewer.panel, viewer.panel.sink_look, viewer.panel.look_panels.expo),
                            (ed.panel, ed.panel.sink_look, ed.panel.look_panels.expo)):  # fmt: skip
        sl.mode.setCurrentIndex(sl.mode.findData(mode))
        ed.panel.refresh()
        shown = lambda w: not w.isHidden()  # noqa: E731
        assert shown(sl.star_row) == shown(sl.spike) == shown(sl.glow) == shown(sl.psf) == stars
        assert shown(sl.radius) == shown(sl.discs) == discs
        assert shown(sl.thr) == threshold and shown(sl.marker_size) == markers
        assert shown(expo) == stars  # star exposure only with stars
        if discs:
            assert sl.discs.text() == ("draw markers" if markers else "draw cores")


def test_view_panel_spikes(viewer):
    sl = viewer.panel.sink_look
    sl.mode.setCurrentIndex(sl.mode.findData("stars"))
    sl.checks["star_spikes"].setChecked(False)
    assert viewer.look["star_spikes"] is False and not sl.spike.isEnabled()
    sl.checks["star_spikes"].setChecked(True)
    sl.spike.setValue(30.0)
    assert viewer.look["spike_angle"] == 30.0 and sl.spike.isEnabled()
    viewer.request_refine()
    r = viewer.render_client.requests[-1]["look"]
    assert r["star_spikes"] and r["spike_angle"] == 30.0 and r["sinks"] == "stars"
    sl.checks["star_psf"].setChecked(False)
    assert not sl.checks["star_spikes"].isEnabled() and not sl.spike.isEnabled()  # spikes are part of the PSF


def test_disc_radius_hint_follows_the_sink_mode(editor):
    editor.sinks = {"id": np.array([0, 1]), "pos": np.zeros((2, 3)), "mass": np.ones(2), "racc": np.array([1e-4, 0.02])}
    editor.path.tracks = None  # the loaded dump's sinks (pc units here)
    assert "0.02 pc" in editor.disc_radius_hint({**editor.path.look, "sinks": "cluster"})  # the core only, in the display unit
    assert "(0.01 pc)" in editor.disc_radius_hint({**editor.path.look, "sinks": "markers"})  # median of both
    editor.set_units(length="au")
    assert "4.13e+03 au" in editor.disc_radius_hint({**editor.path.look, "sinks": "cluster"})


def test_a_render_for_a_view_that_changed_is_cancelled(qapp, viewer):
    """Moving (or stepping dumps) while a render is computing drops it instead of letting it compete."""
    be = viewer.render_client
    viewer.request_refine()
    rid = len(be.requests)
    assert rid in viewer.pending
    c0 = be.cancels  # the startup render, before the camera was framed, may have been dropped already
    viewer.canvas.repaint()
    assert be.cancels == c0  # still the view it is for
    viewer.step_dump(1)
    viewer.canvas.repaint()
    viewer.canvas.repaint()
    assert be.cancels == c0 + 1  # once
    be.cancelled.emit({"id": rid})  # the render process answers
    assert not viewer.pending
    n = len(be.requests)
    assert wait(qapp, lambda: len(be.requests) > n, 3)  # asked again once the view settles
    assert be.requests[-1]["dump"] == viewer.dump_path()


def test_layer_panels(qapp, monkeypatch, tmp_path):
    """A checkbox per layer the dumps have; ticking one adds it to the look, with its options, and the renders ask for it."""
    from phantom import write_dusty

    dumps = [write_dusty(str(tmp_path / f"d{i}"), time=0.1 * i) for i in range(2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        ed.set_mode("movie")
        assert wait(qapp, lambda: ed.path.tracks is not None and ed.sample is not None)
        assert ed.dump_layers() == [("gas", "sph"), ("dust/0", "sph")]
        ll = ed.panel.look_panels
        assert ll.names == ["gas", "dust/0"] and all("cmap_key" in r for r in ll.rows.values())  # the movie: keyed
        dust = ll.rows["dust/0"]
        assert not dust["show"].isChecked() and dust["section"].body.isHidden() and list(ed.path.look["layers"]) == ["gas"]
        dust["show"].setChecked(True)  # tick: added over the gas, its options shown
        assert not dust["section"].body.isHidden()
        options = lambda: {k: v for k, v in ed.path.look["layers"]["dust/0"].items() if k != "clim"}  # noqa: E731 (clim: fitted when its sample comes, maybe already)
        assert options() == {"show": True, "cmap": "inferno", "opacity": 1.0, "quantity": None, "scale": "log"}
        dust["cmap"].setCurrentText("viridis")  # the movie's colormap of the layer
        dust["opacity"].setValue(0.5)
        assert options() == {"show": True, "cmap": "viridis", "opacity": 0.5, "quantity": None, "scale": "log"}
        dust["lo"].setValue(-1.0)  # its Σ range: per key, on the live camera; shown in M☉/pc² (the sim's units), kept in cgs
        assert ed.live.layers["dust/0"]["clim"][0] == pytest.approx(-1.0 + LOG_MSUN_PC2)
        assert dust["clim_key"].own
        dust["clim_key"].click()  # back to the movie's
        assert "clim" not in ed.live.layers.get("dust/0", {}) and not dust["clim_key"].own
        shown = dust["lo"].value()
        dust["clim_key"].click()
        assert dust["clim_key"].own and ed.live.layers["dust/0"]["clim"][0] == pytest.approx(shown + LOG_MSUN_PC2, abs=0.006)
        ll.rows["gas"]["show"].setChecked(False)
        assert ed.path.look["layers"]["gas"]["show"] is False
        ed.request_refine()
        assert wait(qapp, lambda: ed.render_client.requests)
        assert "dust/0" in ed.render_client.requests[-1]["look"]["layers"]
        dust["show"].setChecked(False)  # unticked: kept in the look, not drawn
        assert ed.path.look["layers"]["dust/0"]["show"] is False and dust["section"].body.isHidden()
        # the view mode has its own look, with the same rows
        ed.set_mode("view")
        vl = ed.viewmode.panel.look_panels
        assert vl.names == ["gas", "dust/0"] and not vl.rows["dust/0"]["show"].isChecked()
        vl.rows["dust/0"]["show"].setChecked(True)
        assert ed.viewmode.look["layers"]["dust/0"]["show"] and not ed.path.look["layers"]["dust/0"]["show"]
    finally:
        close_editor(qapp, ed)


def test_section(qapp):
    """gui/section.py: folded with a summary, a click on the header unfolds it, the rarer options behind ⋯; remembered by its key."""
    from PyQt6.QtTest import QTest

    from plouf.gui.section import Section

    def make(key="test/a", **kw):
        s = Section("Things", key, **kw)
        QtWidgets.QFormLayout(s.body).addRow("often", QtWidgets.QLineEdit())
        QtWidgets.QFormLayout(s.more).addRow("a rare and wide option", QtWidgets.QLineEdit())
        s.set_summary("three things")
        s.show()
        return s

    def state(s):
        return not s.body.isHidden(), not s.more.isHidden(), s._label.text()

    s = make()
    width = s.sizeHint().width()
    assert state(s) == (False, False, "three things")
    QTest.mouseClick(s.header, Qt.MouseButton.LeftButton)
    assert state(s) == (True, False, "")
    s._dots.click()
    assert state(s) == (True, True, "") and s.sizeHint().width() == width  # the panel keeps its width
    assert state(make()) == (True, True, "")  # another one of the same key: as it was left
    assert state(make("test/b")) == (False, False, "three things")
    QTest.mouseClick(s.header, Qt.MouseButton.LeftButton)
    assert state(s) == (False, False, "three things") and state(make())[0] is False
    # with a checkbox: nothing under it unticked; its header ticks it, then folds it
    c = make("test/c", checkable=True, opened=True)
    assert state(c)[:2] == (False, False)
    QTest.mouseClick(c.header, Qt.MouseButton.LeftButton, pos=QtCore.QPoint(c.header.width() - 5, 5))
    assert c.check.isChecked() and state(c)[0]
    c.check.setChecked(False)
    assert not state(c)[0]
    c.check.setChecked(True)
    assert state(c)[0]


def test_view_mode_tools_and_dump_bar(qapp, viewer):
    """The tools over the view act on its camera and follow it, the dump bar under it; the exports' width is one value."""
    tools, st = viewer.tools, viewer.live
    buttons = {b.text(): b for b in tools.findChildren(QtWidgets.QToolButton)}
    lit = lambda: [b.text() for b in tools.axis_views.values() if b.isChecked()]  # noqa: E731
    e = dict(zip("xyz", np.eye(3)))
    for text, d, right, up in (("Front", e["y"], "x", "z"), ("Side", -e["x"], "y", "z"), ("Top", -e["z"], "x", "y")):
        for _ in range(2):  # again: stays lit
            buttons[text].click()
            np.testing.assert_allclose(st.basis(), [d, e[right], e[up]], atol=1e-9)
            assert lit() == [text] and f"{right} to the right, {up} up" in buttons[text].toolTip()
    for b in tools.axis_views.values():  # the axes' picture is whole, not cut at its edges
        img = b.icon().pixmap(b.iconSize()).toImage()
        w, h = img.width(), img.height()
        assert not any(img.pixelColor(x, y).alpha() for x in range(w) for y in (0, h - 1))
        assert not any(img.pixelColor(x, y).alpha() for x in (0, w - 1) for y in range(h))
    st.turntable(0.01, 0.0)
    viewer.live_changed()
    assert lit() == []  # not along the axis any more
    st.target = st.target + 1.0
    buttons["Recentre"].click()
    assert np.abs(st.target).max() < 0.5
    buttons["Orthographic"].click()
    assert st.ortho
    buttons["Slice"].click()
    assert st.slice
    buttons["Slice"].click()
    assert "Grid" not in buttons
    assert tools.grab().toImage().pixelColor(tools.width() - 3, 3).lightness() < 80  # the dark palette, there too
    viewer.actions["grid"].trigger()  # by its key, G
    assert viewer.canvas.show_grid
    viewer.toggle_grid()
    assert [a.text() for a in tools.save.menu().actions()] == ["Save image…", "Scientific figure…"]
    assert all(b.focusPolicy() == Qt.FocusPolicy.NoFocus for b in buttons.values())  # the keys stay the view's

    bar = viewer.player
    bar.buttons["next"].click()
    assert viewer.dump_index() == 1 == bar.slider.value() and "sim_00001" in bar.label.text() and "t = " in bar.label.text()
    bar.slider.setValue(3)
    assert viewer.dump_index() == 3
    # narrower and narrower (whatever the font): the name of the dump leaves its room to the slider, then the time
    seen = []
    for width in range(1500, 300, -20):
        viewer.ed.resize(width, 700)
        qapp.processEvents()
        text = bar.label.text()
        assert bar.slider.width() >= bar.SLIDER_WIDTH and bar.rate.geometry().right() < bar.width()
        assert bar.label.fontMetrics().horizontalAdvance(text) <= bar.label.width()  # whole
        seen.append(("sim_00003" in text, "t = " in text))
    assert seen[0] == (True, True) and seen == sorted(seen, reverse=True) and seen[-1][0] is False
    viewer.ed.resize(1500, 800)
    qapp.processEvents()
    assert "sim_00003" in bar.label.text()

    viewer.panel.export_width.setValue(1234)
    assert viewer.export_width == 1234 == viewer.panel.figure.picture_width.value()
    viewer.panel.figure.picture_width.setValue(900)
    assert viewer.export_width == 900 == viewer.panel.export_width.value() and "900 px" in viewer.panel.rendering._summary


def test_movie_tools(qapp, editor):
    """The view mode's tools, on the movie's camera: they edit the key under the playhead (undoable); and those of the keys."""
    ed, tools = editor, editor.tools
    buttons = {b.text(): b for b in tools.findChildren(QtWidgets.QToolButton)}
    assert not ed.key_button.isChecked() and not ed.delete_button.isEnabled()
    buttons["◆ Key"].click()
    assert len(ed.path.keyframes) == 1 and ed.key_button.isChecked() and ed.delete_button.isEnabled()
    before = ed.path.keyframes[0].state.pos.copy()
    dist = ed.live.distance
    tools.axis_views["3"].click()
    st = ed.path.keyframes[0].state
    np.testing.assert_allclose(st.pos, st.target + [dist, 0, 0], atol=1e-9)
    assert tools.axis_views["3"].isChecked() and not np.allclose(ed.viewmode.live.basis()[0], [-1, 0, 0])  # not the view mode's
    ed.undo()
    np.testing.assert_allclose(ed.path.keyframes[0].state.pos, before)
    ed.live.target = ed.live.target + 5.0
    buttons["Recentre"].click()
    assert np.abs(ed.path.keyframes[0].state.target).max() < 0.5
    tools.fov.setValue(30.0)
    assert ed.path.keyframes[0].state.fov == 30.0
    ed.set_time(1.0)
    assert not ed.key_button.isChecked() and "between keys" in ed.panel.keyframe.status.text()
    tools.dist.setValue(2.0)
    assert ed.live_dirty and "not keyed" in ed.panel.keyframe.status.text()
    buttons["◆ Key"].click()
    buttons["◆ Key"].click()  # again on the key: it stays, lit
    assert len(ed.path.keyframes) == 2 and ed.key_button.isChecked()
    buttons["Delete key"].click()
    assert len(ed.path.keyframes) == 1
    texts = [a.text() for a in tools.save.menu().actions()]
    assert texts == ["Save path", "Export current frame (full res)…", "Render movie…"]


class ViewStub(QtWidgets.QWidget):
    hud_room = (0, 0, 0)


def test_the_world_view_is_an_inset_of_the_camera_view(qapp, editor):
    """The camera view fills the room, the world view over it: moved, resized, swapped, hidden (remembered) and shown again."""
    from plouf.gui.inset import InsetViews

    ed, iv = editor, editor.views
    cam, world = ed.viewfinder, ed.world
    before = (iv.fraction, list(iv.spot))

    def drag(w, to):
        """Drag a handle of the inset with the mouse, to a point of the views."""
        at = QPointF(9, 9)
        start = QPointF(w.mapTo(iv, QtCore.QPoint(9, 9)))
        for kind, p in ((QtCore.QEvent.Type.MouseButtonPress, start), (QtCore.QEvent.Type.MouseMove, QPointF(*to)), (QtCore.QEvent.Type.MouseButtonRelease, QPointF(*to))):
            local = w.mapFrom(iv, p) if kind != QtCore.QEvent.Type.MouseButtonPress else at
            QtWidgets.QApplication.sendEvent(w, QtGui.QMouseEvent(kind, local, iv.mapToGlobal(p), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))

    try:
        W, H = iv.width(), iv.height()
        assert cam.size() == iv.size() and world.width() < 0.5 * W and not world.isHidden()
        assert cam.hud_room[0] > world.geometry().right()  # its texts begin after the inset
        assert iv.childAt(world.geometry().center()) is world and iv.childAt(W - 20, H - 20) is cam
        # its title bar is over it, seen through: the view is in the whole window
        assert world.geometry().contains(iv.title_bar.geometry()) and world.hud_room[2] == iv.title_bar.height()
        world.view.pos, world.view.target = np.array([0.0, -1.0, 0]), np.zeros(3)  # in the gas: bright behind the bar
        at = iv.title_bar.geometry().center()
        colour = lambda: iv.grab().toImage().pixelColor(at)  # noqa: E731
        bright, ed.sample = colour(), ed.sample + 1e6  # nothing in view
        ed.sample_id += 1
        assert bright.lightness() > colour().lightness() + 10
        ed.sample = ed.sample - 1e6
        ed.sample_id += 1
        drag(iv.grip, (0.5 * W, 0.3 * H))
        assert abs(world.width() / W - 0.5) < 0.05 and abs(world.width() / world.height() - 16 / 9) < 0.02
        drag(iv.grip, (10 * W, 10 * H))
        assert world.width() < 0.65 * W  # never over all of it
        drag(iv.grip, (0.35 * W, 0.1 * H))
        # moved by its title: anywhere, within the view
        size = world.size()
        view = ed.world.view.pos.copy()
        drag(iv.title_bar, (0.4 * W, 0.5 * H))
        assert (iv.title_bar.x(), iv.title_bar.y()) == pytest.approx((0.4 * W - 9, 0.5 * H - 9), abs=1.5) and world.size() == size
        np.testing.assert_array_equal(ed.world.view.pos, view)  # the window moved, not its camera
        drag(iv.title_bar, (10 * W, 10 * H))
        assert iv.spot == [1.0, 1.0] and iv.rect().contains(iv.plate.geometry()) and cam.hud_room == (0, 0, 0)
        end = world.geometry().bottomRight()
        drag(iv.grip, (0.5 * W, 0.6 * H))  # the grip is on its other side now
        assert world.width() > size.width() and (world.geometry().bottomRight() - end).manhattanLength() <= 2
        ed.resize(ed.width() + 150, ed.height() + 60)
        qapp.processEvents()
        assert iv.width() - world.geometry().right() < 15 and iv.height() - world.geometry().bottom() < 15  # still in its corner
        iv.swap_button.click()
        assert world.size() == iv.size() and cam.width() < world.width() and iv.childAt(cam.geometry().center()) is cam
        assert iv.title_bar.label.text() == "Camera view"
        iv.swap_button.click()
        iv.hide_button.click()
        assert world.isHidden() and cam.size() == iv.size() and iv.show_button.text() == "World view"
        other = InsetViews(("a", ViewStub()), ("b", ViewStub()), "movie/inset")
        assert not other.inset_shown and other.fraction == iv.fraction and other.spot == iv.spot  # remembered
        iv.show_button.click()
        assert not world.isHidden() and iv.show_button.isHidden()
    finally:
        iv.show_inset(True)
        for k, v in zip(("size", "x", "y"), (before[0], *before[1])):
            iv._settings().setValue(f"movie/inset/{k}", v)


def test_side_panel_is_resized_and_hidden(qapp, editor):
    """By its edge: dragged, clicked; remembered for each mode; the view takes the room."""
    ed = editor

    def mouse(w, *xs):
        """Press on the middle of w, go through the xs (from there), release."""
        c = QPointF(w.rect().center())
        steps = [("Press", 0), *(("Move", x) for x in xs), ("Release", xs[-1] if xs else 0)]
        glob = QPointF(w.mapToGlobal(c))
        for kind, x in steps:
            at = QPointF(w.mapFromGlobal(glob + QPointF(x, 0)))
            kind = getattr(QtCore.QEvent.Type, "MouseMove" if kind == "Move" else f"MouseButton{kind}")
            QtWidgets.QApplication.sendEvent(w, QtGui.QMouseEvent(kind, at, glob + QPointF(x, 0), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))

    side, other = ed.side, ed.viewmode.side
    ed.resize(1600, 900)
    qapp.processEvents()
    first, view = side.scroll.width(), ed.viewfinder.width()
    assert side.panel_shown and first >= ed.panel.sizeHint().width()  # nothing of it is cut
    try:
        mouse(side.handle(1), -50, -100)
        assert side.scroll.width() == pytest.approx(first + 100, abs=2) and ed.viewfinder.width() == pytest.approx(view - 100, abs=2)
        wide = side.scroll.width()
        mouse(side.handle(1))  # a click
        assert not side.panel_shown and side.sizes()[1] == 0 and ed.viewfinder.width() > view + first - 20
        assert side.handle(1).isVisible() and side.handle(1).geometry().right() < side.width()  # its edge stays, to bring it back
        ed.resize(1500, 900)
        qapp.processEvents()
        assert side.sizes()[1] == 0
        mouse(side.handle(1))
        assert side.panel_shown and side.scroll.width() == wide
        ed.resize(1700, 900)
        qapp.processEvents()
        assert side.scroll.width() == wide  # the view takes the change
        mouse(side.handle(1), 200, 450)  # dragged to the edge of the window
        assert not side.panel_shown
        assert other.panel_shown and other.panel_width == other.scroll.minimumWidth()  # the view mode has its own
        again = type(side)(QtWidgets.QWidget(), QtWidgets.QWidget(), "movie")
        assert not again.panel_shown and again.panel_width == wide  # remembered
        # a scientific figure has its options in the panel: it is shown
        ed.set_mode("view")
        assert wait(qapp, lambda: ed.viewmode.sample is not None)
        other.show_panel(False)
        ed.viewmode.open_figure()
        assert other.panel_shown
        ed.viewmode.panel.figure.close_figure()
    finally:
        other.show_panel(True)
        side.show_panel(True)
        side._settings().remove("panel/movie/width")


def test_smallest_window_is_that_of_the_mode_shown(qapp, viewer):
    ed = viewer.ed
    ed.set_mode("movie")
    qapp.processEvents()
    movie = ed.minimumSizeHint().width()
    assert movie < 1280
    ed.resize(300, 300)
    qapp.processEvents()
    ed.set_mode("view")
    qapp.processEvents()
    ed.resize(300, 300)  # at once, from a wide one
    qapp.processEvents()
    assert ed.width() == ed.minimumSizeHint().width() < movie - 100


def test_bottom_line_leaves_the_overlays_alone(qapp, editor):
    """The camera view's line at the bottom is cut to whole parts, before the overlays on its right."""
    vf = editor.viewfinder
    rect = QtCore.QRectF(0, 0, 400, 225)
    img = QtGui.QImage(100, 20, QtGui.QImage.Format.Format_RGB32)
    vf._overlays = (None, [(280, 200, img), (200, 20, img), (5, 200, img)])  # at the bottom right, higher, under the line
    assert vf._bottom_room(rect) == 280 - 16
    vf._overlays = (None, [])
    assert vf._bottom_room(rect) == 400 - 16


def test_movie_panel_begins_with_what_makes_a_movie(editor):
    from plouf.gui.section import Section

    p = editor.panel
    top = sorted((s for s in p.findChildren(Section) if not s._key.startswith("sections/movie/overlays/")), key=lambda s: s.mapTo(p, QtCore.QPoint(0, 0)).y())
    assert [s.title() for s in top] == ["Camera", "Keyframe", "Movie", "Tracking", "Gas", "Sinks", "Overlays"]
    assert all(s.opened for s in top[:3])
    assert not p.keyframe.delete_button.isEnabled()
    p.keyframe.key_button.click()
    assert len(editor.path.keyframes) == 1 and p.keyframe.delete_button.isEnabled()
    p.keyframe.delete_button.click()
    assert not editor.path.keyframes


def test_bar_buttons_are_whole(editor, viewer):
    """Their symbols are drawn within the button, whatever the fonts."""
    for b in [*editor.time_bar.buttons.values(), *viewer.player.buttons.values()]:
        assert b._length() + 12 <= b.width() and b.text() == "" and b.toolTip()
        img = b.grab().toImage()
        light = [x for x in range(img.width()) if any(img.pixelColor(x, y).lightness() > 180 for y in range(6, img.height() - 6))]
        assert light and light[0] >= 5 and light[-1] < img.width() - 5


def test_tools_are_shorter_where_there_is_no_room(qapp, editor):
    ed = editor
    ed.resize(1600, 800)
    qapp.processEvents()
    top = ed.tools.axis_views["7"]
    wide = top.width()
    assert ed.tools.ortho.text() == "Orthographic"
    ed.resize(ed.minimumSizeHint().width(), 800)
    qapp.processEvents()
    assert ed.tools.ortho.text() == "Ortho" and top.width() < wide and ed.width() < 1300
    assert ed.tools.save.geometry().right() <= ed.tools.width()  # nothing cut
    ed.resize(1600, 800)
    qapp.processEvents()
    assert ed.tools.ortho.text() == "Orthographic" and top.width() == wide


def test_key_marks(qapp, editor):
    """◆: which values are the key's; clicked, a layer's option becomes this key's, or goes back to the movie's."""
    ed = editor
    lp, cam, kf = ed.panel.look_panels, ed.panel.camera, ed.panel.keyframe
    always = [lp.rows["gas"]["clim_key"], *lp.star_marks, *cam.marks, *kf.marks]
    assert all(m.own and not m.on_key and not m.isEnabled() for m in always)  # every key has them: nothing to click
    ed.key_current()
    assert all(m.own and m.on_key for m in always)
    mark = lp.rows["gas"]["opacity_key"]
    assert not mark.own
    pixel = lambda m: m.grab().toImage().pixelColor(9, 9).name()  # noqa: E731
    hollow = pixel(mark)
    mark.click()
    assert mark.own and ed.path.keyframes[0].state.layers["gas"]["opacity"] == 1.0 and pixel(mark) == pixel(always[0]) != hollow
    lp.rows["gas"]["opacity"].setValue(0.3)
    assert ed.path.keyframes[0].state.layers["gas"]["opacity"] == 0.3 and ed.path.look["layers"]["gas"]["opacity"] == 1.0
    mark.click()
    assert not mark.own and lp.rows["gas"]["opacity"].value() == 1.0
    kf.ease.setChecked(True)
    kf.dump.setValue(2)
    assert ed.path.keyframes[0].state.ease and ed.path.keyframes[0].state.dump == 2 and kf.dump_name.text() == "sim_00002"


def test_messages_are_on_the_view_without_a_status_bar(qapp, viewer):
    """The view mode has no status bar: the messages are painted on the view while they last (both modes); it is back for a movie's progress."""
    ed, cv = viewer.ed, viewer.canvas
    bar = ed.statusBar()
    assert bar.isHidden()

    def image():
        img = cv.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGB888)
        return img.copy(0, 0, img.width(), 80)

    bar.clearMessage()
    viewer.preview_key = None
    plain = image()
    bar.showMessage("saved a file")
    assert image() != plain
    bar.clearMessage()
    assert image() == plain
    ed.progress.show()
    ed.show_status_bar()
    assert not bar.isHidden()
    ed.progress.hide()
    ed.show_status_bar()
    assert bar.isHidden()
    ed.set_mode("movie")  # the same there, on the viewfinder
    assert bar.isHidden()
    cv = ed.viewfinder
    assert wait(qapp, lambda: ed.sample is not None and (cv.grab(), cv.proxy_ready())[1])
    bar.clearMessage()
    plain = cv.grab().toImage()
    bar.showMessage("saved a file")
    assert cv.grab().toImage() != plain


def test_camera_numbers_in_the_view_mode(viewer):
    """Position, target and up, typed: only the number typed changes."""
    st, v = viewer.live, viewer.panel.camera
    pos, target = st.pos + 1.23456789e-5, st.target.copy()
    st.pos = pos.copy()
    viewer.refresh()
    v.boxes["pos"][0].setValue(2.5)
    np.testing.assert_array_equal(st.pos, [2.5, *pos[1:]])
    np.testing.assert_array_equal(st.target, target)
    v._set_up(0)
    np.testing.assert_array_equal(st.up, [1, 0, 0])


def test_fov_and_distance_in_the_tools(viewer):
    """Typed over the view: the fov alone, the distance along the line of sight (display unit), without touching the other."""
    st, tools = viewer.live, viewer.tools
    st.fov = 44.4321
    viewer.live_changed()
    d, target = st.basis()[0].copy(), st.target.copy()
    assert tools.dist.suffix() == " pc" and tools.dist.value() == pytest.approx(st.distance, rel=1e-3)
    tools.dist.setValue(2.0)
    per = viewer.ed.length_factors()[2]
    assert st.distance * per == pytest.approx(2.0) and st.fov == 44.4321  # not rounded to what is displayed
    np.testing.assert_allclose(st.basis()[0], d, atol=1e-12)
    np.testing.assert_array_equal(st.target, target)
    dist = st.distance
    tools.fov.setValue(30.0)
    assert st.fov == 30.0 and st.distance == dist
    viewer.zoom(0.5)
    assert tools.fov.value() == pytest.approx(st.fov) == pytest.approx(15.0)


def test_section_headers_are_apart(qapp, viewer):
    """Same height for every header, no header against the one above it, the inner ones without a band."""
    ov = viewer.panel.overlays
    ov.open()
    try:
        inner = [r["show"].parentWidget().parentWidget() for r in ov.rows.values()]
        assert wait(qapp, lambda: inner[-1].y() > inner[0].y() > 0)
        heights = {s.header.height() for s in (ov, viewer.panel.tracking, viewer.panel.sink_look)}
        assert len(heights) == 1
        assert inner[0].mapTo(ov, QtCore.QPoint(0, 0)).y() >= ov.header.geometry().bottom() + 5
        assert all(b.y() > a.geometry().bottom() for a, b in zip(inner, inner[1:]))
        assert ov.header.autoFillBackground() and not any(s.header.autoFillBackground() for s in inner)
    finally:
        ov.open(False)


def test_folded_sections_say_the_essential(viewer):
    panel = viewer.panel
    label = lambda section: section._summary  # noqa: E731
    assert label(panel.overlays) == "time, watermark"
    panel.overlays.rows["scale_bar"]["show"].setChecked(True)
    assert label(panel.overlays) == "time, watermark, scale bar"
    assert label(panel.sink_look) == "plain markers" and label(panel.tracking) == "nothing followed"
    gas = panel.look_panels.rows["gas"]
    gas["cmap"].setCurrentText("viridis")
    assert label(gas["section"]).startswith("log Σ [M☉/pc²] ") and label(gas["section"]).endswith(" · viridis")
    viewer.select_target(1)
    assert "selected" in label(panel.tracking)


def test_layer_rows_of_gas_only_dumps(editor):
    assert editor.panel.look_panels.names == ["gas"]
    editor.panel.look_panels.rows["gas"]["show"].setChecked(False)
    assert editor.path.look["layers"]["gas"]["show"] is False


def test_sinks_are_a_layer_with_their_panel(viewer):
    """The sinks checkbox of their section: unticked, no sink is drawn and its options go, the mode is kept."""
    lp = viewer.panel.look_panels
    viewer.panel.sink_look.mode.setCurrentIndex(viewer.panel.sink_look.mode.findData("cluster"))
    lp.sink_look.open()
    assert lp.sinks_check.isChecked() and not lp.sink_look.body.isHidden()
    lp.sinks_check.setChecked(False)
    assert viewer.look["show_sinks"] is False and lp.sink_look.body.isHidden() and viewer.look["sinks"] == "cluster"
    sk = viewer.display_sinks()
    assert len(sk["star_id"]) == len(sk["core_id"]) == 0
    assert lp.expo.isHidden()  # no star exposure without stars
    lp.sinks_check.setChecked(True)
    assert not lp.sink_look.body.isHidden() and viewer.look["sinks"] == "cluster"
    gas = lp.rows["gas"]
    assert gas["section"].title() == "Gas" and not gas["section"].body.isHidden()
    gas["show"].setChecked(False)  # its options go with it
    assert gas["section"].body.isHidden() and viewer.look["layers"]["gas"]["show"] is False


def test_old_hidden_sink_mode_loads_as_sinks_unticked():
    from plouf.path.campath import CameraPath

    q = CameraPath.from_dict({"look": {"sinks": "hidden"}})
    assert q.look["show_sinks"] is False and q.look["sinks"] == "markers"


def test_movie_panels_scroll(editor):
    def scrolls(w):
        while w is not None and not isinstance(w, QtWidgets.QScrollArea):
            w = w.parentWidget()
        return w is not None

    assert scrolls(editor.panel) and scrolls(editor.panel.tracking)


def test_layer_values_per_key_in_the_panels(editor):
    """A key's own colormap / opacity (their ◆ clicked) and Σ range, edited in the layer panels; the movie's otherwise."""
    from plouf.path.campath import layer_looks

    ed = editor
    lp = ed.panel.look_panels
    gas = lp.rows["gas"]
    ed.set_time(0.0)
    ed.key_current()
    ed.set_time(2.0)
    ed.live = ed.live.copy()
    ed.live.pos = ed.live.pos + 1.0
    ed.key_current()
    assert ed.key_index() == 1
    assert "◆ 2 / 2" in ed.panel.keyframe.status.text() and gas["clim_key"].own and gas["clim_key"].on_key and not gas["cmap_key"].own
    gas["lo"].setValue(0.7)  # the key's gas Σ range
    assert ed.path.keyframes[1].state.clim[0] == pytest.approx(0.7 + LOG_MSUN_PC2)  # shown in M☉/pc², kept in cgs
    assert ed.path.keyframes[0].state.clim[0] != pytest.approx(0.7 + LOG_MSUN_PC2)
    gas["cmap_key"].click()  # this key sets its colormap
    gas["cmap"].setCurrentText("viridis")
    assert ed.path.keyframes[1].state.layers["gas"]["cmap"] == "viridis"
    assert ed.path.look["layers"]["gas"]["cmap"] == "inferno"  # the movie's is unchanged
    mid = ed.path.evaluate(1.0)
    assert dict(dict(layer_looks(ed.path.look, mid))["gas"]["cmap"]) == pytest.approx({"inferno": 0.5, "viridis": 0.5})
    gas["opacity"].setValue(0.4)  # not ticked: the movie's opacity
    assert ed.path.look["layers"]["gas"]["opacity"] == 0.4 and "opacity" not in ed.path.keyframes[1].state.layers["gas"]
    gas["cmap_key"].click()  # back to the movie's colormap
    assert "gas" not in ed.path.keyframes[1].state.layers and gas["cmap"].currentText() == "inferno"  # the movie's again
    ed.set_time(0.0)  # the panels show the other key
    assert not gas["cmap_key"].own and gas["lo"].value() != 0.7 and "◆ 1 / 2" in ed.panel.keyframe.status.text()


def test_star_values_are_in_the_sinks_panel(viewer):
    lp = viewer.panel.look_panels
    viewer.panel.sink_look.mode.setCurrentIndex(viewer.panel.sink_look.mode.findData("stars"))
    assert not lp.expo.isHidden() and not lp.ext.isHidden()
    lp.expo.setValue(1.5)
    lp.ext.setValue(2.0)
    assert viewer.live.exposure == 1.5 and viewer.live.extinction == 2.0
    lp.rows["gas"]["lo"].setValue(-0.5)
    assert viewer.live.clim[0] == pytest.approx(-0.5 + LOG_MSUN_PC2)
    assert "cmap_key" not in lp.rows["gas"]  # no keys in the view mode


def click(vf, x, y):
    for kind in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonRelease):
        c = QPointF(x, y)
        ev = QtGui.QMouseEvent(kind, c, vf.mapToGlobal(c), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier)  # fmt: skip
        QtWidgets.QApplication.sendEvent(vf, ev)


def gas_click(qapp, ed, point):
    """Click the viewfinder where the point is (the camera's target)."""
    from plouf.gui.qtutil import fit_rect
    from plouf.path.camera import project

    vf = ed.viewfinder
    ed.live.target = np.asarray(point, float).copy()
    ed.live_changed()
    qapp.processEvents()
    r = fit_rect(vf.width(), vf.height(), ed.aspect())
    sx, sy, _ = project(ed.live, np.asarray(point, float)[None], r.width(), r.height())
    click(vf, r.left() + sx[0], r.top() + sy[0])
    return ed.selected


def test_click_the_gas_follows_a_group(qapp, editor, sim):
    """Group method: a click on the gas away from the sinks picks a group (radius from the panel); its track is read; keys follow it and save it."""
    from plouf.path.track import build_target, target_method

    ed, tp = editor, editor.panel.tracking
    assert [tp.method.itemData(i) for i in range(tp.method.count())] == ["sink", "particle", "group"]
    tp.method.setCurrentIndex(tp.method.findData("group"))
    assert ed.track_method == "group" and not tp.radius.isHidden()
    tp.radius.setValue(0.3)
    point = np.array([0.0, 0.0, -0.6])  # in the gas ball, away from the sinks
    key = gas_click(qapp, ed, point)
    t = ed.targets[key]
    assert target_method(key) == "group" and t["radius_pc"] == 0.3 and t["layer"] == "gas"
    assert np.linalg.norm(np.array(t["center"]) - point) < 0.4  # the gas around the ray, near the point
    assert "group" in tp.label.text()
    assert wait(qapp, lambda: ed.path.has(key))
    assert tp.buttons["look"].isEnabled()
    ref = build_target(sim.dumps, t)  # the same track (the cache)
    ed.set_time(0.0)
    ed.follow("look")
    assert ed.live.follow == key
    np.testing.assert_allclose(ed.live.target, ref.position(ed.live.dump), atol=1e-9)
    ed.key_current()
    ed.set_time(2.0)
    ed.live = ed.live.copy()
    ed.path.move_dump(ed.live, 3.0)  # the camera moves with the group
    np.testing.assert_allclose(ed.live.target, ref.position(3.0), atol=1e-9)
    ed.key_current()
    np.testing.assert_allclose(ed.path.evaluate(1.0).target, ref.position(1.5), atol=1e-9)
    assert list(ed.path.to_dict()["targets"]) == [key]
    ed.select_target(None)
    ed.undo()  # a path restored from the history keeps the target and its track
    assert ed.path.has(key) and ed.path.keyframes[0].state.follow == key


def test_click_the_gas_follows_a_particle(qapp, editor, sim):
    """Particle method (the default): the particle nearest the gas under the click, followed by its id; held once accreted."""
    from plouf.path.track import target_method

    ed = editor
    assert ed.track_method == "particle" and ed.panel.tracking.radius.isHidden()  # no radius for a particle
    key = gas_click(qapp, ed, [0.0, 0.0, -0.6])
    assert target_method(key) == "particle" and "radius_pc" not in ed.targets[key]
    assert wait(qapp, lambda: ed.path.has(key))
    tr = ed.target_tracks[key]
    c = np.array(ed.targets[key]["center"])
    slot = int(np.argmin(np.linalg.norm(sim.pos - c, axis=1)))  # alive at the pick dump (dump 0: none accreted yet)
    gone = next((i for i, d in enumerate(sim.dead) if slot in d), None)
    for i in range(len(sim.dumps)):
        np.testing.assert_allclose(tr.position(i), sim.pos[slot], atol=1e-6)  # the synthetic gas does not move
        assert tr.alive[i] == (gone is None or i < gone)
    assert "particle" in ed.panel.tracking.label.text()
    ed.panel.tracking.method.setCurrentIndex(ed.panel.tracking.method.findData("sink"))
    assert gas_click(qapp, ed, [0.0, 0.0, -0.6]) is None  # Sink: a click on the gas picks nothing


def test_view_mode_follows_a_group(qapp, viewer):
    from plouf.path.camera import project
    from plouf.path.track import target_method

    vm = viewer
    vm.panel.tracking.method.setCurrentIndex(vm.panel.tracking.method.findData("group"))
    assert vm.ed.track_method == "group" and vm.ed.panel.tracking.method.currentData() == "group"  # one choice for both modes
    point = np.array([0.0, 0.0, -0.6])
    vm.live.target = point.copy()
    vm.live_changed()
    w, h = 320, 180
    sx, sy, _ = project(vm.live, point[None], w, h)
    key = vm.pick_target(vm.live, w, h, sx[0], sy[0])
    vm.select_target(key)
    assert target_method(key) == "group" and vm.selected == key and vm.ed.selected is None  # the modes select independently
    assert wait(qapp, lambda: vm.ed.path.has(key))
    vm.follow("ride")
    assert vm.live.follow == key and vm.live.ride
    vm.step_dump(3)
    np.testing.assert_allclose(vm.live.target, vm.ed.path.position(key, 3), atol=1e-9)
    assert "group" in vm.panel.tracking.label.text()


def test_a_new_pick_stops_reading_the_previous_target(qapp, editor, monkeypatch):
    import plouf.gui.workers as W

    started = []
    monkeypatch.setattr(W, "build_target", lambda *a, cancelled=None, **k: started.append(1) or _spin(cancelled))
    ed = editor
    a = ed.pick_target(ed.live, 320, 180, 160, 100)
    ed.select_target(a)
    assert wait(qapp, lambda: started)
    ed.targets["group:other"] = dict(ed.targets[a], method="group", radius_pc=0.2)
    ed.select_target("group:other")
    assert a not in ed._target_jobs and "group:other" in ed._target_jobs
    assert wait(qapp, lambda: not ed._target_jobs_dropped)  # the cancelled thread ended


def _spin(cancelled):
    from plouf.path.track import Cancelled

    while not cancelled():
        time.sleep(0.001)
    raise Cancelled()


def test_sinks_not_drawn_are_not_picked(qapp, editor):
    """Unticked sinks: a click on a sink picks nothing (or the gas behind), and Sink leaves the methods of that mode only."""
    ed = editor
    ed.live.target = sink_pos(2, ed.live.dump)
    ed.live_changed()
    w, h = 320, 180
    assert ed.pick_target(ed.live, w, h, w / 2, h / 2) == 2
    ed.panel.look_panels.sinks_check.setChecked(False)
    assert ed.path.look["show_sinks"] is False
    picked = ed.pick_target(ed.live, w, h, w / 2, h / 2)
    assert picked != 2 and (picked is None or isinstance(picked, str))  # the gas behind, with the particle method
    tp = ed.panel.tracking
    assert [tp.method.itemData(i) for i in range(tp.method.count())] == ["particle", "group"]
    vt = ed.viewmode.panel.tracking
    vt.refresh()
    assert "sink" in [vt.method.itemData(i) for i in range(vt.method.count())]  # the view mode still draws its sinks


def test_instant_views_draw_the_layers_ticked(qapp, tmp_path, monkeypatch):
    """Ticking a layer: its previews are read with the gas's (both modes), and the proxy shows it where it is."""


    from phantom import write_dusty

    dumps = [write_dusty(str(tmp_path / f"d{i}"), time=0.1 * i) for i in range(2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        vm = ed.viewmode
        assert wait(qapp, lambda: vm.sample is not None)
        assert vm.layer_samples == {} and ed.proxy.layers == ()
        vm.panel.look_panels.rows["gas"]["show"].setChecked(False)
        vm.panel.look_panels.rows["dust/0"]["show"].setChecked(True)
        assert ed.proxy.layers == ("dust/0",)
        assert wait(qapp, lambda: "dust/0" in vm.layer_samples)
        pos = vm.layer_samples["dust/0"]["pos"]
        assert abs(np.median(pos[:, 0]) - 1.5) < 0.1  # the dust ball, not the gas
        vm.live.target = np.array([0.75, 0.0, 0.0])
        vm.live.pos = vm.live.target + [0, -6, 0]
        vm.live.clim = (-3.0 + LOG_MSUN_PC2, 1.0 + LOG_MSUN_PC2)  # cgs
        vm.live.layers = {"dust/0": {"clim": (-3.0 + LOG_MSUN_PC2, 1.0 + LOG_MSUN_PC2)}}
        vm.live_changed()
        cv = vm.canvas
        assert wait(qapp, lambda: cv.proxy_image() is not None and cv.proxy_ready())  # proxy_image asks for it
        img = cv.proxy_image()
        a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : 4 * img.width()]
        lum = a.reshape(img.height(), img.width(), 4)[..., :3].sum(axis=(0, 2))
        w = img.width()
        assert lum[int(w * 0.75)] > 4 * lum[int(w * 0.25)]  # bright at the dust (right), dark at the gas, not drawn (left)
        ed.set_mode("movie")  # the movie's look: gas only
        qapp.processEvents()
        assert ed.proxy.layers == ()
    finally:
        close_editor(qapp, ed)


def test_layers_get_their_own_colour_range(qapp, tmp_path, monkeypatch):
    """A layer ticked for the first time gets a default Σ range fitted on its own sample; Auto fits it at the key."""
    from phantom import write_dusty

    dumps = [write_dusty(str(tmp_path / f"d{i}"), time=0.1 * i) for i in range(2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        ed.set_mode("movie")
        assert wait(qapp, lambda: ed.sample is not None)
        ed.live.target = np.array([1.5, 0.0, 0.0])  # the dust ball in view
        ed.live_changed()
        rows = ed.panel.look_panels.rows
        rows["dust/0"]["show"].setChecked(True)
        assert wait(qapp, lambda: ed.path.look["layers"]["dust/0"]["clim"] is not None)
        lo, hi = ed.path.look["layers"]["dust/0"]["clim"]
        glo, ghi = ed.live.clim
        assert hi < ghi - 0.5  # its own: the dust is 10x lighter than the gas
        assert rows["dust/0"]["hi"].value() == pytest.approx(hi - LOG_MSUN_PC2, abs=0.006)  # shown in M☉/pc² (no key sets its own)
        ed.key_current()
        ed.auto_clim("dust/0")  # Auto of the dust panel: this key's
        assert ed.path.keyframes[ed.key_index()].state.layers["dust/0"]["clim"] == pytest.approx((lo, hi), abs=0.3)
        ed.set_mode("view")
        ed.viewmode.panel.look_panels.rows["dust/0"]["show"].setChecked(True)  # the view mode: its own look
        assert wait(qapp, lambda: ed.viewmode.look["layers"].get("dust/0", {}).get("clim") is not None)
    finally:
        close_editor(qapp, ed)


def test_layers_drawn_as_a_quantity(qapp, tmp_path, monkeypatch):
    """The quantity list of a layer: choosing one draws it averaged along the rays, its scale and range refitted (every key in a movie)."""
    from phantom import write_warm

    dumps = [write_warm(str(tmp_path / f"w{i}"), time=0.1 * i) for i in range(2)]
    ed = make_editor(qapp, types.SimpleNamespace(dumps=dumps), monkeypatch)
    try:
        vm = ed.viewmode
        assert wait(qapp, lambda: vm.sample is not None)
        r = vm.panel.look_panels.rows["gas"]
        combo = r["quantity"]
        items = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
        assert items[None] == "column density" and items["density"] == "density [g/cm³]"
        assert items["temperature"] == "temperature [K]" and items["vx"] == "vx [km/s]" and "x" not in items
        assert r["clim_label"].text() == "log Σ [M☉/pc²]"
        combo.setCurrentIndex(combo.findData("temperature"))
        assert vm.look["layers"]["gas"]["quantity"] == "temperature" and ed.proxy.quantities == {"gas": "temperature"}
        assert wait(qapp, lambda: vm.sample_values.get("quantity") == "temperature" and not vm._fit_quantity)
        assert vm.look["layers"]["gas"]["scale"] == "log" and r["clim_label"].text() == "log temperature [K]"
        lo, hi = vm.live.clim
        assert 0.9 < lo < hi < 3.1  # log10 of 10 .. 1000 K
        vm.live.pos, vm.live.target = np.array([0.0, -8, 0]), np.zeros(3)
        vm.live_changed()
        cv = vm.canvas
        assert wait(qapp, lambda: cv.proxy_image() is not None and cv.proxy_ready())
        img = cv.proxy_image()
        a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())
        lum = a[:, : 4 * img.width()].reshape(img.height(), img.width(), 4)[img.height() // 2, :, :3].sum(axis=1)
        w = img.width()
        assert lum[int(w * 0.56)] > 2 * lum[int(w * 0.44)]  # hot at x > 0 (right), cold left
        combo.setCurrentIndex(combo.findData("vx"))  # signed: a linear scale
        assert wait(qapp, lambda: vm.sample_values.get("quantity") == "vx" and not vm._fit_quantity)
        assert vm.look["layers"]["gas"]["scale"] == "linear" and r["clim_label"].text() == "vx [km/s]"
        assert vm.look["layers"]["gas"]["cmap"] == "coolwarm"  # a signed quantity: a diverging colormap (the default one followed the scale)
        assert vm.live.clim[0] < 0 < vm.live.clim[1]
        # the movie: its own look; a quantity refits every key's range
        ed.set_mode("movie")
        assert wait(qapp, lambda: ed.sample is not None)
        assert ed.proxy.quantities == {}  # the movie draws the column
        ed.key_current()
        ed.live.clim = (-1.0, 0.0)
        mr = ed.panel.look_panels.rows["gas"]["quantity"]
        mr.setCurrentIndex(mr.findData("temperature"))
        assert wait(qapp, lambda: not ed._fit_quantity)
        assert all(0.9 < kf.state.clim[0] < kf.state.clim[1] < 3.1 for kf in ed.path.keyframes)
        ed.request_refine()
        assert wait(qapp, lambda: ed.render_client.requests)
        assert ed.render_client.requests[-1]["look"]["layers"]["gas"]["quantity"] == "temperature"
        mr.setCurrentIndex(0)  # back to the column: log Σ again
        assert wait(qapp, lambda: not ed._fit_quantity and ed.path.look["layers"]["gas"]["quantity"] is None)
        assert ed.path.look["layers"]["gas"]["scale"] == "log"
    finally:
        close_editor(qapp, ed)


def test_slices_in_both_modes(qapp, editor):
    """The slice box: the view mode's camera, the movie's key (switched there); ranges refitted to densities; renders and proxies of the plane."""
    ed = editor
    vm = ed.viewmode
    ed.set_mode("view")
    assert wait(qapp, lambda: vm.sample is not None)
    vm.live.pos, vm.live.target = np.array([0.0, -6, 0]), np.zeros(3)
    column = vm.live.clim
    vm.tools.slice.setChecked(True)
    assert vm.live.slice and vm.live.clim[1] < column[0] - 5  # log g/cm^3 of a pc-sized ball of ~Msun: far below log Σ
    assert vm.panel.look_panels.rows["gas"]["clim_label"].text() == "log ρ [g/cm³]"
    cv = vm.canvas
    assert wait(qapp, lambda: cv.proxy_image() is not None and cv.proxy_ready())
    img = cv.proxy_image()
    a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())
    rgb = a[:, : 4 * img.width()].reshape(img.height(), img.width(), 4)[..., :3].astype(int).sum(axis=2)
    assert rgb[img.height() // 2, img.width() // 2] > 100 and rgb[2, 2] < 30  # the ball cut through its centre, nothing around
    vm.request_refine()
    assert wait(qapp, lambda: ed.render_client.requests)
    assert ed.render_client.requests[-1]["state"].get("slice") is True
    vm.tools.slice.setChecked(False)
    assert not vm.live.slice and vm.live.clim[0] > -10
    # the movie: a key made a slice
    ed.set_mode("movie")
    ed.goto_key(0) if hasattr(ed, "goto_key") else None
    n = len(ed.path.keyframes)
    ed.key_current()
    i = ed.key_index()
    ed.tools.slice.setChecked(True)
    k = ed.path.keyframes[i]
    assert k.state.slice and len(ed.path.keyframes) >= n
    assert ed.path.evaluate(k.t).slice


def test_display_units(qapp, viewer, tmp_path):
    """Units detected from the dumps at launch; the Units menu changes the numbers shown, never what is stored or drawn."""
    vm, ed = viewer, viewer.ed
    assert ed.units["length"] == "pc" and ed.units["column"] == "M☉/pc²"  # the sim's code units are pc, Msun
    assert ed.path.look["units"] == vm.look["units"] == ed.units
    titles = [a.text() for a in ed.menuBar().actions()]
    assert "&Units" in titles and ed.unit_actions[("length", "pc")].isChecked()
    r = vm.panel.look_panels.rows["gas"]
    clim = vm.live.clim
    assert r["lo"].value() == pytest.approx(clim[0] - LOG_MSUN_PC2, abs=0.006)  # stored in cgs, shown in M☉/pc²
    assert "t = " in vm.player.label.text() and "Myr" in vm.player.label.text()
    ed.unit_actions[("column", "g/cm²")].trigger()
    ed.unit_actions[("length", "au")].trigger()
    assert vm.live.clim == clim and r["lo"].value() == pytest.approx(clim[0], abs=0.006)  # the same range, shown in g/cm²
    assert r["clim_label"].text() == "log Σ [g/cm²]" and ed.unit_actions[("length", "au")].isChecked()
    assert vm.tools.dist.suffix() == " au"
    # lengths kept in pc shown in au: the group radius, by default 2% of the distance to the target
    assert ed.group_radius_pc is None and ed.group_radius(vm.live) == pytest.approx(0.02 * vm.live.distance * ed.pc_per_unit())
    combo = r["quantity"]
    items = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
    assert items["vx"] == "vx [km/s]"
    ed.set_units(velocity="au/yr")  # the quantity list follows the units
    items = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
    assert items["vx"] == "vx [au/yr]"
    ed.set_units(preset="disc")
    assert ed.units["time"] == "yr" and "yr" in vm.player.label.text()
    ed.set_units(preset="auto")
    assert ed.units["length"] == "pc"
    f = str(tmp_path / "p.json")
    ed.set_units(length="kpc")
    ed.path_file = f
    ed.save_path()
    from plouf.path.campath import CameraPath

    assert CameraPath.load(f).look["units"]["length"] == "kpc"  # saved with the path


def test_orthographic_in_both_modes(qapp, editor):
    """The orthographic box: the view mode's camera, the movie's key; the target keeps its size, picking follows the parallel lines."""
    from plouf.path.camera import project

    ed, vm = editor, editor.viewmode
    ed.key_current()
    ed.tools.ortho.setChecked(True)
    k = ed.path.keyframes[ed.key_index()]
    assert k.state.ortho and not vm.live.ortho and ed.path.evaluate(k.t).ortho
    ed.undo()
    assert not ed.path.keyframes[0].state.ortho and not ed.tools.ortho.isChecked()
    ed.viewfinder.grab()
    ed.set_mode("view")
    assert wait(qapp, lambda: vm.sample is not None)
    clim, dist, fov = vm.live.clim, vm.live.distance, vm.live.fov
    vm.tools.ortho.setChecked(True)
    assert vm.live.ortho and (vm.live.clim, vm.live.distance, vm.live.fov) == (clim, dist, fov)
    assert wait(qapp, lambda: vm.canvas.proxy_ready())
    vm.request_refine()
    assert ed.render_client.requests[-1]["state"]["ortho"] is True
    pan = vm.tools  # the frame height replaces fov and distance, in the display unit
    assert pan.fov.isHidden() and pan.dist.isHidden() and not pan.frame_height.isHidden()
    assert pan.frame_height.value() == pytest.approx(vm.live.frame_height, rel=1e-3) and pan.frame_height.suffix() == " pc"
    pan.frame_height.setValue(2.0)
    assert vm.live.frame_height == pytest.approx(2.0) and vm.live.fov == fov
    vm.zoom(0.5)
    assert vm.live.frame_height == pytest.approx(1.0) and pan.frame_height.value() == pytest.approx(1.0)
    vm.tools.ortho.setChecked(False)
    assert not pan.fov.isHidden() and not pan.dist.isHidden() and pan.frame_height.isHidden() and vm.live.fov == fov
    vm.tools.ortho.setChecked(True)
    vm.live.pos = vm.live.target + (vm.live.pos - vm.live.target) * 0.05  # inside the gas: a sink behind the camera is still picked
    vm.live.fov = 150.0
    ids, pts = ed.sink_points(vm.live.dump)
    sx, sy, _ = project(vm.live, pts[2:3], 800, 600)
    assert vm.pick_target(vm.live, 800, 600, sx[0], sy[0]) == ids[2]

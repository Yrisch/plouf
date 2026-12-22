# CLAUDE.md — working on plouf

Guidance for AI coding agents (and humans) changing this code. User-facing docs are in
`README.md`; this file covers architecture, invariants and how to test.

plouf explores simulation dumps (view mode, the default) and builds camera paths
through them in a Qt editor (movie editor), rendered into movies. Today the data are
Phantom dumps (SPH) and RAMSES outputs (AMR cells, dark matter, stars); **no paradigm is
special**: others, as moving meshes, must be able to slot in (see "Adding a data paradigm"). Column densities come from a *scene*
(`scenes/`), rendered by an *engine*: shamrock (python module `shamrock`, from
`<shamrock build>/pysham`) or plouf's own native renderers (numba). Python: numpy,
scipy, numba, matplotlib, Pillow, PyQt6, optionally shamrock; pytest for the tests.

## Running

```bash
./plouf dumps...  [--path p.json] [--sycl 0:0] [--sample 400000] [--format phantom]
                  [--proxy-cache 1024] [--keyboard qwerty|azerty] [--engine auto|shamrock|native]
./plouf render p.json [--scale 0.5] [--frames a:b] [--mp4 out.mp4] [--sycl 0:0] [--engine ...]
./plouf test [pytest options]
```

The launcher puts `src/` and `$SHAMROCK_BUILD/pysham` (default `../../build`) on
`PYTHONPATH`, the build on `LD_LIBRARY_PATH`, and runs `$PLOUF_PYTHON` (default:
`python3` on `PATH`) with `-m plouf.gui.app`, `-m plouf.render_movie` or
`-m pytest`. Without `pysham/` it warns and runs anyway (native renderer). Nothing is
built here (numba compiles the kernels at first use and caches them); shamrock, if
used, must already be built (README, "Installation").
Without `--path` the window opens in the view mode, with it in the movie editor.

## Layout

```
src/plouf/
  constants.py, path/      camera, camera paths: no data paradigm
    path/track/            what a camera follows: sinks, particles, groups (methods per layer kind)
  data/                    model.py (dump → layers → fields), readers/ (one module per simulation code,
                           format detection), previews/ (per layer kind), proxy cache
  kernels/                 the heavy loops, numba, one implementation each, by domain
  scenes/                  a dump loaded and rendered as columns: interface + registry
    shamrock/<kind>.py     through shamrock, one module per shamrock solver
    native/<kind>.py       plouf's own renderers
  render/                  images from columns and sinks: no data paradigm
  gui/                     the Qt window
  render_movie.py          batch renderer
```

| module | role | may import |
|---|---|---|
| `constants.py` | physical constants (cgs; SI ones `_SI` / `_W` / `_M` for the star photometry), `LEGACY_UNITS` and `DEFAULT_CODE_UNITS`, `DEFAULT_CLIM` (cgs), `SINK_MODES`, `STAR_MAX_RACC_PC` (default star / core threshold of the cluster mode) | — |
| `path/camera.py` | `CamState`, camera maths (`basis`, orbit/turntable/look/level, `_keep_hint`), `project`, `depth`, `ray`, `unproject_delta`, `window_state` (a window of an orthographic view), `frustum_corners`, `stereo_eyes` | numpy |
| `path/campath.py` | `SerialHermite`, `Smoothstep`, `Keyframe`, `CameraPath` (keys → state at t, following, `retime_segment`), `make_orbit`, `DEFAULT_LOOK` (`"layers"`: per layer `show` / `cmap` / `clim` / `opacity`), `normalize_look` (old `show_gas` / `cmap` → the gas layer), `layer_look`, `layer_looks` | path |
| `data/model.py` | what a dump holds, whatever the code: `Dump` (units, time, layers; `main`: the gas, else the first layer of matter, `sinks`; `time`: the one shown, `clock`: the one the velocities go with, both in the dump's code units; `in_look` / `look_name`: the looks call the main layer `MAIN_LAYER`, "gas", whatever it is), `Layer` (name, `kind`: `sph` / `particles` (dark matter, star particles: smoothed, no gas physics) / `amr` (leaf cells) / `points` (sinks) / `unknown`, `n`, `fields`, `meta`, lazy `read(*fields)`, standard quantities `get("pos", "size", "alive", "id", "mass", "vel", "density")`; `read` / `get` take `at=` element indices to read only those), `Field` (dtype, unit dimensions, or the physical `unit` of a field not in code units) | — |
| `data/quantities.py` | what a layer can be drawn as besides its column (`quantities(layer)`: its float fields and `density`), `dims_of` / `plane_dims` / `plane_cgs` (a map's dimensions, cgs value of its code unit), `display` (its display unit label and cgs value), `read_quantity` (stored values), `default_scale`, `label` | numpy, constants, units |
| `data/units.py` | display units: `CHOICES` per kind (length, mass, time, velocity, density, column), `PRESETS`, `detect(code)` (nearest to the dumps' code units), `normalize`, `unit_cgs`, `unit_label`, `time_label`, `migrate_quantity_ranges` (version-1 paths) | constants |
| `data/readers/` | dump readers, one module per simulation code: `base.py` (`DumpReader`: `name`, `sniff`, `open` → `Dump`; `read_sinks`, `read_gas` generic, from the standard quantities), `fortran.py` (`FortranFile`), `phantom.py` (`PhantomReader`: layers from the blocks and particle types), `ramses.py` (`RamsesReader`: an output's folder; the leaf cells, kind `amr`, dark matter and stars; the places of the records computed from the octs' counts, checked with the files' sizes); `__init__.py`: `READERS`, `detect`, `find_dumps` (a folder's), `resolve_format`, `get_reader` | numpy, data |
| `path/track/` | what a camera follows (the only part of `path/` that reads dumps, through `data/`): `__init__.py` (targets: `make_target`, `target_key`, `target_method`, `is_sink`; `METHODS`, `KIND_METHODS` / `methods_for` (layer kind → methods), `pick_center` (the point a click picks in a sample), `Track` base, shared `hermite` / `hold_dead`, `read_members` / `pick_elements` (slot reads checked with ids), `build_target`); `sinks.py` (`SinkTracks`: every sink in every dump, `raw_at` / `sinks_at(dump, look)`, `split_sinks` (sink modes), npz cache); `particle.py` (`ParticleTrack`); `group.py` (`GroupTrack`: sequential mean-shift centre, threads) | numpy, data, constants |
| `data/previews/` | what the instant views draw of a dump, per layer kind (optional): `PREVIEWS` (kind → module), `make_preview(fmt, path, n, layers)` (`None`: the kind has none; the main layer's preview, with those of the other `layers` asked for in its `"layers"`); `sph.py`: `particle_rank`, `preview` (fixed-rank sample with grown smoothing lengths, type `points`); `amr.py`: `octree_keys`, `merged`, `preview` (a coarser grid: blocks of the octree under a threshold of mass drawn as one cell, points too, `whole`: none can be left out) | data, constants |
| `data/proxycache.py` | `ProxyCache(fmt, ...)`: previews in an LRU (`set_layers`: the other layers they carry, the drawn ones; another set empties the cache), prefetch by reader threads, in worker processes for the editor; `missing` (path → error, or `None` for a kind without preview); does not look inside a preview | data |
| `kernels/sph.py` | M4 column kernel (`kernel_column`, `F_Q2` table, `stamp_q2`), `deposit_stamps` (any widths, bands of rows in parallel), `deposit_whole`, `slice_deposit` (3D kernel on a plane; parallel bands or serial) | numpy, numba |
| `kernels/amr.py` | `cell_columns` (length of each pixel's ray in cubic cells: rays at the pixel centres, on finer pixels for small cells, the smallest spread), `columns_between` (segments), `cell_slice`; the view as numbers | numpy, numba |
| `kernels/splat.py` | the proxy splat's per point pass (`class_grids`: project, size class, bilinear deposit; the points wider than the coarsest class drawn one by one; serial, nogil) | numpy, numba |
| `kernels/image.py` | `upsample_add` (cubic, as scipy zoom; `interpolate=False`: positive B-spline weights), `weighted_mean` (a quantity's num / den, NaN where nothing is seen), `gas_index`, `gather`, `shade` | numpy, scipy, numba |
| `kernels/stars.py` | `moffat`, `psf`, `psf_table`, `stamp_stars`, `stretch` | numpy, numba |
| `scenes/__init__.py` | the scene interface (docstring), `ENGINES`, `SCENES` registry (engine, kind) → class, `resolve_engine`, `make_scene` → `LayerScenes` (a scene per layer drawn, by its kind; the gas one is the main scene: time, units, sinks, extinction; `main_only` engines leave other layers to native), `Cancelled`, `alive_sinks` | data |
| `scenes/shamrock/` | `init_shamrock` (the only `import shamrock`, lazy); `sph.py`: `ShamrockSPHScene` (Phantom dump in a shamrock SPH model) | shamrock, path, scenes |
| `scenes/native/base.py` | `NativeScene`: what the native scenes share (loading, units, sinks, quantities, `column`); a subclass reads its elements and draws columns, slices and columns to points; `density_weighted` | kernels, data, scenes |
| `scenes/native/sph.py` | `column_render`, `slice_render`, `column_to_points`, `NativeSPHScene`, `NativeParticlesScene` (kind `particles`, the same kernels) | kernels, path, data, scenes |
| `scenes/native/amr.py` | `column_render`, `slice_render`, `column_to_points`, `NativeAMRScene` (leaf cells) | kernels, path, data, scenes |
| `render/colormaps.py` | `lut`, `lut8` (colour tables of a colormap or a fade), `quantize` | numpy, matplotlib |
| `render/legend.py` | `Legend`: what a frame says beside its picture (time, frame height, a `Colorbar` per layer drawn) in the display units, plain data; `make_legend` | path, data |
| `render/overlays.py` | the marks over the picture: `OVERLAYS` (name → function giving a `Mark`), `patches` (placed RGBA images, for `compose` and the viewfinder), `draw_overlays` | path, data, colormaps, Pillow |
| `render/figure.py` | scientific figures: `save_figure` / `make_figure` (matplotlib without pyplot, laid out in pixels), `axes_of`, `axis_name`, `DEFAULT_FIGURE`, `FORMATS` | colormaps, matplotlib |
| `render/compose.py` | `gas_index`, sink discs (`disc_cover`, `sink_discs`), `compose` (exact; one layer: the uint8 / `shade` paths, several: `blend_layers` in float64), `save_png` | kernels, path |
| `render/proxy.py` | instant views only: `splat_column`, `splat_sph`, float-bits colour tables (`gas_index_fast`, `lut32`), `proxy_frame` | kernels, path, compose |
| `render/stars.py` | `StarLight` (photometry, PSF look constants, stretch, dots, auto exposure), `star_exposure` | kernels, path |
| `render/frame.py` | `FrameRenderer`: scene column + sinks + stars + `compose`; `legend` | render, data |
| `render/server.py` | `server_main` (the editor's render process) | scenes, render, data |
| `gui/*.py` | Qt main window: `app.py` (`Editor`: both modes, menus, movie editor; `main`), `frame` (`build_frame`: a mode's page, tools on top, view, time bar, side panel; `SideSplit`: the panel resized and hidden by its edge; `ViewTools`: the tools of a view, both modes, each adding its own by `add_tools`; `BarButton`: symbols drawn, not font glyphs; `AXIS_VIEWS`), `livecamera` (`LiveCamera`: what the tools do to a mode's camera, inherited by `Editor` and `ViewMode`; the fit of the colour ranges), `viewmode` (`ViewMode`, `ViewCanvas`, `DumpBar`, `ViewPanel`), `worldview`, `viewfinder`, `timeline` (`TimeBar`, `Timeline`), `inset` (`InsetViews`: two views in the room of one, the movie's world view in a small window over its viewfinder), `moviepanel` (`MoviePanel`, the movie editor's side panel; `KeyframePanel`), `inspectors` (the panels' sections and the dialogs; `CameraPanel`: position, target, up, both modes; `KeyMark`: the ◆ beside a value that keys hold, movie editor; `CameraLength`: distance or frame height, in the display unit; `TrackingPanel`: the method clicks pick targets with, a group's radius, Look at / Ride along / Stop, both modes; `LookPanels`: a section per layer, the sinks' being `SinkLook`, shared by both modes; `OverlaysBox`: the overlays' options, shared by both modes; `Editor.dump_layers` gives the layer rows), `section` (`Section`: what the side panels are made of: foldable, an optional checkbox, a summary when folded, the rarer options behind ⋯), `workers` (render process client `RenderClient`, tracks thread, `LatestWorker` for the proxy), `author` (who signs the new looks), `figure` (the scientific figure of the view mode: `ExportWindow`, `FigureBox`), `keymaps`, `qtutil` | everything (of `scenes/`: `ENGINES` and `drawable_kinds` only, never a scene) |
| `render_movie.py` | batch renderer | path, data, scenes, render |

Imports inside the package are relative. Dependency rules:
* only `scenes/shamrock/` imports shamrock, lazily; the GUI process never does;
* nothing outside `gui/` imports Qt;
* `kernels/` imports only numpy, scipy and numba: no camera, look or scene (callers turn
  them into numbers), so kernels serve any paradigm;
* `path/track/` is the only part of `path/` that reads dumps, through `data/` (standard
  quantities, `Layer.get(at=)`); `camera.py` and `campath.py` never import `data/`;
* `path/`, `render/` and the GUI know no paradigm: they see columns, samples and sinks;
  what is specific to SPH lives in `data/readers/` (behind the layers' standard
  quantities), `data/previews/sph.py`, `kernels/sph.py` and `scenes/*/sph.py`;
* the real-render path (`render/frame.py`, `render/server.py`, `render_movie.py`,
  `scenes/`) never imports `render/proxy.py` (tested).

## Processes and threads (editor)

* **Render process**: the scene (shamrock or native) runs in a separate
  `multiprocessing` *spawn* process (`render.server.server_main`) talking over a `Pipe`.
  Requests are dicts (`{"cmd": "render"|"tracks"|"quit", ...}`, renders carry the dump
  `format`); the server drains the pipe and only serves the latest render request (stale
  ones are dropped, except the exports, `"save"`: the process writes their file itself and
  replies `saved`; both modes ask for them through `Editor.export_image`), and first replies `{"type": "engine", "name"}`.
  A render in progress is cancelled when the view it is for is gone: `Viewfinder`
  (`_drop_stale_render`, at paint) calls `RenderClient.cancel()`, which bumps a shared
  generation counter; the server's `check()` (between steps, and between chunks of
  particles in the native renderer) raises `Cancelled` for older requests (not the exports) and replies
  `{"type": "cancelled", "id"}`. The process runs at `RENDER_NICE`. Never import or call
  shamrock in the GUI process.
* **Modes**: `Editor` holds a `QStackedWidget` with the view mode (`ViewMode`) and the
  movie editor page; `Editor.mode` is `"view"` or `"movie"` (`set_mode`). Only the shown
  mode asks for renders and plans the proxy prefetching (`Editor.request_refine` /
  `update_proxy` defer to the view mode or return). Both listen to the render client's `frame`
  / `error` signals and keep the replies whose request id is theirs.
* **Worker threads**: `TracksBuilder` (QThread, sink tracks) and `ProxyCache`'s reader
  threads, which in the editor only dispatch to worker processes (`processes=True`: the
  reading does not take the GUI thread's GIL time; the processes exit with their parent,
  `_exit_with_parent`). Workers never touch widgets: they report through Qt signals
  (`ProxyBridge`) back to the GUI thread; `ProxyCache.close()` stops all callbacks.
* **Movie render** from the editor: a `QProcess` running `-m plouf.render_movie`,
  with `src/` added to its `PYTHONPATH`.
* The instant views (proxy splat, world view) must stay cheap: they run on every mouse
  move and while playing. `Viewfinder.proxy_image` draws a coarse proxy (`PROXY_FAST_PIXELS`,
  half of the sample) while the view changes and the full one (`PROXY_PIXELS`) after
  `PROXY_SETTLE_MS`. The proxy is drawn off the GUI thread (`workers.LatestWorker`: only
  the latest job runs, stale ones are dropped). The job works on a snapshot (camera copy,
  look copy, sample arrays that are replaced, never modified in place) and never touches
  widgets; `proxy_image` returns the last finished image and asks for the current one.
  A camera change in the view mode does not repaint (`Viewfinder.view_changed`): it asks
  for the proxy and the view repaints when it is drawn. Repainting on every mouse move
  only showed the old image again and starved the worker of the GIL (~9 fps instead of
  ~25 on a 2.5M particle dump); don't add per-mouse-move repaints or GUI-thread work.
  `compose` without a star layer takes a uint8 fast path that must give the same pixels as
  the float path (tested). Measure before adding per-frame work there.

## Invariants — do not break (most are tested)

1. **Serial, local interpolation.** The path is a chain of cubic Hermite segments, C1 at
   keys. The velocity at key *k* only uses keys ≤ *k* (parabola through *k-2, k-1, k*);
   exceptions that look at the next key: holds, ease keys, reversals of monotone scalars.
   Consequences that must keep holding:
   * appending a key leaves every earlier segment unchanged (in the exception cases only
     the previous last segment changes);
   * editing key *k* only changes segments *k-1 … k+2*;
   * `CameraPath.evaluate` at a key time returns that key's state exactly (up as typed);
   * consecutive keys with the same position (or target, or up) hold perfectly still,
     even when their dumps differ;
   * retiming a segment (`CameraPath.retime_segment`, `Keyframe.stretch`) leaves every
     other segment unchanged, only shifted in time, with the same velocities at its ends:
     `SerialHermite` estimates velocities on the unstretched durations `h / stretch`, and
     only clamps the ends of the stretched segment itself (no overshoot past ~3×).
   Never replace this with a global spline.
2. **Position is relative to the target**: direction of `pos - target` + log distance,
   with monotone (Fritsch–Carlson) interpolation for scalars so nothing overshoots.
3. **Following**: one set of splines per reference frame (world + each followed sink),
   key values stored minus the sink position at the key dump, blended with smoothstep
   weights. Don't mix frames inside one spline (it caused distance dips before).
4. **`up` is stored as typed** (e.g. exactly `[0, 0, 1]`); only roll changes it.
   `turntable` / `look` pivot around it (`_keep_hint`).
5. **Sinks are identified by their id**, the sink layer's `"id"` given by the reader
   (stable across dumps; for Phantom the slot in the sink block), which is their row in
   `read_sinks` and `SinkTracks` (dead sinks keep their row with mass ≤ 0). Positions between dumps come from
   `SinkTracks` (Hermite with velocities) both in the editor and in renders, so a
   followed sink is exactly where the camera expects it.
   A camera follows a *target* (`path/track/`): a sink id (int), or a particle / group
   (`"particle:<hash>"`, `"group:<hash>"` of its definition, `make_target`). `CameraPath`
   is the one place that resolves targets (`has` / `track` / `position` / `anchor`: sinks
   from `tracks`, the others from `target_tracks`); it keeps their definitions as dicts
   (`targets`, saved: only those the keys follow, `used_targets`; old `"groups"` load).
   The methods a layer offers come from its kind (`KIND_METHODS`); clicks pick in `Editor.pick_layer` (the main
   layer, or if it is a grid the uppermost drawn that has methods). Every track is held
   where its target is gone (accreted). A group's centre is tracked in dump order from
   its own dump (mean shift from the previous centre carried by the velocity) and the
   group is gone where its part is gone: never let it jump to far members (following all
   the members' centre of mass gave 10-30 pc hops on real runs).
6. **Real renders never use the proxy cache.** The previews only feed the instant
   views; a real render loads its dump through its scene (shamrock's own loader, or the
   native scene's full read with the fast reader).
7. **SPH preview stability** (`previews/sph.py`): the living particles with the lowest
   `particle_rank(id)` (the layer's permanent ids, `iorig` in Phantom);
   accreted particles are replaced by the next ranked ones so the sample keeps *n*
   particles and does not flicker. Weight = living gas mass / n (code mass), or one per point where the masses differ
   (`point_weights`; `render/proxy.py thinned` takes every k-th of either).
   A grid's preview (`previews/amr.py`) keeps all the mass in at most *n* cells that fill the space: `"whole"`, so
   nothing thins it (`splat_layer`'s k, the world view, `fit_clim`). Views are framed by mass (`livecamera.mass_sphere`),
   not by number of points: most cells may be void.
8. **Resolution independence of stars**: PSF sizes are defined on a 1920 px frame and
   scaled by `nx / REF_WIDTH`, so drafts (`--scale`) look like the final movie.
9. **Stars without PSF look like the proxy**: `StarLight.dots` gives brightness, colour,
   radius and opacity to both the render (`_dots`, RGBA drawn over the gas by `compose`)
   and the viewfinder proxy (`Viewfinder._draw_stars`, drawn by the proxy worker on the proxy image from the same camera snapshot as the gas, so they never lag it), sizes relative to `DOT_REF_WIDTH`. Change
   the dot look there only.
10. **Auto exposure is a function of path time only** (`stars.star_exposure`, ±0.5 s
   window, clamped ±3 dex), so frames can be rendered in any order or in parallel.
11. **Stereo eyes are parallel with a lens shift**, never toed in: `stereo_eyes` moves the
   mono camera along its right vector (eyes `angle` apart seen from the target) and sets
   `CamState.shift` (horizontal lens shift in half image widths, a whole number of pixels,
   never saved) so the target is centred in both eyes. Everything that maps world to
   pixels goes through `project`, which applies the shift; the shamrock scene's `column`
   renders a centred camera `2|shift|` px wider and crops. A new
   projection elsewhere must honour `shift` too. (Orthographic eyes are turned around the
   target instead: invariant 23.) Both eyes use the mono star exposure.
12. **The native SPH renderer integrates along the real rays.** Each pixel gets
   `m / h^2 F(d / h)` per particle, `d` the distance from the particle to that pixel's
   ray (`kernels/sph.py`), not to the pixel in the image plane (that was 10-20% off near
   the frame edges). Particles below `NORM_BELOW` px spread exactly their projected mass
   (normalised stamps); the coarse levels are chosen from the footprint's width so the
   kernel stays resolved across. It must keep matching shamrock
   (`test_native_renderer_matches_shamrock`) and the exact kernel integrals
   (`test_native_sph.py`).
13. **The modes are independent**: the view mode has its own `CamState`, look, selection
   and preview; switching mode changes neither camera. In the view mode the movie
   editor's actions and window shortcuts are disabled (and vice versa for `Navigate`),
   so Space / Esc / Ctrl+E mean one thing at a time. View keys (`keymaps.VIEW_KEYS`) must
   not use a fly / roll key of either layout.
14. **Sinks are split by the look**, never at load: scenes, tracks and the render process
   carry the raw alive sinks (`id`, `pos`, `mass` [M☉], `racc`), and `split_sinks(look)`
   decides stars / discs per frame (`look["sinks"]`, `constants.SINK_MODES`; none when
   `look["show_sinks"]` is False, the checkbox of the sinks' section). Old path files
   (no `sinks` key) load as `"cluster"` so they render as before; new ones default to
   markers; the old mode `"hidden"` loads as `show_sinks` False.
15. **Real renders keep full precision.** Speed shortcuts (float32, coarser grids or
   samples, the splat kernel's float32 projection, `gas_index_fast` and its float-bits
   tables, `lut32`, `proxy_frame`) live in `render/proxy.py` and are for the instant views
   only (viewfinder proxy, world view). Everything that makes a real render
   (`FrameRenderer`, the render process, `render_movie`, image exports, the editor
   previews) keeps float64 column densities and goes through the exact `compose` path:
   never route it through `render/proxy.py` (`test_real_renders_never_import_the_proxy_helpers`),
   and keep the defaults of shared functions (`splat_sph(dtype=float64)`) exact
   (`test_renders_keep_full_precision`).
16. **Kernels are deterministic.** One numba implementation per kernel, no numpy twin. The
   parallel ones (`prange`) split the image into bands of rows (dealt to the threads in
   turn), never two threads on one pixel, no atomics: results do not depend on the thread
   count (`test_native_renderer_does_not_depend_on_the_threads`). No `fastmath`. Kernels
   that run in the GUI process (the proxy splat) are serial and `nogil`.
17. **Layers are chosen by the look** (`look["layers"]`, bottom first), never by the
   reader or the scene. A look with one layer composes exactly as before the layers (the
   same uint8 / `shade` paths, `test_layers_compose`); several are blended in float64
   (`blend_layers`: the first opaque, the next ones with alpha = opacity × colormap
   position). The main (gas) layer is always loaded, shown or not: it gives the time, the
   units, the sinks and the star extinction. The instant views draw the other ticked layers
   from their previews (`Editor.proxy_layers` → `ProxyCache.set_layers`; `proxy_frame(..., layers)`
   blends them like `blend_layers`, in float32: instant views only). Old looks (`show_gas`, `cmap`) are read as
   the gas layer's options (`normalize_look`), and saved in the new form.
18. **Layer values per key**: a key may set, per layer, its Σ range (the gas's is
   `CamState.clim`), opacity and colormap (`CamState.layers`, only what the key sets);
   the rest comes from the look (`layer_at`). Between keys the numbers follow monotone
   serial splines (invariant 1 holds for them) and a colormap change is a fade over the
   segment: colormap weights eased like the follow frames, drawn as the weighted mean of
   the colour tables (`compose.lut` of a `[(name, weight)]` spec: the same pixels as mixing
   the colours). `evaluate` between keys only puts in `state.layers` what differs from
   the look, so a key set there keeps following the look's defaults. Everything that draws
   a layer resolves it with the state (`layer_looks(look, state)`, `layer_at`).
19. **Quantities are density weighted averages along the rays**, as splash and sarracen
   (`dens_weight`): a layer's look option `quantity` (None: its column) is drawn as
   Σ m A W / Σ m W, numerator and denominator deposited with the same kernels in one
   `column_render(..., values=)` (`test_density_weighted_quantity_matches_brute_force`);
   both upsampled with positive weights (`upsample_add(interpolate=False)`) so the ratio
   never leaves the particles' range; pixels whose column is below
   `QUANTITY_EMPTY_BELOW` × the frame's 99th percentile are NaN, drawn empty (black, or
   the layers under it: such looks always take `blend_layers`). The look's `scale`
   ("log" / "linear", `compose.display_plane`) says what the Σ range (clim) holds; a
   change of quantity refits scale and range (every key's in the movie). A scene that
   draws columns only (shamrock: no `quantities` attribute) leaves quantities to a native
   scene of the layer (`LayerScenes._quantity_scene`). The instant views average the
   previews the same way (`splat_layer`, previews carry `values`). Column looks are
   unchanged pixel for pixel.
20. **Slices are a camera mode** (`CamState.slice`, per key, saved only when set): the
   plane through the target perpendicular to the view (`camera.slice_plane`), drawn as
   the SPH interpolation at each pixel's point of it (`kernels/sph.slice_deposit`, through
   `camera.slice_feet`: the plane faces the camera, so it maps to pixels affinely and
   honours the lens shift; `test_slice_matches_the_sph_interpolation_on_the_plane`):
   density for a column layer, the density weighted quantity otherwise. The
   mode switches at keys (`evaluate`: the segment's first key's); colour ranges are
   splined per run of keys of one mode and held across a switch (`campath.ByMode`), so
   the ranges of one mode never shape the other's. Sinks drawn: those within
   `look["slice_sinks"]` of the frame height of the plane (`compose.sinks_in_slice`,
   renders and proxy); no extinction. Scenes without `slices` leave them to native; the
   instant views use the same kernel, serial (`proxy._slice_layer`, previews carry
   their `code` units).
21. **Units are for display only.** Scenes and previews give maps in the dump's code units, which
   change from one dump to the next in a cosmological run (`SinkTracks.code_units(i)`, `Editor.dump_units(i)`)
   (`Dump.units`: cgs `udist`, `umass`, `utime`, from every reader); colour ranges are
   stored in cgs (log10 on a log scale: `CamState.clim` defaults to `DEFAULT_CLIM`, log
   g/cm²) and mapped through `opts["unit"]` (`compose.display_plane`: the cgs value of
   the map's code unit, `plane_cgs` / `proxy.sample_cgs`). The display units
   (`look["units"]`, `data/units.py`; detected at launch, the Units menu) only change the
   numbers shown (panels, time labels, lengths): changing them changes no pixel and no
   stored value. Lengths kept in physical units (`star_max_racc_pc`, a group's
   `radius_pc`) stay so. Path files are version 2; version 1 ranges (M☉/pc², the old
   display units) are converted at load (`campath._ranges_to_cgs`, quantities once their
   dimensions are known: `units.migrate_quantity_ranges`).
22. **Overlays are drawn once, at the output's resolution**: by `compose` in exports and
   movies, by the viewfinder on screen (`Viewfinder._paint_overlays`, over the proxy and the
   preview renders, which come without them: `FrameRenderer.render(overlays=False)`), both
   from `overlays.patches`. They write what the `Legend` says, never compute it; the editor's
   (`Editor.legend`) and `FrameRenderer.render`'s both come from `make_legend` and are the same
   (`test_the_instant_views_and_the_renders_write_the_same_legend`). Sizes are in px of a
   `REF_HEIGHT` tall frame. Old looks (`time_label`, `label_size`) are read as the time
   overlay's options (`OLD_OVERLAY_KEYS`). The watermark's text is an option of the look
   (saved in the path), given to new looks by the GUI only (`gui/author.py`: `Author.new_look`,
   used wherever the editor makes a look); files without one load with it unticked.
23. **Orthographic is a camera mode** (`CamState.ortho`, per key, switched at keys, saved only
   when set): the limit fov → 0 from infinity with the frame height at the target kept.
   `project` returns the target's distance as the depth of every point, so whatever scales
   with it (`pixel_size`, discs, footprints) and `z > ZNEAR` (nothing is behind) hold for both
   projections: test and scale with `project`'s z, and use `depth()` where the true depth
   matters (what is in front of a star), `ray()` (origin, direction) for lines of sight.
   Columns go through everything, behind the camera position too
   (`test_columns_match_the_kernels_integrated_along_parallel_lines`,
   `test_columns_are_the_limit_of_perspective_from_infinity`). Scenes without `orthographic`
   (shamrock) leave it to native, columns and star extinction. Stereo eyes turn around the target.
   Star fluxes are those at `STAR_ORTHO_DISTANCE_PC`: the zoom does not change them.
   Only `CamState.frame_height` is seen of fov and distance (degenerate): the GUI shows it in
   their place (`inspectors.CameraLength`), `zoom` changes it by the distance (the fov is kept for
   the perspective), and `evaluate` interpolates it, not the two apart.
24. **Scientific figures** (`render/figure.py`, view mode only) are orthographic only, their axes
   the simulation coordinates (`axes_of` agrees with `project`), their picture a real render of
   the window (`window_state`, invariant 15) without any overlay (no watermark), drawn pixel for
   pixel, their texts from the same `Legend` as the overlays. The render process writes them
   (a request with `"save"` and `"figure"`, the options). matplotlib's default style is
   forced: a user's matplotlibrc never changes them.
25. **Cells are uniform cubes, drawn exactly** (`kernels/amr.py`): density × the length of the ray of each pixel
   centre in each leaf, no tree, no smoothing (`test_columns_are_the_integral_along_each_ray`). Cells under
   `RESOLVED` px are averaged on finer rays, the same for every cell of a fineness, so a uniform region has no moire
   (`test_a_uniform_grid_is_uniform`: spreading every small cell's mass over pixels instead rippled by 2%); only those under
   `SMALL` px are spread. A cell across the camera's plane is cut there, culled with the sides of the frustum. A
   quantity is empty only where there is no cell (`empty_below` 0: grids hold real voids).

## Extending

* **New overlay**: a function in `render/overlays.py` returning a `Mark` (its box and how to
  paint it), registered in `OVERLAYS`; its default options in `campath.DEFAULT_OVERLAYS`; its
  name in `inspectors.OverlaysBox.NAMES`. What it writes goes in `Legend`, filled by
  `make_legend`. It is painted lying: turning it (`orientation`), placing, the dark
  outline, opacity, blending, the instant views
  and the panel need nothing more.
* **Heavy loop**: a per particle / pixel / star loop goes in `kernels/<domain>.py` as an
  `@njit(nogil=True, cache=True)` function (`parallel=True` only for render-sized work
  off the GUI thread), behind a plain Python wrapper that converts the arguments; it takes
  arrays and numbers, not a camera or a look. Test it in `tests/test_kernels.py` against
  an independent reference (the formula in numpy, a brute-force loop, a conservation
  law). Vectorised numpy that is already fast enough stays numpy where it is.
* **New dump format** (same paradigm): a module in `data/readers/` with a `DumpReader`
  subclass: `name`, `sniff(path)` (recognise its files from their first bytes,
  cheaply, never raising; `locate(path)` too if a dump is not one file: the format is detected from the dumps, `--format` / the path's
  `"format"` only override it), `open(path)` (the `Dump`: one layer per kind of matter the
  file holds, named `gas`, `dust/<k>`, `sinks`, ... where the code says what they are,
  generic names and kind `unknown` otherwise; `Dump.units` with the cgs values of the
  code units `udist`, `umass`, `utime` (display units are detected from them); read the structure only, field values in
  `Layer.read`, and the code's conventions as the standard quantities of `Layer.get`:
  what is alive, ids, sizes, masses; `read_sinks` / `read_gas` are built on them);
  register it in `READERS`. Add a synthetic dump writer next to
  `tests/phantom.py`. If shamrock should render it, teach the shamrock scene of that kind
  to load it.
* **Adding a data paradigm** (moving mesh cells, ...; `amr` is the example): a reader with the new
  `kind` on its layers; a native scene `scenes/native/<kind>.py` (a `NativeScene`, the interface in `scenes/__init__.py`)
  with its kernels in `kernels/<kind>.py`; register it in `scenes.SCENES`; a brute-force
  column test like `test_native_sph.py`. Optionally a preview for the instant views,
  `data/previews/<kind>.py` registered in `PREVIEWS`: points with a size (type `points`,
  splatted like the SPH sample: moving mesh cells could), or a type of its own the
  viewfinder must learn to draw; without one the viewfinder shows the
  real render when done, meanwhile the scene's `gas_sample` if it has one. Nothing in `path/`,
  `render/` or `gui/` should need to know the paradigm.
* **New shamrock solver**: `scenes/shamrock/<kind>.py` (load the dump into the solver,
  `column` / `column_to_points` through its ray integrals), registered as
  `("shamrock", kind)` in `scenes.SCENES`.
* **New look option**: add the key with its default to `DEFAULT_LOOK`, or to
  `DEFAULT_LAYER_LOOK` for an option of each layer (old path files get it through
  `normalize_look`, in `CameraPath.__post_init__`; a layer option gets its control in
  `inspectors.LookPanels`, shared by both modes: keyed in the movie editor, the per-key
  values on the live camera, the look's otherwise), a control in `gui/moviepanel.py`
  `MoviePanel`, and use it in `render/compose.py` / `render/stars.py` /
  `FrameRenderer.render`. If it affects the instant preview, mirror it in
  `gui/viewfinder.py`; if the view mode should offer it, add it to `ViewPanel`.
* **New per-key value**: add it to `CamState` (with a default, so old files load), interpolate
  it in `CameraPath._build` / `_world`, expose it in `moviepanel.KeyframePanel` (or `CameraPanel`, `ViewTools`: both modes) with a `KeyMark`. A per-key value of a
  layer goes in `CamState.layers`, `layer_at` and `CameraPath._build_layers`. Use monotone
  mode for scalars that must not overshoot.
* **Star look**: tuning constants are at the top of `StarLight` in `render/stars.py`
  (`I_SOFT`, `I_WHITE`, `CORE_FWHM`, `HALO_*`, `SPIKE_FRAC`, `RADIUS`, extinction ratios). The look options `spike_angle`
  and `glow_gamma` (`StarLight.limit_glow`, stars brighter than white) act on top of them.
* **Panel options**: in a `Section`: used often in its `body`, else in its `more` (⋯); its
  `set_summary` says what matters when it is folded. `key` (`"<mode>/<name>"`) names it in the settings.
* **Keyboard**: shortcuts go through `KEYMAPS` / `key_char` in `gui/keymaps.py` (QWERTY
  and AZERTY), view mode keys through `VIEW_KEYS` / `view_shortcuts` (each one is a
  `Navigate` menu action, `ViewMode.build_menu`); never hard-code a letter.

## Testing

```bash
./plouf test                                   # ~25 s, no shamrock needed (numba compiles the kernels on the first run)
PLOUF_TEST_DUMP=/path/to/dump ./plouf test     # + shamrock tests (render process, reader and native renderer vs shamrock)
./plouf test tests/test_interpolation.py -k append
```

* GitHub runs `ruff check` (rules in `pyproject.toml`: mistakes, not style) and the tests without
  shamrock on the oldest and newest Python supported, for every pull request and push to `main`
  (`.github/workflows/tests.yml`). The shamrock tests never run there: run them by hand before merging
  a change of the rendering. A new dependency goes in `requirements.txt`.
* `tests/conftest.py` writes a small synthetic simulation (`sim` fixture): 5 Phantom
  dumps (the last one a single precision "small" dump), a gas ball losing particles to
  accretion, sinks moving on straight lines (so Hermite tracks are exact), one star
  forming at dump 2, one core. `sink_pos(s, dump)` is the exact sink position.
  `XDG_CACHE_HOME` is redirected per test.
* `tests/test_gui.py` runs the real `Editor` offscreen with `StubRenderClient` in place of
  the render process (`answer()` replies to a request with a blank frame); it drives it
  with Qt events (clicks, keys) and editor methods. Fixtures: `editor` (movie editor),
  `viewer` (the `ViewMode` of an editor in its default view mode). Wait for background
  work with the `wait(app, cond)` helper, never with sleeps.
* `tests/test_native_sph.py` checks the native SPH renderer against brute-force ray
  integrals (no shamrock needed) and runs the render process and the batch renderer with
  it; `tests/test_amr.py` the same for the cells; `tests/test_kernels.py` checks each kernel against an independent reference;
  `tests/test_proxy.py` the instant views' helpers; `tests/test_ramses.py` the RAMSES reader (writer:
  `tests/ramses.py`, copies of octs hold wrong values on purpose); `tests/test_particles.py` dumps without gas
  (`tests/collisionless.py`, a made-up format).
* Each invariant above should have a test; add one with any new behaviour, and run the
  whole suite before finishing. A change that alters rendered pixels on purpose should
  say so; otherwise compare before/after images.
* Manual GUI checks outside pytest: `QT_QPA_PLATFORM=offscreen`, `XDG_CONFIG_HOME` to a
  temp dir; the editor with no dumps opens a file dialog, and closing with unsaved changes
  opens a "save?" dialog — both hang a headless run (end scripts with `os._exit(0)`).

## Style

* Comments and docstrings explain *why* and give units; code units vs physical units
  (pc, M☉, M☉/pc²) are always explicit in names or comments. Constants go in
  `constants.py`, not as literals.
* Vectorise with numpy; loops over particles, pixels or stars go in `kernels/` (numba),
  never as Python loops.
* Match the surrounding code: short helpers, no new dependencies without need.
* When changing behaviour visible to users, update `README.md` in the same change.
* Every source file starts with the license header (4 comment lines, `SPDX-License-Identifier:
  CECILL-2.1`); copy it from any existing file into new ones.

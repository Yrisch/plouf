# plouf — explore Phantom and RAMSES simulations and make movies of them

```bash
./plouf ../esc_00*                      # view mode: explore the dumps (time order, globs ok)
./plouf ../run                          # the same with every dump of a folder
./plouf ../esc_00* --path orbit.json    # movie editor: open / create a camera path file
./plouf render orbit.json --scale 0.5   # batch render (draft at half res)
./plouf render orbit.json --frames 0:150 --sycl 0:0 --mp4 movie.mp4
./plouf render orbit.json --stereo      # flat-screen stereo pair (even files left eye, odd right)
```

plouf (French for *splash*) has two modes, switched in the **Mode** menu (Ctrl+1 / Ctrl+2):
a [view mode](#view-mode) to navigate through the dumps, the default, and a
[movie editor](#movie-editor) to build keyframed camera paths, opened by `--path` or
when you open a camera path. The renders use shamrock, or plouf's own native renderer
when shamrock is not installed (see [Rendering without shamrock](#rendering-without-shamrock)).

Working on the code (or letting an AI agent do it)? Read [`CLAUDE.md`](CLAUDE.md) first:
architecture, invariants of the path interpolation, how to extend and test.

## Installation

plouf is Python (its heavy loops are compiled by numba at first use); nothing to build
besides shamrock itself, which is optional.

1. **Build shamrock with its python module** (see the shamrock documentation). The build
   directory must contain `pysham/` and the `libsham*.so` libraries. The launcher looks
   for it in `../../build` (plouf sitting in `<shamrock>/tmp/plouf`); otherwise set
   `SHAMROCK_BUILD`. Without shamrock, plouf still runs: the renders use the native
   renderer (see [Rendering without shamrock](#rendering-without-shamrock)) and the
   launcher says so at start.
2. **Create a python environment** (Python 3.12 or newer) with the dependencies, from plouf's directory. Use the same python version
   as the one shamrock was built against, or `import shamrock` will fail (plouf then
   falls back to the native renderer):

   ```bash
   python3 -m venv ~/venvs/plouf
   ~/venvs/plouf/bin/pip install -r requirements.txt
   ```

   `ffmpeg` on the `PATH` is only needed for `render --mp4`. The first start compiles
   plouf's kernels with numba (~10 s, cached in `src/plouf/kernels/__pycache__`, or in a
   user cache directory if that is not writable).
3. **Tell the launcher which python to use.** It runs `$PLOUF_PYTHON`, or `python3`
   from the `PATH` when it is not set (so an activated venv works):

   ```bash
   # once, in ~/.bashrc (or ~/.zshrc)
   export PLOUF_PYTHON=~/venvs/plouf/bin/python
   export SHAMROCK_BUILD=/path/to/shamrock/build   # only if not ../../build
   ```

4. **Check**:

   ```bash
   B=${SHAMROCK_BUILD:-../../build}
   PYTHONPATH=$B/pysham LD_LIBRARY_PATH=$B ${PLOUF_PYTHON:-python3} \
       -c "import shamrock, PyQt6, scipy, matplotlib, PIL; print('ok')"
   ```

   (without shamrock, leave `shamrock` out of that line), then `./plouf your_dumps_*`.
   Optionally link the launcher into your `PATH`
   (`ln -s $PWD/plouf ~/.local/bin/plouf`); it resolves its own location.

Caches: sink trajectories go to `~/.cache/plouf/` (`$XDG_CACHE_HOME`), editor settings
to the Qt settings of the user.

## View mode

The default mode: the view fills the window, with a side panel. No keyframes, no
timeline: fly around a dump, step through the dumps, follow a star or the gas, save images.

| keys (as in splash where it has one) | |
|---|---|
| **Space** / → , **B** / ← | next / previous dump (Shift: 10 dumps) |
| Home / End | first / last dump |
| **P** | play through the dumps (rate under the view, waits for each dump's gas) |
| mouse | LMB orbit · Shift+LMB / MMB pan · RMB look around |
| wheel | dolly · Ctrl+wheel fov · Alt+wheel dolly zoom |
| + / - | zoom in / out (fov; orthographic: frame height) |
| 1 / 3 / 7 | front / side / top view (AZERTY: & / " / è) |
| WASD/RF, Q/E | fly, roll (AZERTY ZQSD/RF, A/E; Shift ×5) |
| O | recentre on the gas |
| C | auto colour range from the gas in view |
| click, **T**, Shift+T | select a star / core, look at it / ride along with it through the dumps (T again: stop) |
| G · H · Esc | thirds grid · key help · deselect |
| Ctrl+E | save the view as a PNG (*image width* in the Rendering section, the view's aspect) |
| Ctrl+Shift+E | prepare a [scientific figure](#scientific-figures) (Esc: close it) |

All of them are also in the **Navigate** menu. Around the view:

* **on top**, the tools: the Front / Side / Top views (with the axes they show; lit when the camera
  is on one), Recentre, Orthographic, Slice, the fov and the distance to the target (orthographic:
  the frame height), and *Save* (an image, a scientific figure);
* **under it**, the dumps: step, play, the slider, the dump shown and its time, the play rate;
* **on the right**, the panel: a section per layer (with its Σ range) and the sinks (with the star
  exposure), the camera (position, target and up), tracking (what clicks pick, follow), the overlays (time, watermark, scale bar,
  colorbars), the rendering (*render size*: the real render's size relative to the view, lower is
  faster; *image width*: of what is saved).

Messages (a file saved, a dump loaded, ...) show for a few seconds at the top of the view (both modes).

Like in the movie editor, the view shows
the instant particle proxy while you move, then the real render when you stop.

The sections of the panels (both modes) fold: click their header. Folded, it says the essential (what
the camera follows, which overlays are shown, ...); its checkbox draws the layer, the sinks or the overlay;
**⋯** shows the rarer options. The edge of the panel resizes it when dragged, and hides it or shows it again when
clicked (the small arrow). What you leave open, the width of the panel and whether it is shown are remembered, for
each mode.

The view mode has its own camera and look, independent from the movie editor's (switching
mode does not carry the view over); both share the dumps, the proxy cache and the sink
trajectories.

### Scientific figures

*Save → Scientific figure…* (Ctrl+Shift+E) makes a figure of a window of the
view: the picture with its axes, a colorbar per layer drawn on its side and the time. The view
becomes orthographic (in perspective a position on screen has no coordinates) until the figure
is closed, which gives the camera back.

* **Window**: drag its edges, its corners, or its inside to move it; *square* and *centred* (on
  the camera's target) constrain it. The rest of the view turns, pans and zooms the camera as
  usual. It is rendered on its own, at its *picture width*, not cropped from the
  screen; the size of the picture in pixels is written on the window, and every pixel of the
  picture is one of the PNG (which is larger: the axes and colorbars are around it).
* **Axes**: the simulation coordinates in the display units. Along an axis of the simulation the
  label is its name (`x [pc]`, decreasing if it is seen from behind); otherwise the combination of
  coordinates the axis measures, e.g. `0.71 x + 0.71 y [pc]`. The Front / Side / Top views give pure axes.
* **Options**: the title (empty: none; `$math$` as in matplotlib), the opacity of the time on the
  picture (0: not written), the font size (in points, for a picture whose longest side is 6 inches),
  a white or dark background.
* **Files**: PNG, PDF or SVG (the texts are vectors in the last two), by the file name's extension.

The overlays, the watermark among them, are not drawn on figures.

## Movie editor

The window is laid out as in the view mode:

| area | what |
|---|---|
| **tools** (top) | those of the view mode, on the movie's camera: Front / Side / Top, Recentre, Orthographic, Slice, fov and distance (or frame height). Then the keys: **◆ Key** (lit when the playhead is on a key), **Delete key**, **Orbit…**. *Save*: the path, the current frame at full resolution, the movie. In a narrow window the first buttons only show their pictures. |
| **camera view** (middle) | what the camera sees. Instant particle proxy while you move, then the real render (shamrock or native; layers + stars + cores, same compositor as the movie) ~0.2 s after you stop. Moving again drops a render in progress, so it never slows the view down. |
| **world view** (small window) | simulation overview (particle splat, stars, cores), the path (coloured by time), every keyframe as a frustum with its number, the live camera in white. Drag the dots to move camera positions, the crosses to move targets (Ctrl: both). |
| **timeline** | keyframes (drag to retime, Shift+drag to stretch the segment before a key, right-click to delete), simulation dump track, playhead (click / drag to scrub). Stretched segments are drawn in orange with their factor. |
| **panel** (right) | in sections: the **camera** (position, target, up), the **keyframe** under the playhead (its dump, ease; key it or delete it), the **movie** (duration, fps, output and preview resolution), **tracking**, a section per layer and the sinks', the **overlays**. |

The world view is a small window over the camera view, moved by the see-through bar at its top: *Swap* exchanges them (to edit the path in large),
*Hide* leaves the camera view alone (a *World view* button brings it back), its corner resizes it. Where it is, its size
and whether it is shown are remembered.

**◆ marks what keyframes hold.** Beside a value, full and yellow: the key under the playhead sets it (every
key has its own Σ range, star exposure, camera, dump). Hollow: it is the movie's, for every key that
does not set its own; click the ◆ of a colormap, an opacity or the range of a layer other than the gas to make it this
key's, click again to give it back. Grey: the playhead is between keys, press K to key what is shown.

Started without dumps (`./plouf`), plouf asks for them: select the dumps, or a
camera path `.json`, which is opened in the movie editor with the dumps it lists.

Workflow: scrub to a time, fly the camera in the viewfinder, press **K**.
When the playhead is on a keyframe, all edits change that keyframe.
`Edit → Insert orbit…` generates a turn (or a spiral with *end distance* < 1, or a
time-lapse with *end dump index*) starting from the current camera.

**Stretching a segment** (`Edit → Segment duration at playhead…`, Ctrl+T, right-click on
the timeline between two keys, or Shift+drag a key): changes the time between two keys
without touching the rest of the movie. The keys after it move with it, everything before
and after plays exactly as before (only later), and the camera enters and leaves the
segment at the same speed; inside it, the camera takes the extra time in the middle, and
the simulation dumps go by slower. Past about 3× the camera would have to turn back to
keep its speed, so it slows down at the ends of the segment instead. Shortening works
the same way.

Viewfinder: LMB orbit · Shift+LMB/MMB pan · RMB/Ctrl+LMB look around · wheel dolly ·
Ctrl+wheel fov · Alt+wheel dolly-zoom · WASD/RF fly · Q/E roll (Shift ×5).
AZERTY keyboards: `View → Keyboard layout` or `--keyboard azerty` (remembered) gives
ZQSD/RF fly · A/E roll, and &/"/è for the 1/3/7 world views.
`View → Show frame rate` (off by default, remembered) shows in the view mode how many new
images per second reach the view, and how long the last proxy took to draw.
World view: click an end of the axis gizmo (bottom left) to look from that side (+X, -Y, ...),
click it again for the opposite side; 1/3/7 front/side/top, F frame all.
Global: K key · Del delete key · Ctrl+T segment duration · Space play · Shift+Space play until the next key · ←/→ frame · PgUp/PgDn keys · Esc reset the
live camera to the path · Ctrl+Z/Ctrl+Shift+Z undo/redo · Ctrl+E export full-res frame.

## Instant views and the proxy cache

The viewfinder proxy and the world view splat a sample of 400k gas particles per dump
(`--sample`). The samples are read straight from the dump files by a fast reader (only
the positions and smoothing lengths, ~0.2 s per dump, no shamrock) by 4 background reader
processes (they exit with plouf, even if it is killed), kept in memory
(`--proxy-cache`, MB, default 1024: ~210 dumps) and prefetched: the current dump first,
then the dumps the movie visits, nearest in movie time first (ahead of the playhead
first). A green strip under the timeline dump track marks the frames whose gas is in
memory. Scrubbing and playing (~15 fps) show the gas of every frame at once; the
renderer only loads a dump for the real preview when you stop, and for the renders. The
view mode uses the same cache (current dump first, then the next ones). The sample is the
preview of particles, a coarser grid that of AMR cells (below); for a kind of data without a preview of its own the viewfinder
shows the real render once it is done, and meanwhile the render process's own sample of
the loaded dump if its renderer gives one.

For AMR cells (`data/previews/amr.py`) the preview is a coarser grid of at most 400k cells: the blocks of the octree under some
mass are merged into one cell, so the detail stays where the matter is and all the mass is there. Each cell is drawn as a
Gaussian a little wider than it: smoother than the real render, usually within 0.1 dex of it. About 1 s per output of 2 to
3M cells to read and merge, in the background.

The sample of particles is the 400k living ones with the lowest fixed random rank of their id
(`iorig` in Phantom): the same particles from one dump to the next, an accreted one is
replaced by the next ranked one, so the proxy does not flicker. Each sampled particle keeps
its smoothing length, grown by (N / 400k)^(1/3) for the sampling, and is drawn as a Gaussian
of its kernel's width on screen: the proxy is sharp where the gas is dense, smooth where it
is diffuse, within ~0.1 dex of the real render. It is drawn at the view's resolution (up to
full HD) once the view stops changing for 0.2 s, coarser and from half of the sample while
you move or play. The proxy is drawn in a background thread, so the window never waits for
it: while you move, the view shows the last proxy drawn until the next one is ready (about
25 per second for a 400k sample). To be fast, the proxy is projected in single precision and
picks its colours from a table (no logarithm per pixel), so a pixel can be one colormap step
off. The real renders (preview, image export, movie) always keep full precision.

### Dump formats

The fast readers (gas sample for the proxy, sinks for the trajectories) are pluggable:
`src/plouf/data/readers/` holds one module per simulation code, each a `DumpReader`
(`sniff`, `read_gas`, `read_sinks`) registered in `READERS`. `phantom` and `ramses` so far.
The format is detected from the dumps (each reader recognises its files); `--format`
or a `"format"` in the path file overrides it. A reader describes a dump as *layers*
(`src/plouf/data/model.py`): gas, dust (one layer per grain size), sinks, ..., each with
its kind (`sph` particles, `points`, or `unknown` for what plouf cannot interpret yet) and
its fields, which are only read when needed. For Phantom: one layer per particle type
(dust types named from the header), the sinks, and any other block as an `unknown` layer. Supporting another code (gadget,
shamrock dumps, ...) means adding a reader module there. The real renders load each layer
they draw through a *scene* (`src/plouf/scenes/`) for its kind (`sph`, `particles`, `amr`; a
moving mesh would be a new kind, with its own scene): shamrock's
(`scenes/shamrock/sph.py`, SPH gas only), or the native one, which reads the layer with
the reader (`scenes/native/sph.py`: SPH gas without shamrock, dust, dark matter, stars; `scenes/native/amr.py`: cells).

**RAMSES** (`data/readers/ramses.py`, 3D runs): a dump is an output's folder, `output_00080`. Give the folders
(`./plouf run/output_000*`), or the run's (`./plouf run`, or *File → Set simulation dumps from a folder…*); in the dialog
for files, pick any file of the outputs. Its layers:

* **dark matter** and **stars**, told apart by their family, or by their birth time in older versions. These
  particles have no smoothing length: each is spread over the cell size of its level;
* **gas**, the leaf cells of the octree, each a uniform cube: see [the native renderer](#rendering-without-shamrock). It is the
  main layer; without gas, the dark matter is.

A camera cannot follow gas cells (they do not move with the gas), but it can follow dark matter and stars: tick one of
those layers, clicks then pick in the uppermost one drawn.
The gas variables have the names the run wrote (`hydro_file_descriptor.txt`), else those of the usual hydro and
MHD layouts (`metallicity` if the particles have one; what is not known: `scalar_1`, ...). A cosmological run is in
comoving coordinates, its times are ages of the universe. Not read: RAMSES's sinks, gravity files, and 1D / 2D runs.

The layers drawn are in the look (`"layers"` in the path file): by name, bottom first,
each with `show`, `cmap`, `clim` (`null`: its Σ range is the keys') and `opacity`. The first
layer shown is opaque; each next one is blended over it, more opaque where it is denser
(opacity × its colormap position), so gas and dust can be seen together. In both
modes the panel has a section per layer the dumps have (read from the first
and last dump) that plouf can draw, and one for the **sinks**, if a dump has any; its checkbox draws it. A column layer's has its
quantity, its log Σ range, its colormap and its opacity; the sinks' has the sink mode, the controls of that mode and, with stars,
the star exposure and extinction. Σ ranges, star exposure and extinction belong to the
camera: in the movie editor they are the key's, in the view mode the view's. Each column
layer's **Auto** button fits its range on that layer in view (C: the gas's). A layer ticked
for the first time gets a default range fitted on its own particles (used by every key
that does not set its own), not the gas's. In the movie editor the colormap and the
opacity are the movie's, for every key, until their ◆ is clicked: then this key's own (the
colormap fades from the previous key's over the segment). Unticking a layer folds its section
and keeps its settings. The instant views draw every ticked layer that has a preview
(particles: a sample of them, cells: a coarser grid; read with the gas's; ticking a layer reads the
cached dumps again with it), blended like the real render.

Each layer's section has a **quantity** list: the column density (the default), or one of the
layer's quantities, its fields (temperature, velocities, ... shown in the display units,
below) and its density (for SPH, ρ = m (hfact/h)³). A quantity is drawn averaged along each line of sight, weighted by density, as
splash and sarracen do: ⟨A⟩ = ∫ρA dz / ∫ρ dz, for SPH Σ mA W / Σ mW with the same kernel
integrals. Positive quantities get a log scale and inferno, signed ones (velocities) a
linear scale and coolwarm (the colormap follows the scale while it is one of these two:
one you picked yourself is kept). Choosing a quantity refits the colour range (in the movie
editor, every key's). The first view of the view mode fits its ranges on its sample. Pixels where almost no gas is seen (a column below 10⁻⁶ of the
frame's bright ones) are drawn empty, showing the layers under it. Quantities are drawn by
plouf's own renderer, even with `--engine shamrock` (shamrock draws columns only): the
first frame of a quantity loads the dump in it.

**Slices.** The **Slice** button over the view (in a movie, per key) draws the layers on the plane through the target, facing the
camera, instead of through the whole line of sight: a column layer shows its density
there (log ρ [g/cm³], the SPH interpolation Σ m W(r, h) at each pixel's point of the
plane, as the cross sections of splash and sarracen), a quantity its density weighted
value there. Only the sinks within 5% of the frame height of the plane are drawn
(`slice_sinks` in the look), and the stars are not dimmed by extinction. Ticking or
unticking it refits the colour ranges. In a movie a key switches at itself: the segment
before a switch keeps the previous key's ranges, and the ranges of slice keys are
interpolated among slice keys only (those of column keys among column keys). Slices are
drawn by plouf's own renderer, even with `--engine shamrock`.

**Orthographic view.** The **Orthographic** button (next to *Slice*, per key in a movie) draws
the view from infinity, the limit of a fov going to 0 while the camera moves away: the
lines of sight are parallel, so an object has the same size at any depth and lengths are
exact everywhere in the picture. The fov and the distance have no meaning of their own
there: the **frame height** is shown in their place, the height of the picture in the display
length unit, which the wheel (with Ctrl or not) and, in the view mode, + / - change too. What is at the target
keeps its size when it is switched, and the fov is kept for the perspective. Between two
orthographic keys the frame height is what is interpolated. Nothing is behind such a camera: columns go through the whole
simulation, whatever the camera position. Stars shine as
from 10 pc (their absolute magnitude), whatever their depth and the zoom; the star exposure
adjusts them. In
a movie it switches at keys, like slices, and it is drawn by plouf's own renderer, even
with `--engine shamrock`.

**Units.** Every number plouf shows (colour ranges, times, distances, the group radius,
the star / core threshold, the core radius) is in the *display units*, which only change
how numbers are shown: the dumps' values (code units) are what is computed with, and
colour ranges are saved in cgs. At launch they are detected from the dumps' code units
(whatever the code: each of length, mass and time the nearest common unit, the column and
density units from the scale: pc and M☉/pc² for a cloud in pc, au and g/cm² for a disc in
au, kpc for a galaxy). The **Units** menu changes them: Length (cm, km, R☉, au, pc, kpc,
Mpc), Mass (g, M⊕, M_J, M☉), Time (s, day, yr, kyr, Myr, Gyr), Velocity, Density, Column
density, each also *code* (the dumps' own); and **Presets** (Auto: detected again;
stellar, disc, cloud, galaxy, code). They are saved with the path (`look["units"]`) and
used by `render` for the time label.

## Tracking: following a star, a core, a particle or a group

The **Tracking** panel (both modes, one choice for both) sets what a click picks to follow,
among the methods the loaded layers offer (sinks for the sink layer; for SPH, dark matter and star layers a
particle or a group: following one cell of an AMR grid would make no sense). Particles are picked in the main
layer, or if it is a grid in the uppermost layer drawn that has some:

* **Particle** (default): clicking the gas picks the gas particle nearest the gas under the
  click; it is followed like a sink, with its own positions and velocities, and held in
  place once it is accreted. Cheap: about 9 s for 1000 dumps of 2.5M particles.
* **Group**: clicking the gas picks the particles within the *group radius* (default 2% of
  the distance from the camera to its target)
  of the gas under the click, followed by the centre of the part of them picked (below).
* **Sink**: clicks pick sinks only.

Whatever the method, clicking a star / core picks that sink (white ring), unless the sinks
are not drawn (their checkbox unticked): then they are not picked and the
Sink method is not offered in that mode. Then:

* **Look at**: the camera stays where it is and keeps the target at the centre (tripod).
* **Ride along**: the camera moves with the target, keeping its offset (chase camera); you
  can still orbit / dolly around it.
* **Stop**: back to a world camera.

Press K to key it. Keys that follow a target have a cyan ring on the timeline, the
followed target a cyan ring in the views (editor only, never rendered). Each frame (the
world and every followed target) has its own smooth curves through the keys, and the
camera blends from one key's frame to the next one's, so following, switching from one
target to another (the target glides to the new one while the camera moves to its new
offset) and releasing are all smooth. Changing the dump of a following key moves it with
its target.

Sink trajectories are read from the sink block of every dump in the background (a few
seconds for 1000 dumps, cached in `~/.cache/plouf/`). A sink is identified by an id its
reader gives, stable across dumps (for Phantom its slot in the sink block). Between two
dumps every target follows a cubic Hermite curve built from its positions and velocities
(finite differences in dumps without velocities); stars and cores are also drawn there in
the renders, so a followed sink stays exactly where the camera expects it.

A particle's or a group's track is read in the background when it is selected (only the
slots of its particles, checked with their ids, four dumps at a time, then cached in
`~/.cache/plouf/`); Look at / Ride along wait for it, and the panel shows the progress.
Picking another one stops reading the previous one, unless something follows it.

A group is followed from the dump it was picked in, forwards and backwards: in each dump
its centre is the centre of mass of its members within the group radius of where it
should be (the previous dump's centre moved by the group's velocity), so it stays on the
gas picked while that lasts, even as the rest of the members spread out (their centre of
mass would drift, then jump by tens of pc as the last ones scatter). Where the gas picked
is gone (accreted, dispersed: no member left within the radius, or fewer than 1% of them
alive), the group is held in place, like an accreted sink. A 1 pc group of 40 000
particles takes about 100 s for 1000 dumps.

The path file saves the particles and groups its keys follow (`"targets"`: method, layer,
dump, the point picked in code units, a group's radius in pc), and `plouf render` reads
their tracks (from the cache when the editor read them).

## Path file (JSON)

```json
{ "version": 2, "fps": 30, "duration": 12, "resolution": [1920, 1080],
  "dumps": ["/abs/esc_00400", "/abs/esc_00500"], "format": "phantom",
  "look": {"layers": {"gas": {"show": true, "cmap": "inferno", "clim": null, "opacity": 1},
                      "dust/0": {"show": true, "cmap": "viridis", "clim": [-4.7, -1.7], "opacity": 0.8}},
           "units": {"length": "pc", "mass": "M☉", "time": "Myr", "velocity": "km/s", "density": "g/cm³", "column": "M☉/pc²"},
           "show_stars": true, "show_cores": true, "core_radius": null, ...},
  "keyframes": [{"t": 0, "pos": [..], "target": [..], "up": [..], "fov": 45, "dump": 0,
                 "clim": [-3.58, -0.18], "exposure": 0, "extinction": 1,
                 "follow": null, "ride": false, "ease": false, "stretch": 1,
                 "layers": {"gas": {"cmap": "magma", "opacity": 0.8}, "dust/0": {"clim": [-4.7, -2.7]}}}, ...],
  "targets": {"group:3f2a…": {"method": "group", "layer": "gas", "dump": 500, "center": [..], "radius_pc": 1.0},
              "particle:9c01…": {"method": "particle", "layer": "gas", "dump": 120, "center": [..]}} }
```

Colour ranges (`clim`) are in cgs: log10 of g/cm² for columns, of g/cm³ for slices, the
field's cgs unit (K for temperatures) for quantities, raw cgs values on a linear scale.
Files written before the units (no `"version": 2`) held them in M☉/pc² (columns) and the
units then shown (km/s, Myr, pc, ...); they are converted at load and get the cloud units
(pc, M☉, Myr) they were shown in.

A key's `layers` (optional) sets, per layer, the values of this key: `clim` (the Σ range of
a layer other than the gas; the gas's is the key's `clim`), `opacity` and `cmap`. What a key
does not set comes from the look. Between keys the ranges and opacities are interpolated
like the camera, and a change of colormap fades from one key's to the next one's over the
segment.

Interpolation is built for shooting keys one after the other: the path is a chain of
segments, one cubic per pair of consecutive keys, joined with the same position and the
same velocity (C1). The velocity at a key is estimated from that key and the ones before
it, so

* **adding a key at the end never changes the segments already shot**;
* editing a key only changes the segments around it (the one before it and the three after it:
  the velocity at a key comes from the two keys before it).

Two cases look at the next key and so also reshape the end of the previous segment, because
the camera must come to rest there: a *hold* (consecutive keys with the same position, or
target, or up: the camera stays exactly still between them, e.g. same place on different
dumps), and the distance / fov / Σ range / exposure turning back (they never overshoot).

Each key has an **ease** checkbox (Keyframe section): zero velocity at that key, the camera
settles into it and starts again from rest (first and last keys of a shot, a pause).

A key's `stretch` is the factor its segment (to the next key) was stretched by: the
velocities are estimated as if the segment had kept its original duration, which is why
a stretched segment changes nothing around it.

The target and the direction of `pos - target` are interpolated this way, the camera
distance through its log (orbits stay circular; *Insert orbit* puts a key every 15° for an
even angular speed), `dump` is linear and rounded to the nearest dump, and a change of
followed sink is a smooth ramp between two keys.

The `up` vector is stored as typed (e.g. exactly `0 0 1`); shamrock's Camera3d makes it
orthogonal to the view direction. The `+X/+Y/+Z` buttons next to it (and *Level horizon*,
= +Z) set it exactly. Orbit drags and head turns pivot around this up vector, so a +Z
camera stays level; only a roll (Q/E) changes it.

## Rendering

* gas: `model.render_column_integ("rho")` with `shamrock.math.Camera3d_f64_3`, Σ in code units (mapped to colours through the range in cgs)
  (or the native SPH renderer, below).
* stars (sinks with accretion radius < 0.01 pc), in true colour:
  * luminosity, radius, temperature from the mass (main sequence relations); black body
    through the CIE 1931 colour matching functions → linear sRGB (a lookup table in T);
  * flux at the true distance from the camera, dimmed by the gas column between camera and
    star (two shamrock half-ray integrals, or the native renderer's kernel sum, Cardelli
    extinction at the sRGB wavelengths,
    `extinction` multiplier per key);
  * analytic PSF stamped at each star's sub-pixel position: Moffat core (FWHM 1.6 px on a
    1920 px frame, ×`psf_scale`, wider in red), Moffat halo, optional diffraction spikes
    (`star_spikes`, turned by `spike_angle` degrees counterclockwise on screen); each stamp
    only as large as the visible part of that star's PSF; sizes scale with the frame width, so a draft and the final movie look the same;
  * colour preserving asinh stretch of the intensity (Lupton et al. 2004), highlights fade
    to white; `exposure` (dex, per key) shifts it;
  * `glow_gamma` (*bright star glow γ* behind the ⋯ of the sinks' section, default 1): tames the stars
    brighter than white. With the physical flux (γ = 1) a star seen 100 times closer is
    10⁴ times brighter: its centre is white anyway, so only its halo and spikes grow, up
    to a large white disc. With γ < 1 a star whose peak pixel would be *x* times white
    is drawn *x*^γ times white instead (colour kept): its glow still grows on approach,
    but slowly (0.5: 100 times over white, 0.3: 16 times, for a star 10⁴ times over).
    Stars below white are unchanged, and the limit follows the exposure, so it works
    with auto exposure;
  * `star_psf` off: stars as round dots, exactly as in the instant proxy view (same brightness,
    colour, size and opacity, drawn over the gas; sizes relative to the frame width, so the
    proxy, the preview and the movie match);
  * `auto_exposure`: the exposure follows the brightest stars in view (see
    [Star exposure](#star-exposure)); the key exposure is added to it.
* cores (other sinks): orange discs of their physical size, the accretion radius stored in the
  dump (4000 au here). `core_radius` (code length units, 0 / `null` = physical) overrides it.
* **sink modes** (`sinks`, the *sinks* menu of both panels, which then show only the
  controls of that mode: star PSF, spikes and their angle, glow, auto exposure and star
  exposure with stars; core or marker radius with discs): how sink particles are drawn.
  * `markers` (default): every sink a disc of its accretion radius, at least `marker_size`
    px (on a 1080 px frame) so tiny ones stay visible, in `marker_color`;
  * `cluster`: the stars and cores above: sinks with an accretion radius below
    `star_max_racc_pc` (default 0.01 pc) are stars, the others cores. Path files from before
    the sink modes open in this mode, so they render as before;
  * `stars`: every sink is a star (photometry from its mass).

  The checkbox of the *Sinks* section (`show_sinks`) draws them or not (not drawn: still
  selectable and followable); the old mode `hidden` loads as that checkbox unticked.
* overlays (`overlays`), the marks written over the picture, in the renders and the instant
  views; the *Overlays* section has a checkbox and the options of each: `show`, `size` (px on a
  1080 px tall frame, scaled with the output height), `anchor` (`"top left"`, `"top"`, ...,
  `"bottom right"`), `orientation` (`"horizontal"`, or `"vertical"`: the texts read upwards;
  default horizontal, but for the colorbars) and `opacity`:
  * `time`: the simulation time (default: shown, 36 px, bottom right);
  * `watermark`: who made the picture: a `text`, then a © (default: shown, 24 px, above the
    time, opacity 0.7). New paths and views are signed with the last watermark entered, else
    the name of git's user (`git config user.name`), else the name of the OS account. It is
    saved in the path file, so a movie keeps its author's name wherever it is rendered (and so
    does the file: clear the text before sharing one that should not carry it). Empty: no
    watermark. Paths from before the watermark have none until it is ticked;
  * `scale_bar`: a round length in the display unit (default: off, bottom left). In
    perspective a length on screen is only exact at one depth: the bar is right on the
    plane through the camera's target; in an orthographic view and on a slice, everywhere;
  * `colorbar`: the colour range of each layer drawn, with what it shows and its display unit
    (default: off, right), following the keys' ranges and colormap fades. Vertical
    by default, several bars side by side; horizontal, they are under each other.

  Marks at the same place are stacked. They are white with a thin dark outline, readable over
  bright gas.

  The options `time_label` and `label_size` of older path files are read as the `time` overlay's.

### Rendering without shamrock

`--engine auto|shamrock|native` (editor and `render`, default `auto`): `auto` uses
shamrock when its python module imports (and it can render the dumps' kind of data),
plouf's native renderer otherwise. The panel of the view mode and the HUD say which one
renders.

The native SPH renderer (`scenes/native/sph.py`) reads the gas with the fast reader and
splats each particle's M4 kernel integrated along the line of sight of each pixel, as
splash does, with the exact perspective (the distance from the particle to each pixel's
ray). Kernels wider than a few pixels are drawn on coarser grids and upsampled, so the
cost per particle is bounded. Its images match shamrock's to ~1% (median 0.001 dex on a
2M particle dump, from outside and from inside the cloud; `tests/test_shamrock.py`). The
star extinction integrates the same kernels between the camera and each star. It runs on
the CPU, compiled with numba on all the cores: ~1.3 s for 2.5M particles at 1080p (16
cores), less than 0.1 s for a few 100k particles. Lower the view mode's *render size* or
the editor's *preview width* for snappier previews of big dumps. Only Phantom dumps are
rendered through shamrock; the native renderer renders any format with a fast reader.

The native AMR renderer (`scenes/native/amr.py`) takes each leaf cell as a uniform cube, as the simulation does: a pixel
gets the sum of density × length of its ray in each cell, exactly, in perspective too. Cells less than 8 pixels
wide are averaged over the pixels (many rays per pixel), so small dense ones neither flicker nor vanish between two
rays. A slice shows the cell at each pixel. Nothing is smoothed: zoomed in, the cells look like the cubes they are. About
1 to 2 s for 2 to 3M cells at 1080p (12 threads).

The other heavy loops (proxy splat, star PSF and stamps, colour mapping and compositing)
are numba kernels too (`src/plouf/kernels/`), for any engine.

### Star exposure

The star brightness on screen is set by an exposure in dex (a factor 10 per unit): the
star fluxes are multiplied by 10^exposure before the asinh stretch, which is linear for
faint pixels, logarithmic for bright ones and white at `I_WHITE` (`render/stars.py`).

* **Manual** (default): the `exposure` of the keys, interpolated along the path like the
  other per-key values.
* **Auto** (`auto_exposure`): an automatic exposure is added to the key one, so the key
  exposure becomes a correction (+1: ten times brighter than automatic). At time *t*:
  1. for 11 times spread over [*t* − 0.5 s, *t* + 0.5 s] of the path (clipped to the movie),
     take the camera of that time and the stars of its dump;
  2. keep the stars whose centre is in the frame, in front of the camera;
  3. compute the peak pixel intensity of each one (flux at its distance × the PSF core
     peak, grey average of R, G, B);
  4. choose the exposure that puts the **10th brightest** at half the white intensity,
     just below white after the stretch (with fewer than 10 stars in view, the faintest
     one). So a few very bright stars saturate and the bulk of the field stays visible;
  5. average those exposures with Gaussian weights (σ = a quarter of the window), skipping
     times with no star in view, and clamp to ±3 dex (0 when there is no star at all).

  The result depends on the path time only, so frames can be rendered in any order or in
  parallel and give the same exposure (and both stereo eyes share it). The averaging
  smooths the changes over about a second, like an eye adapting, not instantly.

  Limits of this first version: the gas extinction is ignored when choosing the exposure
  (a star hidden in a dense core still counts as bright), `psf_scale` is not taken into
  account, stars just outside the frame do not count even if their glow does, and when
  the stars leave the view the automatic part jumps back to 0 (smoothed over the window).

### Stereo (flat screen)

`./plouf render path.json --stereo [angle]`, or the *stereo pair* box of the render
dialog, renders each frame of the path twice: path frame *i* becomes file `2i` (left eye)
and `2i+1` (right eye), at the same size as a mono frame. `--frames` still counts path
frames; `--skip-existing` skips the eyes already on disk; `--mp4` is not available in
stereo. Nothing changes in the path file: any mono path can be rendered in stereo.

The two eyes are derived from the path's camera at render time:

* seen from the camera target they are `angle` degrees apart (default 4°, ±2° per eye),
  side by side along the camera's right vector, so the eye separation scales with the
  distance to the target and the depth effect stays the same through a dolly;
* they look **parallel** to the mono camera (no toe-in, which would add vertical
  offsets between the eyes towards the corners), and each image is shifted sideways
  (an off-axis view, rendered a few % wider and cropped) so that the **target is at the
  centre of both images**: it sits on the screen plane, what is behind it appears behind
  the screen, what is in front comes out;
* the star exposure (auto exposure included) is the mono camera's, the same for both eyes,
  and the time label is at the same place in both.

The eyes of an orthographic key are turned by ±`angle`/2 around the target instead (moving
sideways shows no depth with parallel lines of sight), without shift.

On a large screen keep the angle moderate: gas far behind the target is up to about
`angle / horizontal fov` of the image width apart between the eyes. VR stereo
(fixed eye separation, headset projection) is a different mode, not done yet.

## Layout

```
plouf                   launcher (view mode / movie editor, `render`, `test`)
examples/orbit.json     a 360° orbit path (open it with your dumps: ./plouf dumps... --path examples/orbit.json)
src/plouf/
  constants.py          units, star / core threshold
  path/                 camera.py (camera maths, projection), campath.py (keys, interpolation, following, files),
                        track/ (what a camera follows: sinks.py, particle.py, group.py)
  data/                 model.py (dumps as layers), readers/ (one module per simulation code), previews/ (what the
                        instant views draw, per layer kind), proxycache.py
  kernels/              numba kernels: sph.py (SPH stamps), splat.py (proxy), image.py (colours), stars.py (PSF)
  scenes/               a dump rendered as columns: shamrock/ (through shamrock), native/ (plouf's own renderers)
  render/               compose.py (gas, cores), overlays.py (time, watermark, scale bar, colorbars), figure.py (scientific figures), legend.py, colormaps.py, stars.py (star layer), proxy.py (instant views),
                        frame.py (full frame), server.py (the editor's render process)
  gui/                  app.py (main window, modes), viewmode (view mode), worldview, viewfinder, timeline, inspectors,
                        workers, keymaps, qtutil
  render_movie.py       batch renderer (./plouf render)
tests/                  pytest suite, with writers of small synthetic Phantom and RAMSES dumps
```

## Tests

```bash
./plouf test                                 # everything that needs neither shamrock nor a dump (native renderer included)
PLOUF_TEST_DUMP=../esc_00500 ./plouf test    # + the shamrock tests on a real dump
./plouf test -m "not gui"                    # without the (offscreen) editor tests
```

The tests run on small synthetic dumps (`tests/phantom.py`, `tests/ramses.py`): camera maths, the serial
interpolation (adding / editing a key only changes the path next to it, holds, ease,
no overshoot), following sinks, the dump reader, sink tracks, the proxy sample and cache,
the star photometry / PSF / stretch / auto exposure, compositing, the numba kernels, the
native renderer (against the exact kernel integrals, and in the render process), and the editor in both
modes (offscreen, with a stub of the render process). `pytest` is the only extra
dependency. With `PLOUF_TEST_DUMP` and shamrock, the native renderer is also compared to
shamrock on that dump.

## License

plouf is licensed under the CeCILL Free Software License Agreement v2.1, like shamrock:
see [LICENSE](LICENSE) (French version) or [LICENSE.en](LICENSE.en) (English version).

SPDX-License-Identifier: CECILL-2.1

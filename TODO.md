# plouf — to do

* **Documentation**: a proper user and developer documentation beyond the README (editor
  workflow, path file format, rendering pipeline, star photometry and PSF, auto exposure
  strategy, stereo, following sinks, how to extend), with figures and examples.
* **Scientific plot export**: an export of the current view (and of movie frames) as a
  figure: axes in the display units (data/units.py), axis labels, title, colorbar(s) per
  layer drawn with the layer's quantity label and range, as a matplotlib figure (PNG,
  PDF, SVG). Real render path only (invariant 15).
* **Watermark**: an option of the look to mark the pictures and movies with their author
  or ownership (text or image, position, size relative to the frame height like the time
  label, opacity), drawn by `compose` in renders, exports and `plouf render`.
* **Overlays on the picture** (not the scientific export): a scale bar (a round length in
  the display units, following the camera distance and fov; on a slice, the plane's
  scale), a colorbar per drawn layer (quantity, unit, range, the colormap fade between
  keys), each toggled in the look, in renders and in the instant views alike.
* **AMR, first implementation with a RAMSES output**: a `data/readers/ramses.py` reader
  (`Dump.units` from the info file: `unit_l`, `unit_d`, `unit_t`; layers: the gas cells
  with kind `amr`, the particles, the sinks), `scenes/native/amr.py` with its column and
  slice kernels in `kernels/amr.py`, a brute-force column test like `test_native_sph.py`;
  then a preview for the instant views (cells as points with a size, or coarse levels).
  See "Adding a data paradigm" in CLAUDE.md.
* **Movie editor UI**: reorganise the panels, now less readable with the layers,
  quantities, slices and units (grouping, collapsible boxes, what is per key vs the
  movie's look made clearer).
* **Intermittent test failure**: one full `./plouf test` run (2026-12-19, during the units
  work) had a single failure that did not come back in 9 runs after (3 full, 6 of
  `test_gui.py`); which test is unknown. Probably a timing race in a GUI test (proxy
  worker, settle timer, sample arrival). When it shows again, note the test and its output.

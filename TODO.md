# plouf — to do

* **Documentation**: a proper user and developer documentation beyond the README (editor
  workflow, path file format, rendering pipeline, star photometry and PSF, auto exposure
  strategy, stereo, following sinks, how to extend), with figures and examples.
* **Orthographic camera**: a projection option of the camera, per key, switched at keys like
  slices: parallel rays (the limit fov → 0 with the frame height at the target, 2 D tan(fov/2),
  kept), the whole column along each ray; the native renderer draws it (as slices); stars at
  the camera-target distance for their brightness. Tests: brute-force columns, and a tiny fov
  from far away converging to it.
* **Overlays on the picture** (render/overlays.py): a scale bar (a round length in the display
  units; at the plane through the target in perspective, exact in orthographic and on slices),
  a colorbar per drawn layer (quantity, unit, range, the colormap fade between keys); off by
  default.
* **Watermark**: an overlay, on by default (not in older path files): a text or an image,
  ending with ©. Default text: the last one entered, else `git config user.name`, else the OS
  account's name; saved in the path file when it is created. Empty or a missing image: no
  watermark, never a stop. Not on scientific figures.
* **Scientific plot export** (view mode, orthographic only): an adjustable window on the view
  (options: square, centred), rendered at full resolution in a matplotlib figure (PNG, PDF,
  SVG): automatic axes in the display units (x, y, z, or their exact combination), colorbars on
  the side, optional title, time on the picture with its opacity, font size, white or dark.
  Real render path only (invariant 15).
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

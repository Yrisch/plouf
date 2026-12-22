# plouf — to do

* **Documentation**: a proper user and developer documentation beyond the README (editor
  workflow, path file format, rendering pipeline, star photometry and PSF, auto exposure
  strategy, stereo, following sinks, how to extend), with figures and examples.
* **AMR** (RAMSES outputs are read, `data/readers/ramses.py`): draw the gas cells, `scenes/native/amr.py`
  with its column and slice kernels in `kernels/amr.py` and a brute-force column test like
  `test_native_sph.py`, then `"amr"` in `data/model.py MATTER`; a preview for the instant views (cells
  merged where little mass is lost). Later: RAMSES's sinks.
* **Intermittent test failure**: one full `./plouf test` run (2026-12-19) had a single failure, which
  test is unknown. One such race was found and fixed since (2026-12-22, `test_layer_panels`: a sample
  arriving sooner than the test thought), probably that one. If another shows, note the test and its output.

# plouf — to do

* **Documentation**: a proper user and developer documentation beyond the README (editor
  workflow, path file format, rendering pipeline, star photometry and PSF, auto exposure
  strategy, stereo, following sinks, how to extend), with figures and examples.
* **AMR** (`scenes/native/amr.py`): a preview for the instant views (cells merged where little mass is lost),
  with the samples of the other layers, which are not read without one. Later: RAMSES's sinks.
* **Intermittent test failure**: one full `./plouf test` run (2026-12-19) had a single failure, which
  test is unknown. One such race was found and fixed since (2026-12-22, `test_layer_panels`: a sample
  arriving sooner than the test thought), probably that one. If another shows, note the test and its output.

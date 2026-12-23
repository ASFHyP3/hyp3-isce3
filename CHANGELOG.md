# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [PEP 440](https://www.python.org/dev/peps/pep-0440/)
and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0]

### Added
- `++process focus_l0b` takes `--gpu false` to focus on the CPU, for machines without a GPU. The default is still the GPU.
- End-to-end tests in `tests/test_end_to_end.py`, skipped by default. The known examples run on pull requests: the README Erta Ale GUNW from ASF when the GUNW code changes, and a focus of a small Cerro Prieto box on the CPU when `src/hyp3_isce3/focus/` changes (`pytest -m asf`). A random recent RSLC pair and a random recent L0B run weekly (`-m weekly`). The Erta Ale pair from inputs stored in S3, compared with a saved product, runs in the monthly `Update pixi lock` workflow (`-m stored`).
- `--runconfig-overrides KEY=VALUE ...` changes settings of the production runconfig a run is built from. Only listed settings are accepted, starting with `processing.rubbersheet.polyfitting.enabled`, which switches between rubbersheeting with the dense offsets (`false`) and the polynomial fit (`true`). Without it a run follows the production runconfig as before.
- A monthly `Update pixi lock` GitHub workflow re-solves `pixi.lock` to the newest versions `pyproject.toml` allows, runs the stored end-to-end GUNW test on them, and opens a pull request that lists what changed and says whether the test passed. isce3 stays at its pin.
- A weekly `Update isce3` GitHub workflow opens a pull request when conda-forge has a newer isce3 release built for every supported platform and Python version.
- Before cropping or processing, both RSLCs are checked for the polarizations the runconfig processes, including any the ionosphere correction lists for itself. A pair may now differ in polarization mode (e.g. a dual-pol production RSLC with an HH-only refocus) as long as both hold every processed polarization.

### Changed
- `++process focus_l0b` no longer downloads L0Bs. A whole-frame focus now streams a skeleton of each L0B and only the pulses the frame's output grid needs, as `--subset` already did; on a track 120 frame that was 5.8% of a 186 GB L0B's pulses. Every focus therefore runs with the check that isce3 reads only streamed pulses. `focus.inputs.get_l0b` is removed.
- `++process focus_l0b` focuses frames that span two or three L0Bs, as where the radar mode switches inside a frame, with or without a production runconfig and with `--subset`. Without a production runconfig, the frame's time span comes from its polygon and every L0B segment of the pass that covers it is used; a missing segment, or a named L0B outside the frame, is an error. `--subset` streams a skeleton of each L0B and matches production's tone-rank RFI blocks, which the focus counts per L0B.
- The streamed AOI focus module `hyp3_isce3.focus.subset` now holds only the AOI output grid. The rest is split by step: `focus.stream` (skeletons and pulse streaming), `focus.pulses` (the raw pulses an output grid needs), `focus.rfi` (matching production's RFI blocks) and `focus.isce3_patches` (the overrides of isce3's focus: the polarization choice and the checked pulse read). The L0B lookups `find_l0b` and `find_newest_l0b_reissue` are in `hyp3_isce3.search`. Everything read from a production RSLC's runconfig is in `focus.production` (finding the runconfig, the ancillary files it names, the L0Bs it lists), and `focus.inputs` is gone. Everything used only when a frame has no production RSLC is in `focus.fallback`: the fallback runconfig template, the newest ancillary files, the frame polygon's time span and the search for the pass's L0B segments.
- `++process focus_l0b` cuts a production runconfig's output times to the pulses of the L0Bs it downloads, as it already did without a production runconfig. A frame that starts before or ends after those pulses gives a shorter RSLC and a warning.
- `++process focus_l0b` given a reissued L0B (e.g. `_002`) finds the production runconfig made from its earlier version, instead of falling back to the whole-L0B template. JPL reissues L0Bs without refocusing the RSLCs made from them: the 019_A_021 2026-09-07 RSLC was focused from a 156S `_001` with corrupt pulse records and is mostly empty, while its `_002` is clean. The named L0B is focused at the version given; the frame's other L0Bs are focused at their newest reissue and logged when that is not the one production used.
- `hyp3_isce3` is now an editable dependency of every pixi environment, so `pixi install` gives a working environment. The `install-editable` and `install-editable-gpu` tasks are gone, and the `tests` and `mypy` tasks no longer reinstall anything first.
- snaphu comes from conda-forge on linux-64, osx-64 and osx-arm64 instead of being compiled with pip on every test run. conda-forge has no linux-aarch64 build, so the `install-snaphu` task and the compilers remain for that platform only.
- The Docker image is built from a new `production` pixi environment, which leaves out the test, lint and IDE packages. The CPU entrypoint selects that environment with `pixi run -e production`.
- The Docker image and the `default` pixi environment run Python 3.12, like the gpu image, instead of 3.14. They are solved together with the `py312` test environment.
- The gpu environment's CUDA requirement is declared on a `linux-64-cuda-12` platform entry; pixi's `[system-requirements]` table is deprecated.
- The CI job that reads the version installs a small `version` pixi environment instead of the whole default one.
- `schemas/gunw_fallback.yaml` is replaced by fallback runconfigs named `gunw_{bandwidth}MHz_{target}.yaml`, one for each frequency A bandwidth (20, 40, 77 MHz) and science target (`solid_earth`, `mountain_glacier`, `ice_sheet`) that production pairs up. Each is a production runconfig of release P05036 with its output grid blanked. `gunw_77MHz_ice_sheet_veryfast.yaml` is included for reference and is never picked automatically.
- When a frame has no production GUNW of the pair's bandwidth, the fallback's target comes from a production GUNW of another bandwidth on the frame. With none, it is `ice_sheet` if the frame's production RSLCs of that bandwidth are HH only at 40 or 77 MHz, and `solid_earth` otherwise.
- `schemas/gunw_05MHz_solid_earth.yaml` is our own: production makes no GUNW from a 5 MHz frequency A. It is the 40 MHz runconfig with range looks scaled to 5 MHz and the ionosphere correction off.
- `schemas/focus_fallback.yaml` is now a production RSLC runconfig of release P05036. It no longer sets the caltone frequency; isce3 reads it from the L0B.
- A GUNW from a 5 MHz frequency A is named with mode `0500` (as `4000` for 40 MHz). isce3 has no mode code for 5 MHz and wrote `nan` there.
- isce3 is installed from conda-forge (pinned to 0.25.23) instead of being built from source at a pinned commit (0.25.17 plus a version bump), which removes the compile from the Docker build and from `pixi install`, along with the packages only that compile needed (eigen, gtest, fftw, pybind11, pkgconfig). Products follow isce3 0.25.23: product specification 1.6.0, per-polarization `validDataMask` layers, and updated mask values.
- With `--subset`, the reference and secondary scenes are staged in parallel processes, the RSLC crops start as soon as the skeletons, DEM and runconfig exist, and the crops hold only the polarizations the runconfig processes.
- `process.py` is split into smaller modules. The GUNW workflow is now in `hyp3_isce3.gunw`, next to `hyp3_isce3.focus`, and the code they share is in `inputs.py`, `grid.py` and `names.py`. Functions that download an input are named `get_*`. `schemas/rslc_fallback.yaml` is now `schemas/focus_fallback.yaml`.
- Exact-name CMR lookups (`find_rslc`, `find_l0b`, ancillary files named by the runconfig) search by `granule_ur`, so they no longer carry the wildcard pattern option.
- The orbit search asks CMR for the orbit files covering the scene's time window and picks the best type (POE, MOE, NOE, FOE) from their names, instead of one wildcard name search per type.

### Fixed
- Streaming a second L0B could hang: a garbage collection on fsspec's network thread that frees an h5py object waits on h5py's lock, which the reading thread holds (h5py/h5py#2019). Garbage collection is now paused while a remote L0B is open.
- A `--subset` without exactly four numbers now gives a usage error instead of a traceback.
- Production runconfigs written by isce3 0.25.16 give the unwrap `mask_type` as a single value; it is wrapped in a list, as the pinned isce3's schema requires.
- A GUNW pair whose frequency A has no HH layer (e.g. `SVSH` or `DVDV` acquisitions) no longer fails with "Requested polarization HH not found" ([#46](https://github.com/ASFHyP3/hyp3-isce3/issues/46)). The runconfig template's frequency A polarization list, which is another pair's, is replaced by every frequency A polarization both RSLCs hold. A dual-pol pair therefore now yields a GUNW with both polarizations (e.g. HH and HV) where it gave HH only. A pair with no frequency A polarization in common is rejected before any cropping.
- `process.download_yaml(keyword)` is now `gunw.runconfig.get_gunw_template(frame, bandwidth_mhz)` and returns the runconfig instead of a file path.
- NISAR product searches now cover the provisional, beta and final collections and put the newest release first, so the GUNW and focus runconfig templates come from it. The ranking is adapted from [hyp3-nisar-cv](https://github.com/ASFHyP3/hyp3-nisar-cv) by @asjohnston-asf and @sb85.
- A 40 or 20 MHz pair where either RSLC has no frequency B now runs with the ionosphere correction off, with a warning, instead of failing in isce3 after the downloads.
- `focus_l0b` no longer crashes at startup in the GPU image, which lacks packages only the GUNW workflow needs. A new CI job checks this.
- The runconfig template is now chosen by frame and frequency A bandwidth. A frame can hold production GUNWs of several bandwidths, and the first one found was used whatever its mode, giving e.g. a 20 MHz pair the 40 MHz multilook looks.

## [0.5.0]

### Added
- `focus_l0b --subset LON_MIN LAT_MIN LON_MAX LAT_MAX` focuses only that bounding box, streaming just the pulses it needs instead of downloading the L0B (new `hyp3_isce3.focus.subset` module). The AOI is mapped onto the focus output grid with the GUNW crop's corner solve and snapped onto production's multilook lattice; the pulse window comes from isce3's own block planning, widened so the tone-rank RFI blocks tile the same pulses as the production run. The pulses are streamed into a skeleton of the full L0B (every other dataset whole), which is focused as the L0B, so whole-file quantities such as the raw grid and RX channel imbalance are the full file's. With tone-rank RFI mitigation, a quad-pol L0B needs `--polarizations` with a single transmit (e.g. `HH HV`), since each transmit has its own RFI blocks.

### Changed
- `--subset` parsing is shared by the GUNW and focus entry points (`hyp3_isce3.cli`).

## [0.4.0]

### Added
- Focusing a NISAR L0B to an RSLC on a GPU: `++process focus_l0b <L0B granule> --frame <frame>` (new `hyp3_isce3.focus` package). The runconfig is built from the production RSLC's own runconfig for that L0B and frame when one exists, with the same named ancillary files; otherwise `schemas/rslc_fallback.yaml` is filled from the track-frame database and the newest orbit, pointing, and calibration files, and the output is cut to the frame's zero-Doppler span.
- `focus_l0b --polarizations HH` focuses only the named polarizations (in every frequency the L0B carries), for RSLCs that only feed a GUNW; the product's polarization code and mixed-mode flag follow the focused channels.
- `Dockerfile.gpu` and a `gpu` pixi environment with conda-forge's CUDA build of isce3 for the focus workflow.
- `python -m hyp3_isce3` now dispatches on `++process` (`gunw`, the default, or `focus_l0b`), passing the remaining arguments to that workflow's parser.
- `schemas/gunw_fallback.yaml`, a production GUNW runconfig (40+5 MHz parameter set) with its frame-specific output grid blanked. It is used when no production GUNW exists on the requested frame; the output projection is then the scene's UTM zone and isce3 sizes the grid from the RSLC.

### Changed
- `--subset` products set the GUNW name's coverage field to `P` (partial frame), matching `identification/isFullFrame`.
- The isce3 runconfig is now built from the production GUNW runconfig itself, replacing values only where our run differs (input/ancillary paths, output locations, ASF on-demand identity, subset grid). Products now carry production's composite release ID, product versions, and DOIs, and a granule ID for the actual pair (previously a stale example identity, e.g. `009_044_D_059_010`, `X05010`, BETA DOIs).
- Output products are named by the granule ID isce3 writes into the GUNW, following the NISAR GUNW filename convention (e.g. `..._005_019_A_011_006_4000_SH_..._P05023_N_F_A_001`).
- Each pair is processed in its own `./<product_id>/` working directory; `process_isce3` returns the absolute path of the zip inside it.
- NISAR RSLC and GUNW lookups search the PROVISIONAL, BETA, and operational collections through one shared `hyp3_isce3.search` module; full RSLC downloads now use earthaccess like streaming.
- Cropped RSLCs are named as their granule (`<scene>.h5`), so the GUNW's input granule metadata lists the true RSLC names.
- `aoi_to_radar_window` and `crop_streamed` now require `az_looks` and `rg_looks` as keyword arguments (`rg_looks_b` stays optional).

### Fixed
- `mosaic_tiles` (the DEM and water mask download) mosaics only the EPSG:4326 NISAR tiles. Near the poles the search also returns polar-stereographic (EPSG:3413/3031) copies of the same DEM, which `gdalbuildvrt` cannot mix, leaving a polar mosaic of the wrong extent (a 177 GB warp for an Iceland AOI).
- The GUNW product ID relabels only the producer field (`J` -> `A`), not every `J` in the trailing fields.
- The reference/secondary pair is ordered by parsed acquisition time inside `process_isce3`.

### Removed
- `schemas/insar.yaml` (the runconfig header template).

## [0.3.1]

### Changed
- With `--subset`, the ECMWF troposphere weather models are now streamed and cropped to the AOI plus a 1-degree buffer (new `hyp3_isce3.crop_tropo` module) instead of downloading each ~2 GB global file. The cropped file is ~0.5 MB and gives identical RAiDER delays.

### Fixed
- `--subset` crops now derive the frequencyB range window from frequencyA's so both bands start at the same slant range. isce3's split-band ionosphere step decimates frequencyA offsets onto frequencyB, so independently windowed bands misregistered frequencyB by over a resolution cell, decorrelating it and leaving the ionosphere filter mask (bit 24 of the GUNW `mask` layer) speckled.
- `--subset` crops now snap their origin to both the crossmul and phase_unwrap looks (and frequencyB to its own unwrap looks), so every multilook grid lines up with a full-frame run.
- `--subset` crops now crop `inputDataExceptionMask` with the image window and set `identification/isFullFrame` to `False`.
- Corrected copy-pasted or outdated docstrings in `process.py` and `__main__.py`.
- Updated ISCE3 version and included provisional collection for GUNWs.

## [0.3.0]

> [!IMPORTANT]
> This release includes a major change to the hyp3-isce3 development environment! hyp3-isce3 now uses [pixi](https://pixi.sh/) to manage development environments.

### Added
- Added a `--subset LON_MIN LAT_MIN LON_MAX LAT_MAX` option that streams cropped input RSLCs to a WGS84 bounding box before processing, so the InSAR workflow runs on a small radar-coordinate patch (minutes instead of hours for a full frame) and the GUNW output is bounded to that area of interest.
- Added the `hyp3_isce3.crop_rslc` module, which maps the AOI into each RSLC's radar grid with isce3 `geo2rdr` and writes a cropped RSLC. The cropped product's identification times, `boundingPolygon`, geolocation grid, and `processingInformation` metadata cubes are kept consistent with the crop so the resulting GUNW metadata reflects the AOI.
- Added authentication function.

### Changed
- Changed `reference` and `secondary` parameters for `granules`.
- hyp3-isce3 now uses [pixi](https://pixi.sh/) to manage development environments instead of conda/mamba. For more info, see [#23](https://github.com/ASFHyP3/hyp3-isce3/pull/23).
  - Environments, their dependencies, etc. are now all configured in the `tool.pixi` sections of the `pyproject.toml`
  - Pixi now writes a `pixi.lock` file.
  - The Dockerfile uses the pixi base image and `entrypoint.sh` has been updated to use the pixi environment accordingly.
- hyp3-isce3 docker images are now multiarch, supporting linux-amd64 and linux-arm64. For more info, see [#23](https://github.com/ASFHyP3/hyp3-isce3/pull/23). 
- CI/CD pipelines that required an `environment.yml` have been reimplemented to use pixi, including `build.yml`, `static-analysis.yml` and `test.yml`.

### Removed
- Environment/requirements files used by conda/mamba, such as `environment.yml` and `requirements-*.txt`, in favor of pixi config and lock files.

## [0.2.0]

### Added
- Added ionospheric and tropospheric corrections.
- Added initial workflow to get a GUNW from a pair of NISAR images. The parameters `--reference` and `secondary` refer to the scene names of the RSLCs.

## [0.1.0]

### Added
- hyp3-isce3 plugin created with the [HyP3 Cookiecutter](https://github.com/ASFHyP3/hyp3-cookiecutter)

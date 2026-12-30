"""Tests for cutting the focus output grid to an AOI (hyp3_isce3.focus.subset)."""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import isce3
import pytest

from hyp3_isce3.focus import pulses, subset


def test_snap_to_full_frame_rounds_outward_onto_block_multiples():
    epoch = isce3.core.DateTime('2025-11-04T00:00:00')
    grid = isce3.product.RadarGridParameters(100.0, 0.24, 1520.0, 900000.0, 3.0, 'left', 3040, 1000, epoch)
    t_lo, t_hi = 100.0 + 100 / 1520, 100.0 + 2000 / 1520  # lines 100 and 2000
    r_lo, r_hi = 900000.0 + 600 * 3.0, 900000.0 + 1500 * 3.0  # samples 600 and 1500 (past the grid's 1000)
    out = subset.snap_to_full_frame(t_lo, t_hi, r_lo, r_hi, grid, az_block=48, rg_block=520)
    start = datetime(2025, 11, 4, tzinfo=UTC)
    # lines 96 and 2016, samples 520 and 1000 (clipped to the grid)
    assert abs((out['start_time'] - start).total_seconds() - (100.0 + 96 / 1520)) < 1e-6
    assert abs((out['end_time'] - start).total_seconds() - (100.0 + 2016 / 1520)) < 1e-6
    assert out['start_range'] == 900000.0 + 520 * 3.0
    assert out['end_range'] == 900000.0 + 1000 * 3.0


def test_snap_to_full_frame_with_exact_block_lands_on_whole_microseconds():
    grid = isce3.product.RadarGridParameters(
        7.0, 0.24, 1520.0, 900000.0, 3.0, 'left', 100000, 1000, isce3.core.DateTime('2025-11-04T00:00:00')
    )
    block = 48 * 19
    for line in (100, 5000, 77777):
        out = subset.snap_to_full_frame(
            7.0 + line / 1520, 7.0 + (line + 1) / 1520, 900000.0, 900300.0, grid, block, 520
        )
        seconds = (out['start_time'] - datetime(2025, 11, 4, tzinfo=UTC)).total_seconds()
        start_line = (seconds - 7.0) * 1520
        assert abs(start_line - round(start_line)) < 1e-9  # exactly on the full-frame line lattice
        assert round(start_line) % block == 0


def test_snap_to_full_frame_outside_the_frame_raises():
    grid = isce3.product.RadarGridParameters(
        100.0, 0.24, 1520.0, 900000.0, 3.0, 'left', 3040, 1000, isce3.core.DateTime('2025-11-04T00:00:00')
    )
    with pytest.raises(ValueError, match='overlap'):
        subset.snap_to_full_frame(200.0, 201.0, 900000.0, 900300.0, grid, 48, 520)


def gunw_runconfig(crossmul, unwrap):
    """A GUNW runconfig holding only the crossmul and phase_unwrap looks (range, azimuth)."""
    looks = {
        'crossmul': {'range_looks': crossmul[0], 'azimuth_looks': crossmul[1]},
        'phase_unwrap': {'range_looks': unwrap[0], 'azimuth_looks': unwrap[1]},
    }
    return {'runconfig': {'groups': {'processing': looks}}}


@pytest.mark.parametrize(
    ('crossmul', 'unwrap', 'rskip_b', 'rg_block'),
    [
        ((5, 6), (13, 16), 8, 520),  # 40+5 MHz (gunw_40MHz_solid_earth.yaml): lcm(65, 13 * 8)
        ((3, 6), (7, 16), 4, 84),  # 20+5 MHz production: lcm(21, 7 * 4)
    ],
)
def test_output_grid_for_subset_snaps_to_the_given_gunw_looks(monkeypatch, crossmul, unwrap, rskip_b, rg_block):
    grid = isce3.product.RadarGridParameters(
        100.0, 0.24, 1520.0, 900000.0, 3.0, 'left', 100000, 20000, isce3.core.DateTime('2025-11-04T00:00:00')
    )
    geometry = cast(
        pulses.FocusGeometry, SimpleNamespace(grid=grid, orbit=None, range_spacings={'A': 3.0, 'B': 3.0 * rskip_b})
    )
    cfg = SimpleNamespace(dynamic_ancillary_file_group=SimpleNamespace(dem_file='dem.tif'))
    # AOI corners at lines 30000-31000 and samples 5003-6001 of the full-frame grid.
    monkeypatch.setattr(
        subset,
        'solve_aoi_corners',
        lambda orbit, grid, aoi, dem: (
            [100.0 + 30000 / 1520, 100.0 + 31000 / 1520],
            [900000.0 + 5003 * 3.0, 900000.0 + 6001 * 3.0],
        ),
    )
    out = subset.output_grid_for_subset(cfg, [0, 0, 1, 1], geometry, gunw_runconfig(crossmul, unwrap))
    start_sample = (out['start_range'] - grid.starting_range) / grid.range_pixel_spacing
    assert start_sample == round(start_sample) and round(start_sample) % rg_block == 0
    assert round(start_sample) > 5003 - subset.MARGIN_SAMPLES - rg_block  # the nearest block corner, not further


def gunw_runconfig_with_ionosphere(method='main_diff_ms_band', enabled=True):
    """The 40 MHz solid earth looks, dense offset sizes and ionosphere method."""
    runconfig = gunw_runconfig((5, 6), (13, 16))
    runconfig['runconfig']['groups']['processing'].update(
        dense_offsets={'window_range': 64, 'half_search_range': 32, 'skip_range': 75},
        ionosphere_phase_correction={'enabled': enabled, 'spectral_diversity': method},
    )
    return runconfig


def test_check_gunw_width():
    # One offset column needs 64 + 2 * 32 + 75 = 203 samples.
    subset.check_gunw_width(203, gunw_runconfig_with_ionosphere())
    with pytest.raises(ValueError, match='164 frequency B samples .* needs 203'):
        subset.check_gunw_width(164, gunw_runconfig_with_ionosphere())
    # Without a frequency B method there is nothing to match.
    subset.check_gunw_width(164, gunw_runconfig_with_ionosphere(enabled=False))
    subset.check_gunw_width(164, gunw_runconfig_with_ionosphere(method='main_diff_low_high_subband'))


def test_output_grid_for_subset_checks_the_gunw_crop_width(monkeypatch):
    # 40+5 MHz: AOI samples 5232-5477 of the full-frame grid. The 512 margins and the 520-sample blocks give a
    # crop of samples 4680-5989, which is 1309 frequency A and 164 frequency B samples.
    grid = isce3.product.RadarGridParameters(
        100.0, 0.24, 1520.0, 900000.0, 3.0, 'left', 100000, 20000, isce3.core.DateTime('2025-11-04T00:00:00')
    )
    geometry = cast(pulses.FocusGeometry, SimpleNamespace(grid=grid, orbit=None, range_spacings={'A': 3.0, 'B': 24.0}))
    cfg = SimpleNamespace(dynamic_ancillary_file_group=SimpleNamespace(dem_file='dem.tif'))
    slant_ranges = [900000.0 + 5232 * 3.0, 900000.0 + 5477 * 3.0]
    monkeypatch.setattr(subset, 'solve_aoi_corners', lambda *args: ([110.0, 111.0], slant_ranges))
    runconfig = gunw_runconfig_with_ionosphere()
    # The same AOI is fine for a focus that is not for a GUNW.
    subset.output_grid_for_subset(cfg, [0, 0, 1, 1], geometry, runconfig)
    with pytest.raises(ValueError, match='164 frequency B samples'):
        subset.output_grid_for_subset(cfg, [0, 0, 1, 1], geometry, runconfig, for_gunw=True)

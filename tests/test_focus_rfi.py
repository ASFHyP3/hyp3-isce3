"""Tests for matching production's tone-rank RFI blocks (hyp3_isce3.focus.rfi)."""

from bisect import bisect_left, bisect_right
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from isce3.noise.noise_power_est_func import cpi_slice_gen

from hyp3_isce3.focus import pulses, rfi


def blocks(start, stop, n=5000):
    """Production RFI blocks of 512 pulses over [start, stop) of 1 kHz pulses."""
    return rfi.RfiBlocks('H', np.arange(n) / 1000.0, start, stop, 512)


def aligned(rfi_blocks, first, last):
    """The pulse window align_rfi_blocks gives for a plan needing pulses first..last."""
    t = rfi_blocks.times
    begin, end = rfi.align_rfi_blocks(rfi_blocks, t[first], t[last])
    return bisect_left(t, begin), bisect_right(t, end)


def test_align_rfi_blocks_tiles_the_production_blocks():
    # Start one block after production's first pulse, then three whole blocks.
    assert aligned(blocks(100, 4700), 1000, 2000) == (612, 2148)


def test_align_rfi_blocks_clips_to_the_production_window(caplog):
    assert aligned(blocks(100, 4700), 50, 4800) == (100, 4700)
    assert 'past production' in caplog.text


def test_align_rfi_blocks_inside_production_does_not_warn(caplog):
    aligned(blocks(100, 4700), 1000, 2000)
    assert 'past production' not in caplog.text


def test_align_rfi_blocks_takes_the_production_end_inside_its_slid_last_block():
    # Whole blocks would stop at 4196, inside production's slid last block [4188, 4700).
    assert aligned(blocks(100, 4700), 3700, 4100) == (3684, 4700)


def test_aligned_window_tiles_into_production_blocks():
    # Every block isce3 cuts from the aligned window is one of the blocks it cuts from production's.
    rfi_blocks = blocks(100, 4700)
    production = {(s.start + 100, s.stop + 100) for s in cpi_slice_gen(4600, 512)}
    for first, last in ((1000, 2000), (3700, 4100), (150, 600), (4000, 4650)):
        start, stop = aligned(rfi_blocks, first, last)
        ours = {(s.start + start, s.stop + start) for s in cpi_slice_gen(stop - start, 512)}
        assert ours <= production


# These tests never reach the geometry: the RFI gate returns first, or needed_raw_span is stubbed.
NO_GEOMETRY = cast(pulses.FocusGeometry, None)


def rfi_cfg(algorithm='tone-rank', mitigation=True):
    rfi = SimpleNamespace(
        detection_enabled=True,
        mitigation_enabled=mitigation,
        mitigation_algorithm=algorithm,
        tone_rank=SimpleNamespace(block_dims=[512, 1024]),
    )
    return SimpleNamespace(processing=SimpleNamespace(radio_frequency_interference=rfi))


def test_production_rfi_blocks_only_for_tone_rank_mitigation():
    assert rfi.production_rfi_blocks(rfi_cfg('ST-EVD'), NO_GEOMETRY, ['skeleton.h5'], None) is None
    assert rfi.production_rfi_blocks(rfi_cfg(mitigation=False), NO_GEOMETRY, ['skeleton.h5'], None) is None


def test_production_rfi_blocks_needs_one_transmit(monkeypatch, quad_pol_raw):
    monkeypatch.setattr(rfi, 'open_rrsd', lambda path: quad_pol_raw())
    monkeypatch.setattr(rfi, 'needed_raw_span', lambda cfg, geometry: (None, 1.0, 2.0))
    with pytest.raises(NotImplementedError, match='one transmit'):
        rfi.production_rfi_blocks(rfi_cfg(), NO_GEOMETRY, ['skeleton.h5'], None)
    # Restricting the focus to one transmit is fine on a quad-pol file.
    all_blocks = rfi.production_rfi_blocks(rfi_cfg(), NO_GEOMETRY, ['skeleton.h5'], ['HH', 'HV'])
    assert all_blocks is not None
    (rfi_blocks,) = all_blocks
    assert (rfi_blocks.tx, rfi_blocks.start, rfi_blocks.stop, rfi_blocks.size) == ('H', 1000, 2001, 512)


def test_align_rfi_spans_across_l0bs():
    # Three L0Bs of 1 kHz pulses back to back, as across a mode switch: production reads the end of the
    # first (from pulse 1000), the second whole, and the start of the third (to pulse 2500).
    first = rfi.RfiBlocks('H', np.arange(5000) / 1000.0, 1000, 5000, 512)
    second = rfi.RfiBlocks('H', 5.0 + np.arange(3000) / 1000.0, 0, 3000, 512)
    third = rfi.RfiBlocks('H', 8.0 + np.arange(5000) / 1000.0, 0, 2500, 512)
    all_blocks = [first, second, third]

    # A span from the first L0B into the third: its start tiles the first's blocks, the first and second
    # are read to their ends, and its end tiles the third's blocks.
    begin, end = rfi.align_rfi_spans(all_blocks, first.times[3000], third.times[700])
    windows = [(bisect_left(b.times, begin), bisect_right(b.times, end)) for b in all_blocks]
    assert windows == [(1000 + 3 * 512, 5000), (0, 3000), (0, 1024)]

    # A span inside the second L0B reads nothing of the others.
    begin, end = rfi.align_rfi_spans(all_blocks, second.times[600], second.times[1200])
    windows = [(bisect_left(b.times, begin), bisect_right(b.times, end)) for b in all_blocks]
    assert windows == [(5000, 5000), (512, 1536), (0, 0)]

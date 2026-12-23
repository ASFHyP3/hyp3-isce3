"""Tests for the checked pulse read patched into the isce3 focus (hyp3_isce3.focus.isce3_patches)."""

import numpy as np
import pytest
from nisar.workflows import focus as nisar_focus

from hyp3_isce3.focus import isce3_patches


def test_read_filled_pulses_refuses_unfilled_pulses_and_restores(monkeypatch, quad_pol_raw):
    monkeypatch.setattr(isce3_patches, 'open_rrsd', lambda path: quad_pol_raw())
    monkeypatch.setattr(nisar_focus, 'get_total_grid_bounds', lambda paths: (None,))
    original = nisar_focus.total_bounds
    t = np.arange(5000) / 1000.0
    with isce3_patches.read_filled_pulses(['skeleton.h5'], [{'H': (1000, 2001)}], None):
        assert nisar_focus.total_bounds([(None, (t[1500], t[2000]))]) == (t[1500], t[2000])
    assert nisar_focus.total_bounds is original
    with (
        pytest.raises(ValueError, match='outside the streamed'),
        isce3_patches.read_filled_pulses(['skeleton.h5'], [{'H': (1000, 2001)}], None),
    ):
        nisar_focus.total_bounds([(None, (t[900], t[2000]))])
    assert nisar_focus.total_bounds is original


def test_read_filled_pulses_needs_exactly_one_total_bounds_call(monkeypatch, quad_pol_raw):
    monkeypatch.setattr(isce3_patches, 'open_rrsd', lambda path: quad_pol_raw())
    monkeypatch.setattr(nisar_focus, 'get_total_grid_bounds', lambda paths: (None,))
    t = np.arange(5000) / 1000.0
    with (
        pytest.raises(RuntimeError, match='0 times'),
        isce3_patches.read_filled_pulses(['skeleton.h5'], [{'H': (1000, 2001)}], None),
    ):
        pass
    with (
        pytest.raises(RuntimeError, match='2 times'),
        isce3_patches.read_filled_pulses(['skeleton.h5'], [{'H': (1000, 2001)}], None),
    ):
        nisar_focus.total_bounds([(None, (t[1500], t[2000]))])
        nisar_focus.total_bounds([(None, (t[1500], t[2000]))])


def test_read_filled_pulses_checks_every_l0b(monkeypatch, quad_pol_raw):
    class ShiftedRaw(quad_pol_raw):
        """The stand-in reader with its pulses 5 s later, a second L0B after the first."""

        def getRadarGrid(self, frequency, tx, epoch):
            return 5.0 + np.arange(5000) / 1000.0, None

    monkeypatch.setattr(
        isce3_patches, 'open_rrsd', lambda path: ShiftedRaw() if path == 'second.h5' else quad_pol_raw()
    )
    monkeypatch.setattr(nisar_focus, 'get_total_grid_bounds', lambda paths: (None,))
    t = np.arange(5000) / 1000.0
    # A span inside the first L0B needs no pulses of the second, which then has none streamed.
    with isce3_patches.read_filled_pulses(['first.h5', 'second.h5'], [{'H': (1000, 2001)}, {'H': (0, 0)}], None):
        nisar_focus.total_bounds([(None, (t[1500], t[2000]))])
    # A span reaching into the second L0B must find its pulses streamed there.
    with (
        pytest.raises(ValueError, match='second.h5'),
        isce3_patches.read_filled_pulses(['first.h5', 'second.h5'], [{'H': (1000, 5000)}, {'H': (0, 0)}], None),
    ):
        nisar_focus.total_bounds([(None, (t[1500], 5.5))])

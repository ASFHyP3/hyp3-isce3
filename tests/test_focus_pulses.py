"""Tests for the time span the L0Bs of a focus hold (hyp3_isce3.focus.pulses)."""

from datetime import UTC, datetime, timedelta

import isce3
import numpy as np

from hyp3_isce3.focus import pulses


EPOCH = datetime(2026, 9, 7, 12, 0, 0, tzinfo=UTC)


class PulseTimes:
    """Stand-in for an L0B reader: pulses every millisecond from first to last, in seconds after EPOCH."""

    def __init__(self, first: float, last: float):
        self.times = np.arange(first, last + 0.0005, 0.001)

    def getPulseTimes(self):
        return isce3.core.DateTime(EPOCH), self.times


def at(seconds: float) -> datetime:
    """The time this many seconds after EPOCH."""
    return EPOCH + timedelta(seconds=seconds)


def test_cut_to_raw_keeps_a_frame_inside_the_pulses(monkeypatch, caplog):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    assert pulses.cut_to_raw(at(20), at(60), ['l0b.h5']) == (at(20), at(60))
    assert 'extends past' not in caplog.text


def test_cut_to_raw_rounds_inward_to_whole_seconds(monkeypatch):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    assert pulses.cut_to_raw(at(20.4), at(60.6), ['l0b.h5']) == (at(21), at(60))


def test_cut_to_raw_clips_a_frame_past_the_pulses(monkeypatch, caplog):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    # The first pulse is at 10.25 s and the last at 80.75 s; the cut rounds them inward.
    assert pulses.cut_to_raw(at(5), at(60), ['l0b.h5']) == (at(11), at(60))
    assert pulses.cut_to_raw(at(20), at(90), ['l0b.h5']) == (at(20), at(80))
    assert caplog.text.count('extends past the L0Bs') == 2


def test_cut_to_raw_spans_the_first_to_the_last_l0b(monkeypatch):
    readers = {
        'first.h5': PulseTimes(10.25, 40.0),
        'middle.h5': PulseTimes(40.0, 41.0),
        'last.h5': PulseTimes(41.0, 80.75),
    }
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: readers[path])
    assert pulses.cut_to_raw(at(5), at(90), ['first.h5', 'middle.h5', 'last.h5']) == (at(11), at(80))

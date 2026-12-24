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


def test_cut_to_raw_rounds_frame_times_down_to_whole_seconds(monkeypatch):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    assert pulses.cut_to_raw(at(20.4), at(60.6), ['l0b.h5']) == (at(20), at(60))


def test_cut_to_raw_matches_production_full_frames(monkeypatch):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(0.0, 200.0))
    # Frame polygon spans and production output times of 019_106_D_074 and 004_057_A_142 (seconds of a minute).
    assert pulses.cut_to_raw(at(35.706), at(71.331), ['l0b.h5']) == (at(35), at(71))
    assert pulses.cut_to_raw(at(39.926), at(77.145), ['l0b.h5']) == (at(39), at(77))


def test_cut_to_raw_clips_a_frame_start_inside_the_raw_edge_second(monkeypatch, caplog):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    # The raw edge allows 14 s at the earliest, so a frame start of 13.5 s is not rounded down to 13 s.
    assert pulses.cut_to_raw(at(13.5), at(60), ['l0b.h5']) == (at(14), at(60))
    assert 'extends past the L0Bs' in caplog.text


def test_cut_to_raw_clips_a_frame_past_the_pulses(monkeypatch, caplog):
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: PulseTimes(10.25, 80.75))
    # The first pulse is at 10.25 s and the last at 80.75 s. As in production, the output starts on the first
    # whole second 2.785 s after the first pulse and ends on the last whole second 1.73 s after the last.
    assert pulses.cut_to_raw(at(5), at(60), ['l0b.h5']) == (at(14), at(60))
    assert pulses.cut_to_raw(at(20), at(90), ['l0b.h5']) == (at(20), at(82))
    assert caplog.text.count('extends past the L0Bs') == 2


def test_cut_to_raw_matches_production_edges(monkeypatch):
    # Pulse and output times of production RSLCs whose L0B starts or ends inside the frame (seconds of a minute).
    # The middle two of each are the measured edges either side of the whole-second jump.
    for first_pulse, production_start in ((33.202204, 36), (41.209534, 44), (41.223401, 45), (58.972854, 62)):
        monkeypatch.setattr(pulses, 'open_rrsd', lambda path, first=first_pulse: PulseTimes(first, 200.0))
        assert pulses.cut_to_raw(at(0), at(100), ['l0b.h5'])[0] == at(production_start)
    for last_pulse, production_end in ((43.454492, 45), (1.246798, 2), (48.290117, 50), (53.923119, 55)):
        monkeypatch.setattr(pulses, 'open_rrsd', lambda path, last=last_pulse: PulseTimes(0.0, last))
        assert pulses.cut_to_raw(at(20), at(100), ['l0b.h5'])[1] == at(production_end)


def test_cut_to_raw_spans_the_first_to_the_last_l0b(monkeypatch):
    readers = {
        'first.h5': PulseTimes(10.25, 40.0),
        'middle.h5': PulseTimes(40.0, 41.0),
        'last.h5': PulseTimes(41.0, 80.75),
    }
    monkeypatch.setattr(pulses, 'open_rrsd', lambda path: readers[path])
    assert pulses.cut_to_raw(at(5), at(90), ['first.h5', 'middle.h5', 'last.h5']) == (at(14), at(82))

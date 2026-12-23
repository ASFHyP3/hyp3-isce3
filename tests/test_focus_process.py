"""Tests for the steps of the focus workflow (hyp3_isce3.focus.process)."""

import contextlib
from types import SimpleNamespace

from hyp3_isce3.focus import process


def test_stream_pulses_whole_frame_skips_the_grid_cut_and_rfi_alignment(monkeypatch, tmp_path):
    # Without a subset the frame grid is kept, no RFI blocks are aligned, and each skeleton gets its pulse window.
    yaml_path = tmp_path / 'focus.yaml'
    yaml_path.write_text('unchanged')
    runconfig = {'runconfig': {'groups': {'input_file_group': {'input_file_path': ['a.h5', 'b.h5']}}}}
    filled, read = [], []

    def not_called(*args):
        raise AssertionError('the grid cut and RFI alignment are for a subset only')

    @contextlib.contextmanager
    def open_remote_l0b(granule):
        yield f'remote {granule}'

    config = SimpleNamespace(runconfig=SimpleNamespace(groups='groups'))
    monkeypatch.setattr(process.nisar_focus, 'load_config', lambda path: config)
    monkeypatch.setattr(process, 'focus_geometry', lambda cfg: 'geometry')
    monkeypatch.setattr(process, 'needed_raw_span', lambda cfg, geometry: ('epoch', 1.0, 2.0))
    monkeypatch.setattr(process, 'pulse_windows', lambda path, epoch, begin, end: {'H': (path, begin, end)})
    monkeypatch.setattr(process, 'open_remote_l0b', open_remote_l0b)
    monkeypatch.setattr(process, 'fill_pulses', lambda skeleton, windows, remote: filled.append((skeleton, remote)))
    monkeypatch.setattr(process, 'read_filled_pulses', lambda *args: read.append(args) or 'reads')
    for name in ('production_rfi_blocks', 'output_grid_for_subset', 'align_rfi_spans'):
        monkeypatch.setattr(process, name, not_called)

    reads = process.stream_pulses(yaml_path, runconfig, ['granule a', 'granule b'], 'l0b', 20, None, None)

    assert reads == 'reads'
    assert yaml_path.read_text() == 'unchanged'
    assert filled == [('a.h5', 'remote granule a'), ('b.h5', 'remote granule b')]
    windows = [{'H': ('a.h5', 1.0, 2.0)}, {'H': ('b.h5', 1.0, 2.0)}]
    assert read == [(['a.h5', 'b.h5'], windows, None)]

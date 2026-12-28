"""Tests for the steps of the focus workflow (hyp3_isce3.focus.process)."""

import contextlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import shapely
import yaml

import hyp3_isce3
from hyp3_isce3.focus import process


FALLBACK = Path(hyp3_isce3.__file__).parent / 'schemas' / 'focus_fallback.yaml'
FRAME_TIMES = (datetime(2026, 9, 7, 12, 11, 14, tzinfo=UTC), datetime(2026, 9, 7, 12, 11, 50, tzinfo=UTC))
CUT_TIMES = (datetime(2026, 9, 7, 12, 11, 15, tzinfo=UTC), datetime(2026, 9, 7, 12, 11, 49, tzinfo=UTC))


def test_stream_pulses_whole_frame_skips_the_grid_cut_and_rfi_alignment(monkeypatch, tmp_path):
    # Without a subset the frame grid is kept, no RFI blocks are aligned, and each skeleton gets its pulse window.
    yaml_path = tmp_path / 'focus.yaml'
    yaml_path.write_text('unchanged')
    runconfig = {'runconfig': {'groups': {'input_file_group': {'input_file_path': ['a.h5', 'b.h5']}}}}
    granules: list = ['granule a', 'granule b']
    filled, read = [], []
    opened_reads = contextlib.nullcontext()

    def not_called(*args):
        raise AssertionError('the grid cut and RFI alignment are for a subset only')

    @contextlib.contextmanager
    def open_remote_l0b(granule):
        yield f'remote {granule}'

    def read_filled_pulses(*args):
        read.append(args)
        return opened_reads

    config = SimpleNamespace(runconfig=SimpleNamespace(groups='groups'))
    monkeypatch.setattr(process.nisar_focus, 'load_config', lambda path: config)
    monkeypatch.setattr(process, 'focus_geometry', lambda cfg: 'geometry')
    monkeypatch.setattr(process, 'needed_raw_span', lambda cfg, geometry: ('epoch', 1.0, 2.0))
    monkeypatch.setattr(process, 'pulse_windows', lambda path, epoch, begin, end: {'H': (path, begin, end)})
    monkeypatch.setattr(process, 'open_remote_l0b', open_remote_l0b)
    monkeypatch.setattr(process, 'fill_pulses', lambda skeleton, windows, remote: filled.append((skeleton, remote)))
    monkeypatch.setattr(process, 'read_filled_pulses', read_filled_pulses)
    for name in ('production_rfi_blocks', 'output_grid_for_subset', 'align_rfi_spans'):
        monkeypatch.setattr(process, name, not_called)

    reads = process.stream_pulses(yaml_path, runconfig, granules, 'l0b', 20, None, None)

    assert reads is opened_reads
    assert yaml_path.read_text() == 'unchanged'
    assert filled == [('a.h5', 'remote granule a'), ('b.h5', 'remote granule b')]
    windows = [{'H': ('a.h5', 1.0, 2.0)}, {'H': ('b.h5', 1.0, 2.0)}]
    assert read == [(['a.h5', 'b.h5'], windows, None)]


def stage_with(monkeypatch, tmp_path, production_found):
    """Run stage_inputs in tmp_path with every remote step replaced; return its result and what the steps were given."""
    monkeypatch.chdir(tmp_path)  # stage_inputs writes focus.yaml to cwd
    template = yaml.safe_load(FALLBACK.read_text())
    groups = template['runconfig']['groups']
    groups['geometry']['track_frame_polygon'] = shapely.to_geojson(shapely.box(0, 0, 2, 2))
    groups['processing']['output_grid'].update({'start_time': FRAME_TIMES[0], 'end_time': FRAME_TIMES[1]})
    granules = [{'umm': {'GranuleUR': 'first'}}, {'umm': {'GranuleUR': 'second'}}]
    # Each L0B footprint is a box that runs past the frame on one side.
    footprints = {'first': shapely.box(-1.0, 0.5, 1.0, 1.5), 'second': shapely.box(1.0, 0.5, 3.0, 1.5)}
    found = (template, {'orbit': 'ORB.xml'}, granules)
    calls: dict = {}

    @contextlib.contextmanager
    def open_remote_l0b(granule):
        yield f'remote {granule["umm"]["GranuleUR"]}'

    def write_skeleton(remote, path):
        calls.setdefault('skeletons', []).append(remote)
        return path

    def cut_to_raw(start_time, end_time, l0b_paths):
        calls['cut_to_raw'] = (start_time, end_time, l0b_paths)
        return CUT_TIMES

    def mosaic_tiles(collection, path, bounds, output):
        calls['mosaic_tiles'] = (collection, bounds)
        return output

    monkeypatch.setattr(process.earthaccess, 'login', lambda: None)
    monkeypatch.setattr(process, 'production_inputs', lambda l0b_name, frame: found if production_found else None)
    monkeypatch.setattr(process, 'fallback_inputs', lambda l0b_name, frame: calls.setdefault('fallback', found))
    monkeypatch.setattr(process, 'open_remote_l0b', open_remote_l0b)
    monkeypatch.setattr(process, 'write_skeleton', write_skeleton)
    monkeypatch.setattr(process, 'cut_to_raw', cut_to_raw)
    monkeypatch.setattr(process, 'get_l0b_footprint', lambda granule: footprints[granule['umm']['GranuleUR']])
    monkeypatch.setattr(process, 'mosaic_tiles', mosaic_tiles)

    yaml_path, runconfig, l0b_granules = process.stage_inputs('l0b', 21)
    assert l0b_granules == granules
    return yaml_path, runconfig, calls


def test_stage_inputs_names_the_skeletons_the_cut_times_and_the_dem(monkeypatch, tmp_path):
    yaml_path, runconfig, calls = stage_with(monkeypatch, tmp_path, production_found=True)

    skeletons = ['first_skeleton.h5', 'second_skeleton.h5']
    assert 'fallback' not in calls
    assert calls['skeletons'] == ['remote first', 'remote second']
    # Production's output times are kept as they are.
    assert 'cut_to_raw' not in calls
    # The DEM covers the L0B footprints inside the frame polygon.
    assert calls['mosaic_tiles'] == ('NISAR_DEM', [0.0, 0.5, 2.0, 1.5])

    written = yaml.safe_load(yaml_path.read_text())
    assert written == runconfig
    groups = written['runconfig']['groups']
    assert groups['input_file_group']['input_file_path'] == skeletons
    output_grid = groups['processing']['output_grid']
    assert (output_grid['start_time'], output_grid['end_time']) == FRAME_TIMES
    assert groups['dynamic_ancillary_file_group']['dem_file'] == 'dem.tif'
    assert groups['dynamic_ancillary_file_group']['orbit'] == 'ORB.xml'


def test_stage_inputs_takes_the_fallback_without_a_production_rslc(monkeypatch, tmp_path):
    _, runconfig, calls = stage_with(monkeypatch, tmp_path, production_found=False)
    assert 'fallback' in calls
    # The frame polygon's times are cut to the pulses of the skeletons.
    assert calls['cut_to_raw'] == (*FRAME_TIMES, ['first_skeleton.h5', 'second_skeleton.h5'])
    output_grid = runconfig['runconfig']['groups']['processing']['output_grid']
    assert (output_grid['start_time'], output_grid['end_time']) == CUT_TIMES

"""Tests for the workflows from L0Bs to a GCOV or a GUNW (hyp3_isce3.focus_products)."""

import sys
from pathlib import Path

import pytest

from hyp3_isce3 import focus_products


L0B = 'NISAR_L0_PR_RRSD_004_085_D_156S_20251104T023255_20251104T023345_P05023_F_J_001'
# The next pass of the same track, and a pass of another track.
SECOND_L0B = 'NISAR_L0_PR_RRSD_005_085_D_156S_20251116T023255_20251116T023345_P05023_F_J_001'
OTHER_TRACK = 'NISAR_L0_PR_RRSD_005_086_D_156S_20251116T023255_20251116T023345_P05023_F_J_001'
SUBSET = [-115.23, 32.40, -115.22, 32.41]


@pytest.fixture
def calls(monkeypatch) -> list:
    """Replace the three workflows with stand-ins that record their arguments."""
    recorded: list = []

    def process_focus(l0b_name, *args, for_gunw=False):
        recorded.append(('focus', l0b_name, *args, for_gunw))
        return Path(f'/runs/{l0b_name}.zip')

    def process_gcov(scene, subset):
        recorded.append(('gcov', scene, subset))
        return Path('/runs/GCOV.zip')

    def process_isce3(scene_1, scene_2, subset, gpu):
        recorded.append(('gunw', scene_1, scene_2, subset, gpu))
        return Path('/runs/GUNW.zip')

    monkeypatch.setattr(focus_products, 'process_focus', process_focus)
    monkeypatch.setattr(focus_products, 'process_gcov', process_gcov)
    monkeypatch.setattr(focus_products, 'process_isce3', process_isce3)
    return recorded


def test_process_focus_gcov(calls):
    # The GCOV gets the h5 beside the focus's zip, and the same box.
    assert focus_products.process_focus_gcov(L0B, 72, ['HH'], SUBSET, False) == Path('/runs/GCOV.zip')
    assert calls == [('focus', L0B, 72, ['HH'], SUBSET, False, False), ('gcov', f'/runs/{L0B}.h5', SUBSET)]


def test_process_focus_gunw(calls):
    # The earlier L0B is focused first and checks the subset, and the GUNW gets both h5 files, the box and GPU choice.
    assert focus_products.process_focus_gunw([SECOND_L0B, L0B], 72, ['HH'], SUBSET, False) == Path('/runs/GUNW.zip')
    assert calls == [
        ('focus', L0B, 72, ['HH'], SUBSET, False, True),
        ('focus', SECOND_L0B, 72, ['HH'], SUBSET, False, False),
        ('gunw', f'/runs/{L0B}.h5', f'/runs/{SECOND_L0B}.h5', SUBSET, False),
    ]


def test_process_focus_gunw_rejects_two_tracks_before_focusing(calls):
    with pytest.raises(ValueError, match='same track'):
        focus_products.process_focus_gunw([L0B, OTHER_TRACK], 72)
    assert calls == []


@pytest.mark.parametrize(
    # HyP3 passes a list, such as the granules or the subset, as one string.
    ('main', 'granules', 'product'),
    [
        (focus_products.main_gcov, [L0B], 'GCOV.zip'),
        (focus_products.main_gunw, [L0B, SECOND_L0B], 'GUNW.zip'),
        (focus_products.main_gunw, [f'{L0B} {SECOND_L0B}'], 'GUNW.zip'),
    ],
)
def test_main_runs_and_uploads(monkeypatch, calls, main, granules, product):
    uploads = []
    monkeypatch.setattr(focus_products, 'upload_file_to_s3', lambda *args: uploads.append(args))
    options = ['--frame', '72', '--subset', '-115.23 32.40 -115.22 32.41', '--gpu', 'false']
    monkeypatch.setattr(sys, 'argv', ['main', *granules, *options, '--bucket', 'bucket', '--bucket-prefix', 'prefix'])
    main()
    focused = [call for call in calls if call[0] == 'focus']
    assert [call[:6] for call in focused] == [
        ('focus', l0b, 72, None, SUBSET, False) for l0b in ' '.join(granules).split()
    ]
    assert uploads == [(Path('/runs') / product, 'bucket', 'prefix')]


@pytest.mark.parametrize(
    ('main', 'granules'), [(focus_products.main_gcov, [L0B, SECOND_L0B]), (focus_products.main_gunw, [L0B])]
)
def test_main_rejects_the_wrong_number_of_l0bs(monkeypatch, capsys, calls, main, granules):
    monkeypatch.setattr(sys, 'argv', ['main', *granules, '--frame', '72'])
    with pytest.raises(SystemExit):
        main()
    assert 'L0B granule(s)' in capsys.readouterr().err
    assert calls == []

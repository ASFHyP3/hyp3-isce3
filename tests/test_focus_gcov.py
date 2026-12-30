"""Tests for the L0B to GCOV workflow (hyp3_isce3.focus_gcov)."""

import sys
from pathlib import Path

from hyp3_isce3 import focus_gcov


L0B = 'NISAR_L0_PR_RRSD_004_085_D_156S_20251104T023255_20251104T023345_P05023_F_J_001'
SUBSET = [-115.23, 32.40, -115.22, 32.41]


def test_process_focus_gcov_passes_the_focused_rslc_to_the_gcov(monkeypatch, tmp_path):
    # The GCOV gets the h5 beside the focus's zip and the same box, and runs outside the focus's folder.
    monkeypatch.chdir(tmp_path)
    calls = []

    def process_focus(*args):
        calls.append(args)
        return tmp_path / 'run' / 'RSLC.zip'

    def process_gcov(scene, subset):
        calls.append((scene, subset, Path.cwd()))
        return 'GCOV.h5'

    monkeypatch.setattr(focus_gcov, 'process_focus', process_focus)
    monkeypatch.setattr(focus_gcov, 'process_gcov', process_gcov)

    assert focus_gcov.process_focus_gcov(L0B, 72, ['HH'], SUBSET, False) == tmp_path / 'GCOV.h5'
    assert calls == [(L0B, 72, ['HH'], SUBSET, False), (str(tmp_path / 'run' / 'RSLC.h5'), SUBSET, tmp_path)]


def test_main_parses_arguments_and_uploads_the_gcov(monkeypatch):
    calls, uploads = [], []

    def process_focus_gcov(*args):
        calls.append(args)
        return Path('GCOV.h5')

    monkeypatch.setattr(focus_gcov, 'process_focus_gcov', process_focus_gcov)
    monkeypatch.setattr(focus_gcov, 'upload_file_to_s3', lambda *args: uploads.append(args))
    # HyP3 passes the subset as one string.
    arguments = [L0B, '--frame', '72', '--subset', '-115.23 32.40 -115.22 32.41', '--gpu', 'false']
    monkeypatch.setattr(sys, 'argv', ['focus_gcov', *arguments, '--bucket', 'bucket', '--bucket-prefix', 'prefix'])
    focus_gcov.main()
    assert calls == [(L0B, 72, None, SUBSET, False)]
    assert uploads == [(Path('GCOV.h5'), 'bucket', 'prefix')]

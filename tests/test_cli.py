"""Tests for the command line argument helpers in hyp3_isce3.cli."""

import pytest

from hyp3_isce3.cli import nullable_list, parse_subset
from hyp3_isce3.focus import process as focus_process
from hyp3_isce3.gcov import process as gcov_process
from hyp3_isce3.gunw import process as gunw_process


def test_nullable_list():
    assert nullable_list('None') == []
    assert nullable_list('-117.4 33.3 -117.2 33.5') == ['-117.4', '33.3', '-117.2', '33.5']


def test_parse_subset():
    assert parse_subset(None) is None
    assert parse_subset([[]]) is None
    assert parse_subset([['-117.4', '33.3'], ['-117.2', '33.5']]) == [-117.4, 33.3, -117.2, 33.5]
    with pytest.raises(ValueError, match='four'):
        parse_subset([['1', '2', '3']])


@pytest.mark.parametrize(
    ('workflow', 'arguments'),
    [
        (gunw_process, ['granule_1', 'granule_2']),
        (focus_process, ['granule', '--frame', '20']),
        (gcov_process, ['--granule', 'granule']),
    ],
)
def test_bad_subset_is_a_usage_error(monkeypatch, capsys, workflow, arguments):
    monkeypatch.setattr('sys.argv', ['hyp3_isce3', *arguments, '--subset', '1 2 3'])
    with pytest.raises(SystemExit):
        workflow.main()
    assert 'four coordinates' in capsys.readouterr().err

"""Tests for the command line argument helpers in hyp3_isce3.cli."""

import inspect
import itertools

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
        (focus_process, ['granule', '--frame', '20']),
        (gunw_process, ['granule_1', 'granule_2']),
        (gcov_process, ['--granule', 'granule']),
    ],
)
def test_bad_subset_is_a_usage_error(monkeypatch, capsys, workflow, arguments):
    monkeypatch.setattr('sys.argv', ['hyp3_isce3', *arguments, '--subset', '1 2 3'])
    with pytest.raises(SystemExit):
        workflow.main()
    assert 'four coordinates' in capsys.readouterr().err


# Every combination of one to four polarizations.
POLARIZATIONS = [
    list(combination)
    for count in range(1, 5)
    for combination in itertools.combinations(['HH', 'HV', 'VH', 'VV'], count)
]


@pytest.mark.parametrize(
    ('workflow', 'function', 'arguments'),
    [
        (focus_process, 'process_focus', ['granule', '--frame', '20']),
        (gunw_process, 'process_isce3', ['granule_1', 'granule_2']),
        (gcov_process, 'process_gcov', ['--granule', 'granule']),
    ],
)
def test_polarizations_reach_the_workflow(monkeypatch, workflow, function, arguments):
    signature = inspect.signature(getattr(workflow, function))
    passed = []

    def record(*args, **kwargs):
        passed.append(signature.bind(*args, **kwargs).arguments['polarizations'])

    monkeypatch.setattr(workflow, function, record)

    def run(*polarizations):
        monkeypatch.setattr('sys.argv', ['hyp3_isce3', *arguments, *polarizations])
        workflow.main()
        return passed.pop()

    for polarizations in POLARIZATIONS:
        # Typed in a shell, and as HyP3 passes a list: one space-separated string.
        assert run('--polarizations', *polarizations) == polarizations
        assert run('--polarizations', ' '.join(polarizations)) == polarizations
    # Left out, and as HyP3 passes an unset list.
    assert run() is None
    assert run('--polarizations', 'None') is None

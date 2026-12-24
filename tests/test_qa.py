from pathlib import Path
from typing import Any

import pytest
import requests

from hyp3_isce3 import qa


NAME = 'NISAR_L1_PR_RSLC_036_172_A_008_2005_DHDH_A_20261129T024618_20261129T024652_P05036_N_F_J_001'
HEADER = 'Tool,Check,Result,Threshold,Actual,Notes\n'
# Rows as they appear in a production RSLC's QA summary, which routinely fails these two checks.
ROUTINE_FAILS = (
    'QA,Calibration information LUTs are valid?,FAIL,,,\nQA,Passes all `identification` group checks?,FAIL,,,\n'
)


def _granule(urls: list[str]) -> Any:
    return {'umm': {'GranuleUR': NAME, 'RelatedUrls': [{'URL': url} for url in urls]}}


class _Response:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        pass


def _serve(monkeypatch, text: str) -> list[str]:
    # Serve text for any requested URL, and record the URLs requested.
    requested = []

    class Session:
        def get(self, url):
            requested.append(url)
            return _Response(text)

    monkeypatch.setattr(qa.earthaccess, 'get_requests_https_session', Session)
    return requested


def test_check_input_qa_logs_routine_fails(monkeypatch, caplog):
    summary_url = f'https://example.com/{NAME}_QA_SUMMARY.csv'
    requested = _serve(monkeypatch, HEADER + ROUTINE_FAILS + 'QA,QA completed with no exceptions?,PASS,,,\n')
    # Only the https copy of this granule's own summary is read, not the s3 copy or another granule's summary.
    other = f'https://example.com/{NAME.replace("_001", "_002")}_QA_SUMMARY.csv'
    urls = [f's3://bucket/{NAME}_QA_SUMMARY.csv', f'https://example.com/{NAME}.h5', other, summary_url]
    qa.check_input_qa(_granule(urls))
    assert requested == [summary_url]
    assert 'Calibration information LUTs are valid?' in caplog.text


def test_check_input_qa_raises_on_no_data_fail(monkeypatch):
    row = 'QA,% Cumulative NaN and Inf and fill and near-zero pixels under threshold?,FAIL,,,RSLC_L_A_HH backscatter\n'
    _serve(monkeypatch, HEADER + ROUTINE_FAILS + row)
    with pytest.raises(ValueError, match='failed JPL QA checks'):
        qa.check_input_qa(_granule([f'https://example.com/{NAME}_QA_SUMMARY.csv']))


def test_check_input_qa_logs_qa_exception_fail(monkeypatch, caplog):
    # A FAIL saying nisarqa itself hit an exception is about QA, not the data, so it is only logged.
    _serve(monkeypatch, HEADER + 'QA,QA completed with no exceptions?,FAIL,,,\n')
    qa.check_input_qa(_granule([f'https://example.com/{NAME}_QA_SUMMARY.csv']))
    assert 'QA completed with no exceptions?' in caplog.text


def test_check_input_qa_without_summary(monkeypatch):
    # An L0B lists only a QA stats file and report, so nothing is downloaded.
    requested = _serve(monkeypatch, '')
    qa.check_input_qa(
        _granule([f'https://example.com/{NAME}_QA_STATS.h5', f'https://example.com/{NAME}_QA_REPORT.pdf'])
    )
    assert requested == []


def test_check_input_qa_unexpected_columns(monkeypatch, caplog):
    # A summary in a format this code does not know is logged, and the run goes on.
    _serve(monkeypatch, 'Name,Outcome\nsomething,FAIL\n')
    qa.check_input_qa(_granule([f'https://example.com/{NAME}_QA_SUMMARY.csv']))
    assert 'Could not read the QA summary' in caplog.text


def test_check_input_qa_unreadable_summary(monkeypatch, caplog):
    # A summary listed in CMR but not downloadable is logged, and the run goes on.
    class Session:
        def get(self, url):
            raise requests.ConnectionError('ASF is down')

    monkeypatch.setattr(qa.earthaccess, 'get_requests_https_session', Session)
    qa.check_input_qa(_granule([f'https://example.com/{NAME}_QA_SUMMARY.csv']))
    assert 'Could not read the QA summary' in caplog.text


@pytest.mark.parametrize('error', [FileNotFoundError('nisarqa'), qa.subprocess.CalledProcessError(1, 'nisarqa'), None])
def test_run_qa_failure_gives_no_files(tmp_path, monkeypatch, caplog, error):
    # nisarqa missing, failing, or writing no qa_dir leaves the product without QA files instead of failing the job.
    monkeypatch.chdir(tmp_path)

    def failing_nisarqa(command, check):
        if error:
            raise error

    monkeypatch.setattr(qa.subprocess, 'run', failing_nisarqa)
    assert qa.run_qa('rslc_qa', Path('rslc.rc.yaml'), Path('qa'), 'GRANULE') == []
    assert 'nisarqa rslc_qa failed' in caplog.text


def test_run_qa_names_outputs_after_product(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    qa_dir = Path('qa_insar/gunw')
    commands = []

    def fake_nisarqa(command, check):
        # Write the files nisarqa writes to its qa_output_dir.
        commands.append(command)
        qa_dir.mkdir(parents=True)
        for name in ('STATS.h5', 'SUMMARY.csv', 'REPORT.pdf', 'BROWSE_LATLON.png', 'LOG.txt'):
            (qa_dir / name).write_text('')

    monkeypatch.setattr(qa.subprocess, 'run', fake_nisarqa)
    paths = qa.run_qa('gunw_qa', Path('gunw.rc.yaml'), qa_dir, 'GRANULE')
    assert commands == [['nisarqa', 'gunw_qa', 'gunw.rc.yaml']]
    assert [str(path) for path in paths] == [
        'GRANULE_QA_BROWSE_LATLON.png',
        'GRANULE_QA_REPORT.pdf',
        'GRANULE_QA_STATS.h5',
        'GRANULE_QA_SUMMARY.csv',
    ]
    assert all(path.exists() for path in paths)

"""Run NISAR QA (nisarqa) on the products we make, and read JPL's QA summary of an input granule.

The focus workflow imports this module, so it can only use packages in the gpu environment.
"""

import csv
import io
import logging
import subprocess
from pathlib import Path

import earthaccess


log = logging.getLogger(__name__)

# The QA summary check whose FAIL means an image layer of the input is almost all NaN, Inf, fill or zero.
# Any other FAIL (e.g. production's routine `identification` and calibration LUT FAILs) is only logged.
BLOCKING_CHECKS = ('% Cumulative NaN and Inf and fill and near-zero pixels under threshold?',)


def check_input_qa(granule: earthaccess.DataGranule) -> None:
    """Read JPL's QA summary of an input granule, log its failed checks, and stop on a blocking one.

    Args:
        granule: The input granule, from a CMR search.

    Raises:
        ValueError: When a check in BLOCKING_CHECKS failed.
    """
    name = granule['umm']['GranuleUR']
    urls = [
        url['URL']
        for url in granule['umm'].get('RelatedUrls', [])
        if url['URL'].startswith('https') and url['URL'].endswith(f'/{name}_QA_SUMMARY.csv')
    ]
    if not urls:
        log.info(f'{name} has no QA summary; skipping input QA.')
        return

    # Input QA is optional: a summary that cannot be downloaded or parsed is skipped, not fatal.
    try:
        response = earthaccess.get_requests_https_session().get(urls[0])
        response.raise_for_status()
        failed = [row for row in csv.DictReader(io.StringIO(response.text)) if row['Result'] == 'FAIL']
    except Exception as error:  # noqa: BLE001
        log.warning(f'Could not read the QA summary of {name}; skipping input QA: {error!r}')
        return

    for row in failed:
        log.warning(f'{name} QA check failed: {row["Check"]} {row["Notes"]}'.strip())
    blocking = [row['Check'] for row in failed if row['Check'] in BLOCKING_CHECKS]
    if blocking:
        raise ValueError(f'{name} failed JPL QA checks {blocking}')
    log.info(f'{name} QA summary: {len(failed)} failed checks, none blocking.')


def run_qa(command: str, yaml_path: Path, qa_dir: Path, granule_id: str) -> list[Path]:
    """Run nisarqa on a product with its runconfig, and name the QA files after the product.

    The runconfig's input_file_group names the product to check and its qa_output_dir where QA
    writes, as in JPL's production runs.

    Args:
        command: The nisarqa subcommand, 'rslc_qa' or 'gunw_qa'.
        yaml_path: Path of the product's runconfig.
        qa_dir: Folder nisarqa writes its files to.
        granule_id: Granule ID of the product, which prefixes the QA file names.

    Returns:
        qa_paths: The QA files, named like {granule_id}_QA_STATS.h5, in the working directory; none
            when nisarqa is missing or fails, so the product is still delivered.
    """
    log.info(f'Running nisarqa {command}')
    # QA is optional: any failure leaves the product without QA files rather than failing the job.
    try:
        subprocess.run(['nisarqa', command, str(yaml_path)], check=True)
        # nisarqa's own log is left in qa_dir; the stats, summary, report and browse files are delivered.
        return [
            path.rename(f'{granule_id}_QA_{path.name}')
            for path in sorted(qa_dir.iterdir())
            if path.is_file() and path.name != 'LOG.txt'
        ]
    except Exception as error:  # noqa: BLE001 (QA is optional, so no failure of it may stop the run)
        log.warning(f'nisarqa {command} failed, so the product has no QA files: {error!r}')
        return []

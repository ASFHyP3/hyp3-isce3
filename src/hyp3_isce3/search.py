"""Find NISAR products in CMR across their maturity collections."""

import logging
from typing import Any

import asf_search as asf
import backoff
import earthaccess

from hyp3_isce3.names import granule_priority, without_counter


log = logging.getLogger(__name__)


# A NISAR product's maturity is baked into its CMR collection short-name, and granules are
# spread across stages at any given time: beta/commissioning granules stay in BETA, newer ones
# in PROVISIONAL, and final/validated ones drop the tag ('' -> operational). We can't know a
# given granule's maturity ahead of time, so lookups search every stage.
NISAR_MATURITIES = ('PROVISIONAL', 'BETA', '')  # '' == operational


def nisar_short_names(level: str, product: str) -> list[str]:
    """CMR collection short-names for a NISAR product across all maturity stages.

    Args:
        level: Processing level, e.g. 'L1' or 'L2'.
        product: Product type, e.g. 'RSLC' or 'GUNW'.

    Returns:
        The candidate collection short-names, one per maturity stage.
    """
    return [f'NISAR_{level}_{product}' + (f'_{m}' if m else '') + '_V1' for m in NISAR_MATURITIES]


# The waits are 10, 20, 40, ... seconds, for up to 5 minutes; CMR asks for 10 when it is busy.
@backoff.on_exception(backoff.expo, RuntimeError, factor=10, max_time=300, jitter=None)
def search_cmr(**query: Any) -> list[earthaccess.DataGranule]:  # noqa: ANN401
    """Search CMR, waiting and trying again when it fails (earthaccess raises RuntimeError, e.g. when CMR is busy)."""
    return earthaccess.search_data(**query)


# asf_search only tries server errors again itself, not a search refused because CMR is busy.
@backoff.on_exception(backoff.expo, asf.ASFSearchError, factor=10, max_time=300, jitter=None)
def search_asf(granule_name: str) -> asf.ASFSearchResults:
    """Find a granule with asf_search, whose results give its file URLs, trying again as :func:`search_cmr` does."""
    return asf.granule_search(granule_name)


def search_nisar(level: str, product: str, **query: str) -> list[earthaccess.DataGranule]:
    """Search every maturity collection of a NISAR product, newest release first.

    Args:
        level: Processing level, e.g. 'L1' or 'L2'.
        product: Product type, e.g. 'RSLC' or 'GUNW'.
        **query: earthaccess.search_data filters, e.g. granule_ur or granule_name.

    Returns:
        The granules found, sorted by :func:`granule_priority`, so the first match is the one to use.
    """
    short_names = nisar_short_names(level, product)
    results = []
    for short_name in short_names:
        # count=-1 (all results) is earthaccess's default, given here so the query keywords can't bind to it.
        results += search_cmr(count=-1, short_name=short_name, **query)
    if not results:
        raise ValueError(f'No NISAR {level} {product} granule found for {query} in {short_names}')
    # L0B granules are named for their product type, RRSD, but names.py calls them L0B like the rest of the code.
    name_type = 'L0B' if product == 'RRSD' else product
    return sorted(results, key=lambda g: granule_priority(g['umm']['GranuleUR'], name_type), reverse=True)


def find_rslc(scene_name: str) -> earthaccess.DataGranule:
    """Find a NISAR RSLC granule by name, whichever maturity collection holds it."""
    return search_nisar('L1', 'RSLC', granule_ur=scene_name)[0]


def find_l0b(granule_name: str) -> earthaccess.DataGranule:
    """Find a NISAR L0B granule by name, whichever maturity collection holds it."""
    return search_nisar('L0B', 'RRSD', granule_ur=granule_name)[0]


def find_newest_l0b_reissue(granule_name: str) -> earthaccess.DataGranule:
    """Find the newest reissue of an L0B: the highest version counter of the same pipeline, CRID and times."""
    granule = search_nisar('L0B', 'RRSD', granule_name=f'{without_counter(granule_name)}_*')[0]
    if granule['umm']['GranuleUR'] != granule_name:
        log.warning(f'Using {granule["umm"]["GranuleUR"]}, the newest reissue of {granule_name}')
    return granule

"""Find and download the L0B inputs of a focus run."""

import logging
from pathlib import Path

import earthaccess
import shapely

from hyp3_isce3.search import search_nisar


log = logging.getLogger(__name__)


def find_l0b(granule_name: str) -> earthaccess.DataGranule:
    """Find a NISAR L0B granule by name, whichever maturity collection holds it."""
    return search_nisar('L0B', 'RRSD', readable_granule_name=granule_name)[0]


def get_l0b(granule: earthaccess.DataGranule) -> str:
    """Download an L0B granule and return the path of its raw-data .h5 (not the QA stats file)."""
    name = granule['umm']['GranuleUR']
    files = earthaccess.download([granule])
    h5_files = [f for f in files if Path(f).name == f'{name}.h5']
    if not h5_files:
        raise RuntimeError(f'No .h5 file downloaded for {name}')
    return str(h5_files[0])


def get_l0b_footprint(granule: earthaccess.DataGranule) -> shapely.Polygon:
    """Read an L0B granule's ground footprint from its CMR metadata."""
    geometry = granule['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']
    points = geometry['GPolygons'][0]['Boundary']['Points']
    return shapely.Polygon([(p['Longitude'], p['Latitude']) for p in points])

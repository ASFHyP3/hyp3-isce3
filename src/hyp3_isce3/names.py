"""Read the fields of NISAR granule names."""

import re
from datetime import UTC, datetime
from pathlib import Path


_TIME = r'\d{8}T\d{6}'
_TRACK = r'(?P<cycle>\d{3})_(?P<track>\d{3})_(?P<direction>[AD])'
_MODE = r'(?P<mode>\d{4})_(?P<polarizations>\w{4})_(?P<source>[A-Z])'
_TIMES = rf'(?P<start_time>{_TIME})_(?P<end_time>{_TIME})'
_RELEASE = r'(?P<crid>[A-Z]\d{5})_(?P<accuracy>[A-Z])_(?P<coverage>[A-Z])_(?P<center>[A-Z])_(?P<counter>\d{3})'

# The name layout of each product: its product specification, an example name, and the fields of that name.
# The naming rules are in JPL D-102255 (Rev C):
# https://nisar.asf.earthdatacloud.nasa.gov/NISAR-SAMPLE-DATA/DOCS/NISAR_D-102255C_SDS_L-SAR_File_Naming_Convention-20251019_clean_w_esigs.pdf
#
# L0B (RRSD), raw radar data:
# https://cumulus.asf.earthdatacloud.nasa.gov/PUBLIC/DATA/NISAR/NISAR_D-102267_RevG_NASA_SDS_Product_Specification_L0B_RRSD_CRSD_w-esigs.pdf
# NISAR_L0_PR_RRSD_032_128_D_161S_20261009T021028_20261009T021116_P05023_F_J_001
# NISAR_L0_{pipeline}_RRSD_{cycle}_{track}_{direction}_{radar_mode}_{start_time}_{end_time}_{crid}_{accuracy}_{center}_{counter}
#
# RSLC, a focused image in radar coordinates:
# https://cumulus.asf.earthdatacloud.nasa.gov/PUBLIC/DATA/NISAR/NISAR_D-102268_RevF_NASA_SDS_Product_Specification_L1_RSLC_w-esigs.pdf
# NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001
# NISAR_L1_{pipeline}_RSLC_{cycle}_{track}_{direction}_{frame}_{mode}_{polarizations}_{source}_{start_time}_{end_time}_{crid}_{accuracy}_{coverage}_{center}_{counter}
#
# GCOV, geocoded backscatter:
# https://cumulus.asf.earthdatacloud.nasa.gov/PUBLIC/DATA/NISAR/NISAR_D-102274_RevF_NASA_SDS_Product_Specification_L2_GCOV_w-esigs.pdf
# NISAR_L2_PR_GCOV_036_119_A_023_2005_DHDH_M_20261125T104050_20261125T104120_P05036_N_F_J_001
# NISAR_L2_{pipeline}_GCOV_{cycle}_{track}_{direction}_{frame}_{mode}_{polarizations}_{source}_{start_time}_{end_time}_{crid}_{accuracy}_{coverage}_{center}_{counter}
#
# GUNW, a geocoded unwrapped interferogram of a reference and a secondary RSLC:
# https://nisar.asf.earthdatacloud.nasa.gov/NISAR-SAMPLE-DATA/DOCS/NISAR_D-102272_RevE_NASA_SDS_Product_Specification_L2_GUNW_Nov8_2024_w-sigs.pdf
# NISAR_L2_PR_GUNW_004_019_A_021_005_4000_SH_20251030T121115_20251030T121143_20251111T121116_20251111T121144_P05023_N_F_J_001
# NISAR_L2_{pipeline}_GUNW_{cycle}_{track}_{direction}_{frame}_{secondary_cycle}_{mode}_{polarizations}_{reference_start_time}_{reference_end_time}_{secondary_start_time}_{secondary_end_time}_{crid}_{accuracy}_{coverage}_{center}_{counter}
#
# pipeline: PR production, UR urgent response, OD on-demand
# cycle, track, frame: 12-day repeat cycle, relative orbit (001-173), and frame along the track (001-176)
# direction: A ascending, D descending
# radar_mode: radar configuration number, then S single mode or M mixed mode
# mode: frequency A then frequency B bandwidth in MHz, 00 when the product lacks the band
# polarizations: e.g. SH = HH, DH = HH and HV, QP = all four, NA = no band; frequency A then B for RSLC and GCOV
# source: A single mode, M mixed mode
# crid: composite release ID, the version of the processing system
# accuracy: of the orbit and pointing, P precise, M medium, N near-real-time, F forecast
# coverage: F full frame (75% or more), P partial
# center: J JPL, A ASF
# counter: goes up when the same granule is made again under the same crid
PATTERNS = {
    'L0B': (
        rf'NISAR_L0_(?P<pipeline>[A-Z]{{2}})_RRSD_{_TRACK}_(?P<radar_mode>\d{{3}}[SM])_{_TIMES}_'
        r'(?P<crid>[A-Z]\d{5})_(?P<accuracy>[A-Z])_(?P<center>[A-Z])_(?P<counter>\d{3})'
    ),
    'RSLC': rf'NISAR_L1_(?P<pipeline>[A-Z]{{2}})_RSLC_{_TRACK}_(?P<frame>\d{{3}})_{_MODE}_{_TIMES}_{_RELEASE}',
    'GCOV': rf'NISAR_L2_(?P<pipeline>[A-Z]{{2}})_GCOV_{_TRACK}_(?P<frame>\d{{3}})_{_MODE}_{_TIMES}_{_RELEASE}',
    'GUNW': (
        rf'NISAR_L2_(?P<pipeline>[A-Z]{{2}})_GUNW_{_TRACK}_(?P<frame>\d{{3}})_(?P<secondary_cycle>\d{{3}})_'
        rf'(?P<mode>\d{{4}})_(?P<polarizations>\w{{2}})_'
        rf'(?P<reference_start_time>{_TIME})_(?P<reference_end_time>{_TIME})_'
        rf'(?P<secondary_start_time>{_TIME})_(?P<secondary_end_time>{_TIME})_{_RELEASE}'
    ),
}


def decode_name(name: str, product: str) -> dict:
    """Read the fields of a NISAR granule name.

    Args:
        name: Granule name, optionally with a directory, or anything after the name (e.g. _skeleton.h5).
        product: The product the name should be of: 'L0B', 'RSLC', 'GCOV' or 'GUNW'.

    Returns:
        The fields named in the product's pattern, as text except for the times (UTC datetimes). Products
        with a mode also get bandwidth_mhz, the frequency A bandwidth in MHz, e.g. 40 (0 = no frequency A).
    """
    match = re.match(PATTERNS[product], Path(name).name)
    if match is None:
        raise ValueError(f'{name} is not a NISAR {product} granule name')
    fields: dict = match.groupdict()
    for key, value in fields.items():
        if key.endswith('_time'):
            fields[key] = datetime.strptime(value, '%Y%m%dT%H%M%S').replace(tzinfo=UTC)
    if 'mode' in fields:
        fields['bandwidth_mhz'] = int(fields['mode'][:2])
    return fields


def granule_priority(name: str, product: str) -> str:
    """Sort key that puts the preferred version of a NISAR granule highest.

    Prefers production (PR) over urgent response (UR) over on-demand (OD) products, then the highest
    CRID version, then the highest product counter.

    Adapted from granule_priority in hyp3-nisar-cv, by Andrew Johnston (@asjohnston-asf) and Steven Beninati (@sb85):
    https://github.com/ASFHyP3/hyp3-nisar-cv/blob/develop/src/nisar_cv/__main__.py

    Args:
        name: Granule name.
        product: The product the name is of, as in :func:`decode_name`.

    Returns:
        The sort key, e.g. '3_5036_001'.
    """
    fields = decode_name(name, product)
    weights = {'PR': 3, 'UR': 2, 'OD': 1}
    # The CRID is compared without its leading letter and zero, e.g. P05036 -> 5036.
    return f'{weights[fields["pipeline"]]}_{fields["crid"][2:]}_{fields["counter"]}'


def without_counter(name: str) -> str:
    """A NISAR granule name without its trailing version counter, e.g. ..._P05023_F_J_001 -> ..._P05023_F_J.

    Two names that match without the counter are reissues of one product: same pipeline, CRID and times.
    """
    return name.rsplit('_', 1)[0]

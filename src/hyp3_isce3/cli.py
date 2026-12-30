"""Argument parsing shared by the HyP3 entry points."""

import argparse

from hyp3lib.util import string_is_true


def nullable_list(text: str) -> list[str]:
    """Split a list argument, which HyP3 passes as one space-separated string, or as None when unset.

    Args:
        text: The argument's text.

    Returns:
        The items, empty when unset.
    """
    return text.replace('None', '').split()


def parse_subset(subset: list[list[str]] | None) -> list[float] | None:
    """Flatten a parsed --subset argument to its four coordinates, or None when absent or blank.

    Args:
        subset: The argparse value of --subset (type nullable_list, nargs '*').

    Returns:
        [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], or None.
    """
    if subset is None:
        return None
    values = [float(item) for sublist in subset for item in sublist]
    if not values:
        return None
    if len(values) != 4:
        raise ValueError('--subset takes four coordinates: LON_MIN LAT_MIN LON_MAX LAT_MAX')
    return values


def parse_focus_arguments(l0b_count: int = 1) -> argparse.Namespace:
    """Parse the command line of the workflows that start from L0Bs (focus_l0b, focus_gcov and focus_gunw).

    Args:
        l0b_count: Number of L0B granules the workflow takes.

    Returns:
        The arguments, with granules as a list of names and subset as [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] or None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')
    # HyP3 passes a list as one space-separated string, like --subset.
    parser.add_argument(
        'granules', type=str.split, nargs='+', help=f'NISAR L0B (RRSD) granule names; takes {l0b_count}'
    )
    parser.add_argument('--frame', type=int, required=True, help='NISAR frame number to focus')
    parser.add_argument(
        '--polarizations',
        nargs='+',
        help='Only focus these polarizations, in every frequency (e.g. HH for a GUNW-only run); default all',
    )
    parser.add_argument(
        '--subset',
        type=nullable_list,
        nargs='*',
        help='Optional WGS84 bounding box to focus only (LON_MIN LAT_MIN LON_MAX LAT_MAX). '
        'On quad-pol L0Bs, also pass --polarizations with a single transmit (e.g. HH HV)',
    )
    parser.add_argument(
        '--gpu',
        type=string_is_true,
        default=True,
        help='Run on the GPU (default true); false uses the much slower CPU path, for machines without one',
    )
    args = parser.parse_args()
    args.granules = [item for sublist in args.granules for item in sublist]
    if len(args.granules) != l0b_count:
        parser.error(f'Takes {l0b_count} L0B granule(s), but {len(args.granules)} were given')
    try:
        args.subset = parse_subset(args.subset)
    except ValueError as error:
        parser.error(str(error))
    return args

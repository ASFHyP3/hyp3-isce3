"""Argument parsing shared by the HyP3 entry points."""

import argparse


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


def shared_parser() -> argparse.ArgumentParser:
    """Make a parser with the arguments every workflow takes, for each workflow to add its own to."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', help='AWS S3 bucket HyP3 for upload the final product(s)')
    parser.add_argument('--bucket-prefix', default='', help='Add a bucket prefix to product(s)')
    # HyP3 passes a list as one space-separated string, and an unset one as None.
    parser.add_argument(
        '--polarizations',
        type=nullable_list,
        nargs='+',
        help='Only process these polarizations (e.g. HH); default all',
    )
    parser.add_argument(
        '--subset',
        type=nullable_list,
        nargs='*',
        help='Optional WGS84 bounding box to process only (LON_MIN LAT_MIN LON_MAX LAT_MAX). '
        'To focus a quad-pol L0B, also pass --polarizations with a single transmit (e.g. HH HV)',
    )
    return parser


def parse_arguments(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse the command line with a parser from :func:`shared_parser`.

    Args:
        parser: The parser, with the workflow's own arguments added.

    Returns:
        The arguments, with polarizations as one list (e.g. ['HH', 'HV']) and subset as
        [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], each None when unset.
    """
    args = parser.parse_args()
    # Flatten the lists nullable_list makes.
    args.polarizations = [pol for sublist in args.polarizations or [] for pol in sublist] or None
    try:
        args.subset = parse_subset(args.subset)
    except ValueError as error:
        parser.error(str(error))
    return args

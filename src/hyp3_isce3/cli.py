"""Argument parsing shared by the HyP3 entry points."""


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

"""Make a GCOV or a GUNW straight from NISAR L0Bs: focus them into RSLCs, then run the RSLC workflow."""

import logging
from pathlib import Path

from hyp3lib.aws import upload_file_to_s3

from hyp3_isce3.cli import parse_focus_arguments
from hyp3_isce3.focus.process import process_focus
from hyp3_isce3.gcov.process import process_gcov
from hyp3_isce3.gunw.process import process_isce3
from hyp3_isce3.names import decode_name


log = logging.getLogger(__name__)


def process_focus_gcov(
    l0b_name: str,
    frame: int,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
    gpu: bool = True,
) -> Path:
    """Focus one frame of an L0B and make a GCOV from the RSLC.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.
        polarizations: Only focus these polarizations (e.g. ['HH']); None focuses every channel.
        subset: WGS84 bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] of the GCOV; None makes the whole frame.
        gpu: Focus on the GPU; False uses isce3's much slower CPU path. The GCOV always runs on the CPU.

    Returns:
        zip_path: Absolute path of the zip holding the GCOV h5 file and its runconfig.
    """
    # The RSLC h5 file sits beside the zip process_focus returns.
    rslc_path = process_focus(l0b_name, frame, polarizations, subset, gpu).with_suffix('.h5')
    log.info(f'Making a GCOV from {rslc_path.name}')
    return process_gcov(str(rslc_path), subset=subset)


def process_focus_gunw(
    l0b_names: list[str],
    frame: int,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
    gpu: bool = True,
) -> Path:
    """Focus one frame of two L0Bs and make a GUNW from the RSLCs.

    Args:
        l0b_names: Names of the two L0B granules, in either order.
        frame: Frame number to focus.
        polarizations: Only focus these polarizations (e.g. ['HH']); None focuses every channel.
        subset: WGS84 bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] of the GUNW; None makes the whole frame.
        gpu: Focus, and run the GUNW steps that can, on the GPU; False runs everything on the CPU.

    Returns:
        zip_path: Absolute path of the zip holding the GUNW h5 file and its runconfig.
    """
    # Checked before the focuses, which take hours for a whole frame.
    first, second = (decode_name(l0b_name, 'L0B') for l0b_name in l0b_names)
    if (first['track'], first['direction']) != (second['track'], second['direction']):
        raise ValueError(f'The L0Bs {l0b_names[0]} and {l0b_names[1]} are not on the same track and direction')

    # The earlier scene is the reference, whose size sets the GUNW's grids. Focus it first, so a subset too
    # small for a GUNW stops the run before either focus.
    reference, secondary = sorted(l0b_names, key=lambda l0b_name: decode_name(l0b_name, 'L0B')['start_time'])
    # The RSLC h5 file sits beside the zip process_focus returns.
    reference_rslc = process_focus(reference, frame, polarizations, subset, gpu, for_gunw=True).with_suffix('.h5')
    secondary_rslc = process_focus(secondary, frame, polarizations, subset, gpu).with_suffix('.h5')
    log.info(f'Making a GUNW from {reference_rslc.name} and {secondary_rslc.name}')
    return process_isce3(str(reference_rslc), str(secondary_rslc), subset=subset, gpu=gpu)


def main_gcov() -> None:
    """Entrypoint for the L0B to GCOV workflow (++process focus_gcov)."""
    args = parse_focus_arguments()
    product_file = process_focus_gcov(args.granules[0], args.frame, args.polarizations, args.subset, args.gpu)

    if args.bucket:
        upload_file_to_s3(product_file, args.bucket, args.bucket_prefix)


def main_gunw() -> None:
    """Entrypoint for the L0B pair to GUNW workflow (++process focus_gunw)."""
    args = parse_focus_arguments(l0b_count=2)
    product_file = process_focus_gunw(args.granules, args.frame, args.polarizations, args.subset, args.gpu)

    if args.bucket:
        upload_file_to_s3(product_file, args.bucket, args.bucket_prefix)

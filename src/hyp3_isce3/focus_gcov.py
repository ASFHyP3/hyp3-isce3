"""Focus a NISAR L0B into an RSLC and make a GCOV from it, in one run."""

import logging
from pathlib import Path

from hyp3lib.aws import upload_file_to_s3

from hyp3_isce3.cli import parse_focus_arguments
from hyp3_isce3.focus.process import process_focus
from hyp3_isce3.gcov.process import process_gcov


log = logging.getLogger(__name__)


def process_focus_gcov(
    l0b_name: str,
    frame: int,
    polarizations: list[str] | None = None,
    subset: list[float] | None = None,
    gpu: bool = True,
) -> Path:
    """Focus one frame of an L0B and make a GCOV from the RSLC.

    The RSLC stays in the focus's own folder, named for the L0B and frame. The GCOV is made in the current
    directory, so the GCOV's cropped RSLC, which has the same file name, does not overwrite it.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.
        polarizations: Only focus these polarizations (e.g. ['HH']); None focuses every channel.
        subset: WGS84 bounding box [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX] of the GCOV; None makes the whole frame.
        gpu: Focus on the GPU; False uses isce3's much slower CPU path. The GCOV always runs on the CPU.

    Returns:
        gcov_path: Absolute path of the GCOV h5 file.
    """
    # process_focus returns the path of the zip; the RSLC h5 file sits beside it.
    rslc_path = process_focus(l0b_name, frame, polarizations, subset, gpu).with_suffix('.h5')
    log.info(f'Making a GCOV from {rslc_path.name}')
    # The RSLC holds only the focused polarizations, and the GCOV takes every one it holds.
    return Path(process_gcov(str(rslc_path), subset=subset)).resolve()


def main() -> None:
    """Entrypoint for the L0B to GCOV workflow (++process focus_gcov)."""
    args = parse_focus_arguments()
    product_file = process_focus_gcov(args.granule, args.frame, args.polarizations, args.subset, args.gpu)

    if args.bucket:
        upload_file_to_s3(product_file, args.bucket, args.bucket_prefix)

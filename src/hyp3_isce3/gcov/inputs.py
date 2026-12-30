"""Find and prepare the RSLC a GCOV run reads, the steps no other workflow uses."""

import logging

import h5py
import numpy as np
import s3fs


log = logging.getLogger(__name__)


def determine_granule_uri_from_bucket(bucket: str, prefix: str) -> str:
    """Get the URI for a RSLC within a given bucket and bucket prefix.

    Args:
        bucket: AWS S3 bucket to search in.
        prefix: AWS s3 prefix within the bucket to search in.

    Returns: S3 URI of the granule
    """
    granule_folder = f's3://{bucket}/{prefix}'

    log.info(f'Looking for granule in {granule_folder}')

    s3_fs = s3fs.S3FileSystem(anon=False)
    matches = s3_fs.glob(f'{bucket}/{prefix.rstrip("/")}/*.h5')

    if not matches:
        raise FileNotFoundError(f'No H5 file found in s3://{bucket}/{prefix}')

    uri = f's3://{matches[0]}'

    log.info(f'Found granule at {uri}')

    return uri


def widen_exception_masks(rslc_path: str) -> None:
    """Rewrite the uint8 inputDataExceptionMask layers of an RSLC as uint16, in place.

    RSLCs from older releases (isce3 0.25.16, e.g. CRID P05023) store the mask as uint8. The pinned isce3's
    GCOV writer geocodes it with a uint16 fill value and fails on uint8. The old values become the low byte and
    the high byte (validity of each polarization) is set to 0xFF, as isce3's InSAR mask code reads a uint8 mask.

    Args:
        rslc_path: Path of the RSLC to change.
    """
    with h5py.File(rslc_path, 'r+') as rslc:
        swaths = rslc['science/LSAR/RSLC/swaths']
        for frequency in [name for name in swaths if name.startswith('frequency')]:
            old = swaths[frequency].get('inputDataExceptionMask')
            if old is None or old.dtype != np.uint8:
                continue
            values = old[()].astype(np.uint16) | 0xFF00
            # Keep the layout and attributes of the layer it replaces.
            layout = {'chunks': old.chunks, 'compression': old.compression, 'shuffle': old.shuffle}
            attributes = dict(old.attrs)
            del swaths[frequency]['inputDataExceptionMask']
            new = swaths[frequency].create_dataset('inputDataExceptionMask', data=values, **layout)
            new.attrs.update(attributes)
            log.info(f'Widened the uint8 inputDataExceptionMask of {frequency} to uint16.')

"""Tests of the GCOV workflow's own helpers."""

import h5py
import numpy as np

from hyp3_isce3.gcov.process import widen_exception_masks


def test_widen_exception_masks(tmp_path):
    # An RSLC from an older release stores the mask as uint8; here frequency B is already uint16.
    rslc_path = tmp_path / 'rslc.h5'
    old_values = np.array([[0, 2], [4, 255]], dtype=np.uint8)
    new_values = np.array([[0x0300, 0x0302]], dtype=np.uint16)
    with h5py.File(rslc_path, 'w') as rslc:
        swaths = rslc.create_group('science/LSAR/RSLC/swaths')
        old = swaths.create_dataset(
            'frequencyA/inputDataExceptionMask', data=old_values, chunks=(2, 2), compression='gzip'
        )
        old.attrs['units'] = np.bytes_('1')
        swaths.create_dataset('frequencyB/inputDataExceptionMask', data=new_values)

    widen_exception_masks(str(rslc_path))

    with h5py.File(rslc_path) as rslc:
        swaths = rslc['science/LSAR/RSLC/swaths']
        widened = swaths['frequencyA/inputDataExceptionMask']
        assert widened.dtype == np.uint16
        # The old values are the low byte; the high byte marks every polarization valid.
        np.testing.assert_array_equal(widened[()] & 0x00FF, old_values)
        np.testing.assert_array_equal(widened[()] >> 8, 0xFF)
        assert widened.attrs['units'] == np.bytes_('1')
        assert (widened.chunks, widened.compression) == ((2, 2), 'gzip')
        # A mask that is already uint16 is left as it is.
        np.testing.assert_array_equal(swaths['frequencyB/inputDataExceptionMask'][()], new_values)

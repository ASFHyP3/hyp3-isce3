"""Tests for the RSLC crop on a synthetic RSLC (hyp3_isce3.crop_rslc); the geo2rdr window solve needs a real orbit."""

import logging
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml
from pyproj import Transformer

from hyp3_isce3 import crop_rslc as crop_mod
from hyp3_isce3.crop_rslc import (
    _band,
    _check_epoch_alignment,
    _copy_attrs,
    _copy_except,
    _padded_slice,
    crop_rslc,
    crop_rslc_from_handle,
    geocode_subset_box,
    get_polarizations,
    write_skeleton,
)


_SWATHS = 'science/LSAR/RSLC/swaths'

# --- synthetic geometry -----------------------------------------------------
# Clean integer axes so np.searchsorted lands on exact indices.
N_LINES = 100  # full azimuth lines
N_RGA, N_RGB = 120, 15  # full range samples, freq A / B
SWATH_T = np.arange(N_LINES, dtype='f8')  # 0..99
SLANT_A = np.arange(N_RGA, dtype='f8')  # 0..119
SLANT_B = np.arange(N_RGB, dtype='f8') * 8.0  # 0,8,..,112 (coarse, like real B)
VALID_START, VALID_END = 10, 110  # validSamplesSubSwath1 row value

MARGIN = 4
# Radar-coord extent (az time 30-50 s, slant range 36-60 m) and the padded
# single-axis windows from _window_from_radar_coords:
#   az: searchsorted(SWATH_T,[30,50])=[30,50] -> +/-4 -> (26,54)
#   A : searchsorted(SLANT_A,[36,60])=[36,60] -> +/-4 -> (32,64)
AZ_LO, AZ_HI, RG_LO, RG_HI = 30.0, 50.0, 36.0, 60.0
# A crop-writer fixture window (the freqB slice here is arbitrary; crop_rslc just
# slices to whatever indices it is given).
EXPECTED_WINDOW = {'az': (26, 54), 'frequencyA': (32, 64), 'frequencyB': (4, 9)}
POLARIZATIONS = {'frequencyA': ['HH', 'HV'], 'frequencyB': ['HH', 'HV']}

# Cropped swath physical extent for EXPECTED_WINDOW: az SWATH_T[26..53]=26..53,
# range SLANT_A[32..63]=32..63. Epoch is 2025-01-01, so the restamped
# identification times are epoch + 26 s and + 53 s.
TIME_UNITS = 'seconds since 2025-01-01 00:00:00'
EXPECTED_START = '2025-01-01T00:00:26'
EXPECTED_END = '2025-01-01T00:00:53'

# geolocationGrid axes (coarse, like real products). The bracketed crop of the
# swath extent (az 26-53, range 32-63) onto these axes is indices [2:7] for both.
_GEOLOC = 'science/LSAR/RSLC/metadata/geolocationGrid'
N_H, N_AZG, N_RGG = 2, 10, 10
GRID_HEIGHTS = np.array([0.0, 1000.0])
GRID_AZ = np.arange(N_AZG, dtype='f8') * 10.0  # 0,10,..,90
GRID_RG = np.arange(N_RGG, dtype='f8') * 12.0  # 0,12,..,108
EXPECTED_GRID_SLICE = slice(2, 7)  # both axes bracket [lo, hi] to [2:7]


def _make_rslc(path):
    """Write a tiny but structurally-faithful synthetic RSLC."""
    with h5py.File(path, 'w') as f:
        f.attrs['mission_name'] = 'NISAR'  # root attr -> must be copied verbatim

        sw = f.create_group(_SWATHS)
        t = sw.create_dataset('zeroDopplerTime', data=SWATH_T)
        t.attrs['units'] = TIME_UNITS  # attr on a cropped axis -> must survive; also the epoch
        sw.create_dataset('zeroDopplerTimeSpacing', data=1.0)

        for fr, slant in (('frequencyA', SLANT_A), ('frequencyB', SLANT_B)):
            g = sw.create_group(fr)
            nrg = slant.size
            # Distinct per-(line,sample) values so slicing is verifiable.
            for k, pol in enumerate(('HH', 'HV')):
                img = (np.arange(N_LINES)[:, None] * 1000 + np.arange(nrg)[None, :] + k * 0.5j).astype('c8')
                g.create_dataset(pol, data=img, chunks=(8, min(8, nrg)), compression='gzip')
            # Image-shaped exception mask with per-(line,sample) values so its crop is verifiable.
            exc = (np.arange(N_LINES)[:, None] * 7 + np.arange(nrg)[None, :]) % 251
            g.create_dataset('inputDataExceptionMask', data=exc.astype('u1'))
            g.create_dataset('slantRange', data=slant)
            g.create_dataset('slantRangeSpacing', data=float(slant[1] - slant[0]))
            vs = np.tile([VALID_START, VALID_END], (N_LINES, 1)).astype('u4')
            g.create_dataset('validSamplesSubSwath1', data=vs)
            g.create_dataset('listOfPolarizations', data=np.array([b'HH', b'HV']))

        # geolocationGrid: own coarse axes + 3-D [height, az, range] coordinate layers.
        gl = f.create_group(_GEOLOC)
        gl.create_dataset('heightAboveEllipsoid', data=GRID_HEIGHTS)
        gl.create_dataset('zeroDopplerTime', data=GRID_AZ)
        gl.create_dataset('slantRange', data=GRID_RG)
        coord = np.broadcast_to(GRID_AZ[None, :, None] + GRID_RG[None, None, :], (N_H, N_AZG, N_RGG))
        gl.create_dataset('coordinateX', data=coord.copy())
        gl.create_dataset('coordinateY', data=coord.copy())
        gl.create_dataset('epsg', data=np.int32(4326))

        # identification times + footprint -> must be restamped to the cropped extent.
        ident = f.create_group('science/LSAR/identification')
        ident.create_dataset('zeroDopplerStartTime', data=np.bytes_('2025-01-01T00:00:00'))
        full = ident.create_dataset('isFullFrame', data=np.bytes_('True'))
        full.attrs['frameCoveragePercentage'] = 98.1
        ident.create_dataset('zeroDopplerEndTime', data=np.bytes_('2025-01-01T00:01:39'))
        ident.create_dataset(
            'boundingPolygon', data=np.bytes_('POLYGON ((-180 -90, 180 -90, 180 90, -180 90, -180 -90))')
        )

        # processingInformation/parameters: own grid axes, a 1-D az layer, a non-grid
        # 1-D array, and a nested per-frequency cube -> grid pieces cropped, rest kept.
        pp = f.create_group('science/LSAR/RSLC/metadata/processingInformation/parameters')
        pp.create_dataset('zeroDopplerTime', data=GRID_AZ)
        pp.create_dataset('slantRange', data=GRID_RG)
        pp.create_dataset('referenceTerrainHeight', data=np.arange(N_AZG, dtype='f4'))  # az-indexed
        pp.create_dataset('rangeChirpWeighting', data=np.ones(8, dtype='f4'))  # not az/range -> verbatim
        fa = pp.create_group('frequencyA')
        fa.create_dataset('zeroDopplerTime', data=GRID_AZ)
        fa.create_dataset('slantRange', data=GRID_RG)
        fa.create_dataset('dopplerCentroid', data=np.outer(GRID_AZ, GRID_RG))  # (az, range)

        # A metadata dataset on no cropped axis -> must be copied byte-for-byte.
        orb = f.create_dataset(
            'science/LSAR/RSLC/metadata/orbit/position', data=np.arange(15, dtype='f8').reshape(5, 3)
        )
        orb.attrs['description'] = 'ECEF position'


@pytest.fixture
def rslc_h5(tmp_path):
    path = tmp_path / 'synthetic_rslc.h5'
    _make_rslc(path)
    return path


class TestWindowMath:
    """The pure extent -> padded index slice logic, isce3-free."""

    def test_az_and_range_windows_match_hand_derived(self):
        assert _padded_slice(SWATH_T, AZ_LO, AZ_HI, MARGIN) == (26, 54)
        assert _padded_slice(SLANT_A, RG_LO, RG_HI, MARGIN) == (32, 64)

    def test_partial_overlap_is_clamped(self):
        # Extent starts before the axis -> low bound clamps to 0.
        assert _padded_slice(SLANT_A, -50.0, RG_HI, MARGIN)[0] == 0

    def test_no_overlap_raises(self):
        # Extent entirely past the end of the axis.
        with pytest.raises(ValueError, match='does not overlap'):
            _padded_slice(SWATH_T, 1e6, 2e6, MARGIN)

    def test_non_monotonic_axis_raises(self):
        # searchsorted would silently return garbage on an unsorted axis.
        with pytest.raises(ValueError, match='increasing'):
            _padded_slice(np.array([0.0, 2.0, 1.0, 3.0]), 0.0, 3.0, MARGIN)


class TestAoiToRadarWindow:
    """The window solve with the geo2rdr corner solve stubbed: snap-to-looks and overrun warning."""

    @staticmethod
    def _stub_slc(rslc_h5):
        # Only the attributes aoi_to_radar_window touches; geo2rdr is stubbed so the
        # radar grid just needs a sensing_start matching the swath epoch (SWATH_T[0]=0).
        return SimpleNamespace(
            getRadarGrid=lambda freq: SimpleNamespace(sensing_start=0.0),
            getOrbit=lambda: None,
            frequencies=['A', 'B'],
            filename=str(rslc_h5),
        )

    def test_window_start_floored_to_looks(self, rslc_h5, monkeypatch):
        # Corners -> az 30-50, range 36-60 -> padded (26,54)/(32,64). az floors to a
        # multiple of 16 -> 16. frequencyA's start must be a multiple of 7 that is also a
        # frequencyB sample (every 8th) whose B index is a multiple of 7, i.e. a multiple of 56 -> 0.
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [36.0, 36.0, 60.0, 60.0])
        )
        window = crop_mod.aoi_to_radar_window(
            self._stub_slc(rslc_h5), [0.0, 0.0, 1.0, 1.0], '', margin=MARGIN, az_looks=16, rg_looks=7
        )
        assert window['az'] == (16, 54)
        assert window['frequencyA'] == (0, 64)
        # frequencyB starts with frequencyA (slant 0) and ends at its last sample inside A (slant 56 <= 63).
        assert window['frequencyB'] == (0, 8)

    def test_looks_of_one_is_no_snap(self, rslc_h5, monkeypatch):
        # With looks of 1 only the band alignment applies: 32 is already a frequencyB sample (B index 4).
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [36.0, 36.0, 60.0, 60.0])
        )
        window = crop_mod.aoi_to_radar_window(
            self._stub_slc(rslc_h5), [0.0, 0.0, 1.0, 1.0], '', margin=MARGIN, az_looks=1, rg_looks=1
        )
        assert window['az'] == (26, 54) and window['frequencyA'] == (32, 64)
        assert window['frequencyB'] == (4, 8)

    def test_no_frequency_a_windows_on_frequency_b(self, rslc_h5, monkeypatch):
        # A mode 0005 RSLC has only frequencyB, so the window is solved on that band alone.
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [36.0, 36.0, 60.0, 60.0])
        )
        slc = self._stub_slc(rslc_h5)
        slc.frequencies = ['B']
        window = crop_mod.aoi_to_radar_window(slc, [0.0, 0.0, 1.0, 1.0], '', margin=1, az_looks=1, rg_looks=1)
        assert set(window) == {'az', 'frequencyB'}
        # The window holds the AOI's slant range span (36 to 60 m) on frequencyB's own samples.
        p0, p1 = window['frequencyB']
        assert SLANT_B[p0] <= 36.0 and SLANT_B[p1 - 1] >= 60.0

    def test_band_windows_start_at_same_slant_range(self, rslc_h5, monkeypatch):
        # The split-band ionosphere step needs each band to start at the same slant range.
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [36.0, 36.0, 60.0, 60.0])
        )
        for rg_looks in (1, 3, 7):
            window = crop_mod.aoi_to_radar_window(
                self._stub_slc(rslc_h5), [0.0, 0.0, 1.0, 1.0], '', margin=MARGIN, az_looks=1, rg_looks=rg_looks
            )
            (pa0, pa1), (pb0, pb1) = window['frequencyA'], window['frequencyB']
            assert SLANT_A[pa0] == SLANT_B[pb0]
            # frequencyB ends inside frequencyA's span, so no decimated offsets are padded.
            assert SLANT_B[pb1 - 1] <= SLANT_A[pa1 - 1]
            assert pa0 % rg_looks == 0 and pb0 % rg_looks == 0

    def test_frequency_b_uses_its_own_looks(self, rslc_h5, monkeypatch):
        # frequencyB's start must be a multiple of rg_looks_b (its unwrap looks), not rg_looks.
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [36.0, 36.0, 60.0, 60.0])
        )
        window = crop_mod.aoi_to_radar_window(
            self._stub_slc(rslc_h5), [0.0, 0.0, 1.0, 1.0], '', margin=MARGIN, az_looks=1, rg_looks=1, rg_looks_b=3
        )
        # A start floors from 32 to 24, the first sample whose B index (3) is a multiple of 3.
        assert window['frequencyA'] == (24, 64)
        assert window['frequencyB'] == (3, 8)

    def test_overrun_warns(self, rslc_h5, monkeypatch, caplog):
        # Range extent reaches below the swath start -> clamped, with a warning.
        monkeypatch.setattr(
            crop_mod, 'solve_aoi_corners', lambda *a, **k: ([30.0, 30.0, 50.0, 50.0], [-10.0, -10.0, 60.0, 60.0])
        )
        with caplog.at_level(logging.WARNING):
            crop_mod.aoi_to_radar_window(
                self._stub_slc(rslc_h5), [0.0, 0.0, 1.0, 1.0], '', margin=MARGIN, az_looks=16, rg_looks=7
            )
        assert 'extends past the swath' in caplog.text


class TestNestedBandWindow:
    """Aligning a coarse side band's window to the main band's, isce3-free."""

    def test_offset_side_grid(self):
        # Side band starting 2 main samples in: aligned starts sit 2 + 8k into the main band.
        slant_side = SLANT_A[2::8]
        (pa0, pa1), (pb0, pb1) = crop_mod._nested_band_window(SLANT_A, slant_side, 40, 64, 1, 1)
        assert (pa0, pb0) == (34, 4) and slant_side[pb0] == SLANT_A[pa0]
        assert slant_side[pb1 - 1] <= SLANT_A[pa1 - 1]

    def test_separate_band_looks(self):
        # Main start a multiple of 2 and side start a multiple of 3 -> main start a multiple of 24.
        (pa0, _), (pb0, _) = crop_mod._nested_band_window(SLANT_A, SLANT_B, 60, 64, 2, 3)
        assert (pa0, pb0) == (48, 6) and SLANT_B[pb0] == SLANT_A[pa0]

    def test_side_not_on_main_grid_raises(self):
        # A side band shifted half a main sample can never share a start.
        with pytest.raises(ValueError, match='not on the frequencyA range grid'):
            crop_mod._nested_band_window(SLANT_A, SLANT_B + 0.5, 32, 64, 1, 1)


class TestCropRslc:
    def test_shapes_and_axes(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        a0, a1 = EXPECTED_WINDOW['az']
        with h5py.File(dst, 'r') as f:
            # Shared azimuth axis sliced once.
            assert f[f'{_SWATHS}/zeroDopplerTime'].shape == (a1 - a0,)
            np.testing.assert_array_equal(f[f'{_SWATHS}/zeroDopplerTime'][()], SWATH_T[a0:a1])
            for fr, slant in (('frequencyA', SLANT_A), ('frequencyB', SLANT_B)):
                p0, p1 = EXPECTED_WINDOW[fr]
                assert f[f'{_SWATHS}/{fr}/HH'].shape == (a1 - a0, p1 - p0)
                assert f[f'{_SWATHS}/{fr}/HV'].shape == (a1 - a0, p1 - p0)
                np.testing.assert_array_equal(f[f'{_SWATHS}/{fr}/slantRange'][()], slant[p0:p1])

    def test_image_content_is_the_window(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        a0, a1 = EXPECTED_WINDOW['az']
        p0, p1 = EXPECTED_WINDOW['frequencyA']
        with h5py.File(rslc_h5, 'r') as src, h5py.File(dst, 'r') as out:
            expect = src[f'{_SWATHS}/frequencyA/HH'][a0:a1, p0:p1]
            np.testing.assert_array_equal(out[f'{_SWATHS}/frequencyA/HH'][()], expect)

    def test_window_without_frequency_a(self, rslc_h5, tmp_path):
        # A frequencyB-only window (mode 0005) crops that band and stamps the footprint from its range extent.
        dst = tmp_path / 'out.h5'
        # Such an RSLC has no frequencyA group at all.
        with h5py.File(rslc_h5, 'a') as rslc:
            del rslc[f'{_SWATHS}/frequencyA']
        window = {'az': EXPECTED_WINDOW['az'], 'frequencyB': EXPECTED_WINDOW['frequencyB']}
        crop_rslc(rslc_h5, dst, window, {'frequencyB': ['HH']})
        (a0, a1), (p0, p1) = window['az'], window['frequencyB']
        with h5py.File(rslc_h5, 'r') as src, h5py.File(dst, 'r') as out:
            expect = src[f'{_SWATHS}/frequencyB/HH'][a0:a1, p0:p1]
            np.testing.assert_array_equal(out[f'{_SWATHS}/frequencyB/HH'][()], expect)
            assert out['science/LSAR/identification/boundingPolygon'][()].decode().startswith('POLYGON')

    def test_exception_mask_is_the_window(self, rslc_h5, tmp_path):
        # isce3 reads inputDataExceptionMask at the image's (line, sample), so it must be cropped with it.
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        a0, a1 = EXPECTED_WINDOW['az']
        with h5py.File(rslc_h5, 'r') as src, h5py.File(dst, 'r') as out:
            for fr in ('frequencyA', 'frequencyB'):
                p0, p1 = EXPECTED_WINDOW[fr]
                expect = src[f'{_SWATHS}/{fr}/inputDataExceptionMask'][a0:a1, p0:p1]
                np.testing.assert_array_equal(out[f'{_SWATHS}/{fr}/inputDataExceptionMask'][()], expect)

    def test_valid_samples_shifted_and_clipped(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        a0, a1 = EXPECTED_WINDOW['az']
        p0, p1 = EXPECTED_WINDOW['frequencyA']
        with h5py.File(dst, 'r') as f:
            vs = f[f'{_SWATHS}/frequencyA/validSamplesSubSwath1'][()]
        assert vs.shape == (a1 - a0, 2)
        # start = clip(10 - 32, 0, 32) = 0 ; end = clip(110 - 32, 0, 32) = 32
        expect = np.clip(np.array([VALID_START, VALID_END]) - p0, 0, p1 - p0)
        np.testing.assert_array_equal(vs[0], expect)
        assert (vs == expect).all()

    def test_metadata_and_attrs_copied_verbatim(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(rslc_h5, 'r') as src, h5py.File(dst, 'r') as out:
            # Root attribute preserved.
            assert out.attrs['mission_name'] == src.attrs['mission_name']
            # Uncropped metadata dataset copied byte-for-byte, with its attrs.
            o = out['science/LSAR/RSLC/metadata/orbit/position']
            np.testing.assert_array_equal(o[()], src['science/LSAR/RSLC/metadata/orbit/position'][()])
            assert o.attrs['description'] == 'ECEF position'
            # Attribute on a cropped axis survives.
            assert out[f'{_SWATHS}/zeroDopplerTime'].attrs['units'] == TIME_UNITS

    def test_image_compression_preserved(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(dst, 'r') as f:
            ds = f[f'{_SWATHS}/frequencyA/HH']
            assert ds.compression == 'gzip'
            assert ds.chunks is not None

    def test_geolocation_grid_copied_verbatim(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(dst, 'r') as f:
            # Copied whole -- the workflow interpolates it and the GUNW regenerates its own cube.
            np.testing.assert_array_equal(f[f'{_GEOLOC}/zeroDopplerTime'][()], GRID_AZ)
            np.testing.assert_array_equal(f[f'{_GEOLOC}/slantRange'][()], GRID_RG)
            assert f[f'{_GEOLOC}/coordinateX'].shape == (N_H, N_AZG, N_RGG)
            np.testing.assert_array_equal(f[f'{_GEOLOC}/heightAboveEllipsoid'][()], GRID_HEIGHTS)
            assert f[f'{_GEOLOC}/epsg'][()] == 4326

    def test_identification_times_restamped(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(dst, 'r') as f:
            assert f['science/LSAR/identification/zeroDopplerStartTime'][()].decode() == EXPECTED_START
            assert f['science/LSAR/identification/zeroDopplerEndTime'][()].decode() == EXPECTED_END

    def test_processing_parameters_copied_verbatim(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        pp = 'science/LSAR/RSLC/metadata/processingInformation/parameters'
        with h5py.File(dst, 'r') as f:
            # The whole parameters group (incl. dopplerCentroid, referenceTerrainHeight) is copied as is.
            np.testing.assert_array_equal(f[f'{pp}/zeroDopplerTime'][()], GRID_AZ)
            np.testing.assert_array_equal(f[f'{pp}/slantRange'][()], GRID_RG)
            assert f[f'{pp}/referenceTerrainHeight'].shape == (N_AZG,)
            assert f[f'{pp}/frequencyA/dopplerCentroid'].shape == (N_AZG, N_RGG)
            assert f[f'{pp}/rangeChirpWeighting'].shape == (8,)

    def test_marked_not_full_frame(self, rslc_h5, tmp_path):
        # The InSAR writers copy isFullFrame into every product; a crop must say False.
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(dst, 'r') as f:
            flag = f['science/LSAR/identification/isFullFrame']
            assert flag[()] == b'False'
            assert flag.attrs['frameCoveragePercentage'] == 98.1

    def test_bounding_polygon_recomputed(self, rslc_h5, tmp_path):
        dst = tmp_path / 'out.h5'
        crop_rslc(rslc_h5, dst, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(dst, 'r') as f:
            wkt = f['science/LSAR/identification/boundingPolygon'][()].decode()
        assert wkt.startswith('POLYGON ((') and '-180' not in wkt  # full-scene placeholder replaced
        # Cropped geolocationGrid corners ([2:7] on both axes), coordinate = GRID_AZ + GRID_RG.
        assert '44.000000 44.000000' in wkt  # (az 20, rg 24)
        assert '132.000000 132.000000' in wkt  # (az 60, rg 72)


class TestBand:
    def test_returns_lsar(self, tmp_path):
        path = tmp_path / 'b.h5'
        with h5py.File(path, 'w') as f:
            f.create_group('science/LSAR/RSLC')
        with h5py.File(path, 'r') as f:
            assert _band(f) == 'LSAR'

    def test_returns_ssar(self, tmp_path):
        path = tmp_path / 'b.h5'
        with h5py.File(path, 'w') as f:
            f.create_group('science/SSAR/RSLC')
        with h5py.File(path, 'r') as f:
            assert _band(f) == 'SSAR'

    def test_no_rslc_band_raises(self, tmp_path):
        path = tmp_path / 'b.h5'
        with h5py.File(path, 'w') as f:
            f.create_group('science/LSAR/GCOV')  # a band group, but not RSLC
        with h5py.File(path, 'r') as f, pytest.raises(ValueError, match='No RSLC band'):
            _band(f)


class TestPaddedSliceBracket:
    """``_padded_slice`` with margin=1 is the one-node-outside bracket used for the footprint."""

    def test_brackets_extent_one_node_outside(self):
        axis = np.arange(10, dtype='f8') * 10.0  # 0, 10, ..., 90
        # searchsorted(26)=3 -> 2 ; searchsorted(53)=6 -> 7
        assert _padded_slice(axis, 26.0, 53.0, margin=1) == (2, 7)

    def test_clamps_to_axis_bounds(self):
        axis = np.arange(10, dtype='f8') * 10.0
        assert _padded_slice(axis, -10.0, 1000.0, margin=1) == (0, 10)


class TestEpochAlignment:
    def test_aligned_ok(self):
        # sensing_start == swath_t[0] -> no raise.
        _check_epoch_alignment(SimpleNamespace(sensing_start=0.0), np.arange(100, dtype='f8'))

    def test_within_half_sample_ok(self):
        # Offset below half an azimuth sample (spacing 1.0) -> no raise.
        _check_epoch_alignment(SimpleNamespace(sensing_start=0.4), np.arange(100, dtype='f8'))

    def test_misaligned_raises(self):
        with pytest.raises(RuntimeError, match='epoch'):
            _check_epoch_alignment(SimpleNamespace(sensing_start=5.0), np.arange(100, dtype='f8'))


class TestGetPolarizations:
    def test_maps_each_frequency_to_its_pols(self):
        slc = SimpleNamespace(frequencies=['A', 'B'], polarizations={'A': ['HH', 'HV'], 'B': ['VV']})
        assert get_polarizations(slc) == {'frequencyA': ['HH', 'HV'], 'frequencyB': ['VV']}


def test_copy_attrs(tmp_path):
    path = tmp_path / 'a.h5'
    with h5py.File(path, 'w') as f:
        src = f.create_dataset('src', data=[1, 2, 3])
        src.attrs['units'] = 'meters'
        src.attrs['scale'] = 2.0
        dst = f.create_dataset('dst', data=[0])
        _copy_attrs(src, dst)
        assert dst.attrs['units'] == 'meters'
        assert dst.attrs['scale'] == 2.0


def test_copy_except_skips_subtree(tmp_path):
    src_path, dst_path = tmp_path / 'src.h5', tmp_path / 'dst.h5'
    with h5py.File(src_path, 'w') as f:
        f.attrs['mission'] = 'NISAR'  # root attr -> copied
        f.create_dataset('a/keep', data=[1, 2])  # sibling of the skipped subtree
        f.create_dataset('a/drop/x', data=[9])  # inside the skipped subtree
        f.create_dataset('top', data=[7])  # unrelated branch
    with h5py.File(src_path, 'r') as src, h5py.File(dst_path, 'w') as dst:
        _copy_except(src, dst, {'a/drop'})
    with h5py.File(dst_path, 'r') as out:
        assert out.attrs['mission'] == 'NISAR'
        assert 'a' in out  # ancestor of the skipped path is still created
        assert 'a/keep' in out  # sibling copied verbatim
        assert 'top' in out  # unrelated branch copied wholesale
        assert 'a/drop' not in out  # skipped subtree left for the caller to fill


class TestCropFromHandle:
    """crop_rslc_from_handle (the streaming entry point) must match crop_rslc exactly.

    The streaming crop hands this an open remote handle instead of a path; here we
    pass an open local handle and require byte-for-byte the same output as the
    path-based crop, since only the source transport differs.
    """

    def test_matches_path_based_crop(self, rslc_h5, tmp_path):
        via_path = tmp_path / 'via_path.h5'
        via_handle = tmp_path / 'via_handle.h5'
        crop_rslc(rslc_h5, via_path, EXPECTED_WINDOW, POLARIZATIONS)
        with h5py.File(rslc_h5, 'r') as src:
            crop_rslc_from_handle(src, via_handle, EXPECTED_WINDOW, POLARIZATIONS)

        def datasets(h5):
            out: dict = {}
            h5.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
            return out

        with h5py.File(via_path, 'r') as a, h5py.File(via_handle, 'r') as b:
            da, db = datasets(a), datasets(b)
        assert set(da) == set(db)
        for name in da:
            np.testing.assert_array_equal(da[name], db[name], err_msg=name)


class TestWriteSkeleton:
    """write_skeleton: full metadata copy, image datasets present but empty."""

    def test_images_present_but_empty(self, rslc_h5, tmp_path):
        skel = tmp_path / 'skeleton.h5'
        with h5py.File(rslc_h5, 'r') as src:
            write_skeleton(src, skel)
        with h5py.File(rslc_h5, 'r') as src, h5py.File(skel, 'r') as out:
            for fr in ('frequencyA', 'frequencyB'):
                for pol in ('HH', 'HV'):
                    s, o = src[f'{_SWATHS}/{fr}/{pol}'], out[f'{_SWATHS}/{fr}/{pol}']
                    # Same shape/dtype/layout so the path-based readers see a real grid...
                    assert o.shape == s.shape and o.dtype == s.dtype
                    assert o.chunks == s.chunks and o.compression == s.compression
                    # ...but no pixels were written (unallocated chunks read as the 0 fill value).
                    assert not np.any(o[()])

    def test_axes_and_metadata_copied_verbatim(self, rslc_h5, tmp_path):
        skel = tmp_path / 'skeleton.h5'
        with h5py.File(rslc_h5, 'r') as src:
            write_skeleton(src, skel)
        with h5py.File(rslc_h5, 'r') as src, h5py.File(skel, 'r') as out:
            # Swath coordinate axes the window solve reads.
            np.testing.assert_array_equal(out[f'{_SWATHS}/zeroDopplerTime'][()], SWATH_T)
            np.testing.assert_array_equal(out[f'{_SWATHS}/frequencyA/slantRange'][()], SLANT_A)
            # validSamples and non-image swath datasets preserved.
            assert out[f'{_SWATHS}/frequencyA/validSamplesSubSwath1'].shape == (N_LINES, 2)
            # Out-of-swath metadata and root attrs copied byte-for-byte.
            assert out.attrs['mission_name'] == src.attrs['mission_name']
            np.testing.assert_array_equal(
                out['science/LSAR/RSLC/metadata/orbit/position'][()],
                src['science/LSAR/RSLC/metadata/orbit/position'][()],
            )
            np.testing.assert_array_equal(out[f'{_GEOLOC}/coordinateX'][()], src[f'{_GEOLOC}/coordinateX'][()])

    def test_skeleton_is_small(self, rslc_h5, tmp_path):
        # The skeleton must not carry the image pixels (the whole point of streaming).
        skel = tmp_path / 'skeleton.h5'
        with h5py.File(rslc_h5, 'r') as src:
            write_skeleton(src, skel)
        assert skel.stat().st_size < rslc_h5.stat().st_size


def _geocode_template(epsg=32637, ax=604080.0, ay=1588320.0, posting=80):
    geocode = {
        'output_epsg': epsg,
        'top_left': {'x_abs': ax, 'y_abs': ay},
        'output_posting': {'A': {'x_posting': posting, 'y_posting': posting}},
    }
    return {'runconfig': {'groups': {'processing': {'geocode': geocode}}}}


def test_geocode_subset_box():
    rc = _geocode_template()  # EPSG 32637, anchor (604080, 1588320), 80 m posting
    # Erta Ale AOI -> UTM zone 37N; its reprojected corners land off the 80 m lattice.
    aoi = [40.55, 13.46, 40.78, 13.65]
    xmin, ymin, xmax, ymax = geocode_subset_box(aoi, 32637, rc)
    # Every corner is congruent to the anchor modulo the posting (same grid as a full-frame run).
    assert (xmin - 604080.0) % 80 == 0
    assert (xmax - 604080.0) % 80 == 0
    assert (ymin - 1588320.0) % 80 == 0
    assert (ymax - 1588320.0) % 80 == 0
    # The snapped box is valid and only ever grows outward past the raw reprojected AOI.
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:32637', always_xy=True)
    rxmin, rymin, rxmax, rymax = transformer.transform_bounds(aoi[0], aoi[1], aoi[2], aoi[3])
    assert xmin <= rxmin and xmax >= rxmax
    assert ymin <= rymin and ymax >= rymax


def test_geocode_subset_box_snaps_to_coarsest_frequency():
    # A GCOV template posts frequency A finer than B (10 m and 80 m here, from a production 40 MHz GCOV).
    rc = _geocode_template(epsg=32615, ax=312480.0, ay=4883040.0, posting=10)
    rc['runconfig']['groups']['processing']['geocode']['output_posting']['B'] = {'x_posting': 80, 'y_posting': 80}
    xmin, ymin, xmax, ymax = geocode_subset_box([-93.60, 42.00, -93.40, 42.15], 32615, rc)
    # Every corner is on the 80 m lattice, so both frequencies share the full-frame grid.
    assert (xmin - 312480.0) % 80 == 0
    assert (xmax - 312480.0) % 80 == 0
    assert (ymin - 4883040.0) % 80 == 0
    assert (ymax - 4883040.0) % 80 == 0


def test_geocode_subset_box_epsg_mismatch():
    rc = _geocode_template(epsg=32636)  # template projection != requested EPSG below
    aoi = [40.55, 13.46, 40.78, 13.65]
    # Mismatched projection: the anchor is in a different CRS, so the box is reprojected but
    # left un-snapped (returned as the raw transform_bounds result in the requested EPSG).
    box = geocode_subset_box(aoi, 32637, rc)
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:32637', always_xy=True)
    assert box == transformer.transform_bounds(aoi[0], aoi[1], aoi[2], aoi[3])


def test_geocode_subset_box_fallback_runconfig():
    # The shipped fallback runconfig has a blank output_epsg, so the box is reprojected but not snapped.
    fallback = Path(crop_mod.__file__).parent / 'schemas' / 'gunw_40MHz_solid_earth.yaml'
    aoi = [40.55, 13.46, 40.78, 13.65]
    box = geocode_subset_box(aoi, 32637, yaml.safe_load(fallback.read_text()))
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:32637', always_xy=True)
    assert box == transformer.transform_bounds(aoi[0], aoi[1], aoi[2], aoi[3])


def test_local_rslc_is_its_own_skeleton(tmp_path):
    local = tmp_path / 'NISAR_L1_OD_RSLC_local.h5'
    with h5py.File(local, 'w') as f:
        f['science/LSAR/identification/granuleId'] = b'NISAR_L1_OD_RSLC_local'
    assert crop_mod.stream_skeleton(str(local)) == local
    with crop_mod.open_remote_rslc(str(local)) as f:
        assert f['science/LSAR/identification/granuleId'][()] == b'NISAR_L1_OD_RSLC_local'


def test_crop_streamed_names_a_local_crop_by_its_file_stem(tmp_path, monkeypatch):
    # The crop of a local RSLC goes in the run folder under the file's own name, not beside the source.
    source = tmp_path / 'source' / 'NISAR_L1_OD_RSLC_local.h5'
    source.parent.mkdir()
    with h5py.File(source, 'w') as f:
        f['science/LSAR/identification/granuleId'] = b'NISAR_L1_OD_RSLC_local'
    written: dict = {}
    monkeypatch.setattr(crop_mod, 'SLC', lambda hdf5file: None)
    monkeypatch.setattr(crop_mod, 'aoi_to_radar_window', lambda *args, **looks: 'window')
    monkeypatch.setattr(crop_mod, 'get_polarizations', lambda slc: {'frequencyA': ['HH', 'HV'], 'frequencyB': ['HH']})
    monkeypatch.setattr(crop_mod, 'find_rslc', lambda name: pytest.fail('searched CMR for a local file'))
    monkeypatch.setattr(
        crop_mod, 'crop_rslc_from_handle', lambda src, dst, window, keep: written.update(src=src.filename, keep=keep)
    )
    monkeypatch.chdir(tmp_path)

    out = crop_mod.crop_streamed(
        str(source), str(source), [0, 0, 1, 1], 'dem.tif', az_looks=1, rg_looks=1, polarizations=['HH']
    )
    assert out == 'NISAR_L1_OD_RSLC_local.h5'
    # It is read from the local file, and holds only the polarizations asked for.
    assert written == {'src': str(source), 'keep': {'frequencyA': ['HH'], 'frequencyB': ['HH']}}

    # Limited to one frequency, the other band keeps no images.
    crop_mod.crop_streamed(str(source), str(source), [0, 0, 1, 1], 'dem.tif', az_looks=1, rg_looks=1, frequency='B')
    assert written['keep'] == {'frequencyA': [], 'frequencyB': ['HH']}


@pytest.mark.parametrize(
    'lon,lat,epsg',
    [(40.7, 13.6, 32637), (-106.9, 38.9, 32613), (-70.6, -33.4, 32719), (166.7, -77.8, 32758)],
)
def test_get_epsg_code_is_the_utm_zone_of_the_frame_center(monkeypatch, lon, lat, epsg):
    from shapely.geometry import box

    frame = box(lon - 1, lat - 1, lon + 1, lat + 1)
    monkeypatch.setattr(crop_mod.stage_dem, 'determine_polygon', lambda path, bbox, bbox_epsg: (frame, None))
    assert crop_mod.get_epsg_code('unused.h5') == epsg

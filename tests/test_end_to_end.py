"""Slow end-to-end GUNW, focus and GCOV runs, skipped unless asked for with pytest -m asf, stored or weekly."""

import os
import random
import re
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import earthaccess
import h5py
import isce3
import numpy as np
import pytest
import yaml

from hyp3_isce3.focus import process as focus_process
from hyp3_isce3.focus_products import process_focus_gcov, process_focus_gunw
from hyp3_isce3.gcov import process as gcov_process
from hyp3_isce3.gunw import process
from hyp3_isce3.names import decode_name
from hyp3_isce3.search import search_nisar


ERTA_ALE = [
    'NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001',
    'NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_20251204T024653_X05007_N_F_J_001',
]
ERTA_ALE_SUBSET = [40.55, 13.46, 40.78, 13.65]
# The README focus example over Cerro Prieto, with a 0.01 degree (about 1 km) box so a CPU focus stays short.
CERRO_PRIETO_L0B = 'NISAR_L0_PR_RRSD_004_085_D_156S_20251104T023255_20251104T023345_P05023_F_J_001'
# The next pass, 12 days later.
CERRO_PRIETO_SECOND_L0B = 'NISAR_L0_PR_RRSD_005_085_D_156S_20251116T023255_20251116T023345_P05023_F_J_001'
CERRO_PRIETO_FRAME = 72
CERRO_PRIETO_SUBSET = [-115.23, 32.40, -115.22, 32.41]
# Row crops in Story County, Iowa at full canopy (13 August), where fields stand apart in HH and HV.
STORY_COUNTY = 'NISAR_L1_PR_RSLC_028_004_A_023_4005_DHDH_A_20260813T111408_20260813T111441_P05023_N_F_J_001'
STORY_COUNTY_SUBSET = [-93.60, 42.00, -93.40, 42.15]
# Focus on the GPU when this isce3 build has one, else on the CPU.
GPU = hasattr(isce3, 'cuda')
# Where the stored inputs and the saved product live: <bucket>/<prefix>.
STORED_DATA = os.environ.get(
    'HYP3_ISCE3_TEST_DATA', 'hoppinen-nisar-swe-focus-245014313524/hyp3-isce3-test-data/erta_ale'
)


# A server error from ASF, which means ASF is down rather than our code being wrong.
ASF_DOWN = re.compile(r'\b50[234]\b[^\n]*?(earthdata|asf)[^\n]*', re.IGNORECASE)


@contextmanager
def skip_if_asf_down():
    """Skip the test, with a warning on GitHub, when it fails on an ASF server error."""
    try:
        yield
    except Exception as error:
        # Search the error and its causes: a download failing in a worker process arrives as its traceback text.
        messages = []
        cause: BaseException | None = error
        while cause is not None:
            messages.append(str(cause))
            cause = cause.__cause__ or cause.__context__
        match = ASF_DOWN.search('\n'.join(messages))
        if match is None:
            raise
        # The warning shows on the run's summary page; the check itself passes as skipped.
        if os.environ.get('GITHUB_ACTIONS'):
            print(f'::warning title=ASF unavailable::{match.group(0)}')
        pytest.skip(f'ASF server error: {match.group(0)}')


def check_gunw(zip_path: Path) -> Path:
    """Check the zip holds the product and its runconfig, and every unwrapped layer has usable values."""
    gunw_path = zip_path.with_suffix('.h5')
    with zipfile.ZipFile(zip_path) as product_zip:
        assert sorted(product_zip.namelist()) == [gunw_path.name, zip_path.with_suffix('.rc.yaml').name]
    with h5py.File(gunw_path) as gunw:
        grids = gunw['science/LSAR/GUNW/grids']
        for frequency in grids:
            unwrapped = grids[frequency]['unwrappedInterferogram']
            polarizations = [name for name in unwrapped if isinstance(unwrapped[name], h5py.Group)]
            assert polarizations
            for polarization in polarizations:
                phase = unwrapped[polarization]['unwrappedPhase'][()]
                coherence = unwrapped[polarization]['coherenceMagnitude'][()]
                coherence = coherence[np.isfinite(coherence)]
                assert np.isfinite(phase).any()
                assert coherence.size and coherence.min() >= 0 and coherence.max() <= 1
    return gunw_path


@pytest.mark.asf
def test_gunw_erta_ale_from_asf(tmp_path, monkeypatch):
    # The README pair with everything downloaded from ASF; needs an Earthdata login.
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = process.process_isce3(ERTA_ALE[0], ERTA_ALE[1], subset=ERTA_ALE_SUBSET)
    check_gunw(zip_path)


def download_stored(folder: Path) -> None:
    """Download the stored inputs and saved product into folder, skipping files already there."""
    bucket, prefix = STORED_DATA.split('/', 1)
    s3 = boto3.client('s3')
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix + '/'):
        for item in page['Contents']:
            path = folder / item['Key'].removeprefix(prefix + '/')
            if not path.exists() or path.stat().st_size != item['Size']:
                path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, item['Key'], str(path))


@pytest.fixture
def stored_erta_ale(monkeypatch, request) -> Path:
    """Download the stored Erta Ale inputs and replace every GUNW download with them; returns their folder."""
    # Kept in pytest's cache folder, so the 0.6 GB is downloaded once.
    data = request.config.cache.mkdir('erta_ale')
    download_stored(data)

    def stored(scene: str, pattern: str) -> str:
        # Copy one scene's stored input into the run folder, as its download would.
        day = decode_name(scene, 'RSLC')['start_time'].strftime('%Y%m%d')
        return shutil.copy(next((data / day).glob(pattern)), '.')

    # Replace every download with the stored file. The RSLCs go in as local files.
    monkeypatch.setattr(process.earthaccess, 'login', lambda: None)
    monkeypatch.setattr(process, 'get_tropo', lambda scene, subset: stored(scene, 'ECMWF_TROP_*.nc'))
    monkeypatch.setattr(process, 'get_orbit', lambda scene: stored(scene, 'NISAR_ANC_*.xml'))
    monkeypatch.setattr(process, 'get_tec', lambda scene: shutil.copy(next(data.glob('NISAR_ANC_TEC_*.json')), '.'))
    monkeypatch.setattr(process, 'mosaic_tiles', lambda short_name, rslc, subset, name: shutil.copy(data / name, '.'))
    template = yaml.safe_load((data / 'template.yaml').read_text())
    monkeypatch.setattr(process, 'get_gunw_template', lambda frame, bandwidth: template)
    # Staging runs in threads here: the replacements above would not reach worker processes.
    monkeypatch.setattr(process, 'ProcessPoolExecutor', ThreadPoolExecutor)
    return data


@pytest.mark.stored
def test_gunw_erta_ale_from_stored_inputs(tmp_path, monkeypatch, stored_erta_ale):
    # The same pair from inputs saved in S3, compared with a saved product; needs AWS credentials.
    data = stored_erta_ale
    rslcs = [str(next(data.glob(f'*/{scene}.h5'))) for scene in ERTA_ALE]
    monkeypatch.chdir(tmp_path)
    gunw_path = check_gunw(process.process_isce3(rslcs[0], rslcs[1], subset=ERTA_ALE_SUBSET))

    # Every image layer matches the saved product.
    with h5py.File(gunw_path) as gunw, h5py.File(data / 'reference_gunw.h5') as reference:
        layers: list[str] = []
        grids = 'science/LSAR/GUNW/grids'
        reference[grids].visititems(
            lambda name, item: layers.append(name) if isinstance(item, h5py.Dataset) and item.ndim >= 2 else None
        )
        assert layers
        for layer in layers:
            np.testing.assert_allclose(
                gunw[grids][layer][()], reference[grids][layer][()], rtol=1e-3, atol=1e-3, equal_nan=True, err_msg=layer
            )


@pytest.mark.stored
def test_gunw_without_frequency_b_from_stored_inputs(tmp_path, monkeypatch, stored_erta_ale):
    # A pair where one RSLC has no frequency B (e.g. our own HH-only refocus) runs with the ionosphere correction off.
    rslcs = [str(next(stored_erta_ale.glob(f'*/{scene}.h5'))) for scene in ERTA_ALE]
    no_b = tmp_path / Path(rslcs[1]).name
    shutil.copy(rslcs[1], no_b)
    with h5py.File(no_b, 'r+') as rslc:
        del rslc['science/LSAR/RSLC/swaths/frequencyB']
        del rslc['science/LSAR/identification/listOfFrequencies']
        rslc['science/LSAR/identification/listOfFrequencies'] = np.array([b'A'])

    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.chdir(run)
    zip_path = process.process_isce3(rslcs[0], str(no_b), subset=ERTA_ALE_SUBSET)
    check_gunw(zip_path)
    config = yaml.safe_load(zip_path.with_suffix('.rc.yaml').read_text())
    assert config['runconfig']['groups']['processing']['ionosphere_phase_correction']['enabled'] is False


def check_rslc(zip_path: Path, polarization: str) -> None:
    """Check the zip holds the product and its runconfig, and the focused image has usable values."""
    rslc_path = zip_path.with_suffix('.h5')
    with zipfile.ZipFile(zip_path) as product_zip:
        assert sorted(product_zip.namelist()) == [rslc_path.name, zip_path.with_suffix('.rc.yaml').name]
    with h5py.File(rslc_path) as rslc:
        image = rslc[f'science/LSAR/RSLC/swaths/frequencyA/{polarization}'][()]
        assert image.size
        assert np.isfinite(image).all()
        assert np.abs(image).max() > 0


@pytest.mark.asf
def test_focus_cerro_prieto_from_asf(tmp_path, monkeypatch):
    # The README L0B with everything streamed or downloaded from ASF; needs an Earthdata login.
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = focus_process.process_focus(CERRO_PRIETO_L0B, CERRO_PRIETO_FRAME, ['HH'], CERRO_PRIETO_SUBSET, GPU)
    check_rslc(zip_path, 'HH')


def check_gcov(zip_path: Path) -> None:
    """Check the zip holds the product and its runconfig, and the product its metadata and usable backscatter."""
    gcov_path = zip_path.with_suffix('.h5')
    with zipfile.ZipFile(zip_path) as product_zip:
        assert sorted(product_zip.namelist()) == [gcov_path.name, zip_path.with_suffix('.rc.yaml').name]
    # isce3 fills the name's {...} tokens; one left over means the name pattern has a token isce3 does not know.
    assert '{' not in gcov_path.name, gcov_path.name
    with h5py.File(gcov_path) as gcov:
        product = gcov['science/LSAR/GCOV']
        # isce3's own GCOV workflow fills these groups; without them the product is only its images.
        for group in ('processingInformation', 'sourceData', 'calibrationInformation', 'orbit'):
            assert group in product['metadata'], group
        frequencies = [name for name in product['grids'] if name.startswith('frequency')]
        assert frequencies
        for frequency in frequencies:
            grid = product['grids'][frequency]
            for layer in ('numberOfLooks', 'mask'):
                assert layer in grid, layer
            # The diagonal terms (HHHH, HVHV, ...) are backscatter; off-diagonal terms are complex.
            terms = [term.decode() for term in grid['listOfCovarianceTerms'][()]]
            backscatter_terms = [term for term in terms if term[:2] == term[2:]]
            assert backscatter_terms
            for term in backscatter_terms:
                backscatter = grid[term][()]
                backscatter = backscatter[np.isfinite(backscatter)]
                assert backscatter.size and backscatter.min() >= 0, term


@pytest.mark.asf
def test_gcov_story_county_from_asf(tmp_path, monkeypatch):
    # One summer scene over Iowa cropland with everything streamed or downloaded from ASF; needs an Earthdata login.
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = gcov_process.process_gcov(STORY_COUNTY, subset=STORY_COUNTY_SUBSET)
    check_gcov(zip_path)


@pytest.mark.asf
def test_focus_gcov_cerro_prieto_from_asf(tmp_path, monkeypatch):
    # The README L0B focused and made into a GCOV, with everything streamed or downloaded from ASF.
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = process_focus_gcov(CERRO_PRIETO_L0B, CERRO_PRIETO_FRAME, ['HH'], CERRO_PRIETO_SUBSET, GPU)
    check_gcov(zip_path)


@pytest.mark.asf
def test_focus_gunw_cerro_prieto_from_asf(tmp_path, monkeypatch):
    # The README L0B and the next pass focused and made into a GUNW, with everything streamed or downloaded from ASF.
    monkeypatch.chdir(tmp_path)
    l0b_names = [CERRO_PRIETO_L0B, CERRO_PRIETO_SECOND_L0B]
    with skip_if_asf_down():
        zip_path = process_focus_gunw(l0b_names, CERRO_PRIETO_FRAME, ['HH'], CERRO_PRIETO_SUBSET, GPU)
    check_gunw(zip_path)


def random_recent_rslc(rng: random.Random, box_degrees: float) -> tuple[dict, list[float]]:
    """Pick a random RSLC from 2 to 12 weeks back: its granule, and a box of that size at the middle of its frame."""
    for _ in range(10):
        # RSLCs from a random 3 hours.
        start = datetime.now(UTC) - timedelta(hours=rng.uniform(14 * 24, 84 * 24))
        try:
            granules = search_nisar('L1', 'RSLC', temporal=(start, start + timedelta(hours=3)))  # type: ignore[arg-type]
        except ValueError:
            continue
        granule = rng.choice(granules)
        geometry = granule['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']
        points = geometry['GPolygons'][0]['Boundary']['Points']
        lons, lats = [p['Longitude'] for p in points], [p['Latitude'] for p in points]
        if max(lons) - min(lons) < 180:  # skip frames that cross the antimeridian
            lon, lat = (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2
            half = box_degrees / 2
            return granule, [lon - half, lat - half, lon + half, lat + half]
    pytest.fail('No RSLC found in 10 tries')


def seeded_random() -> random.Random:
    """A random generator whose seed is printed, so a failing pick can be run again with PAIR_SEED."""
    seed = int(os.environ.get('PAIR_SEED', time.time()))
    print(f'PAIR_SEED={seed}')
    return random.Random(seed)


@pytest.mark.weekly
def test_gunw_random_recent_pair(tmp_path, monkeypatch):
    # A random recent pair from ASF, checked only for a well formed product.
    rng = seeded_random()
    earthaccess.login()
    for _ in range(10):
        secondary, subset = random_recent_rslc(rng, 0.1)
        name = decode_name(secondary['umm']['GranuleUR'], 'RSLC')
        # Its pair is the same frame and mode one cycle (12 days) earlier.
        frame = f'{name["track"]}_{name["direction"]}_{name["frame"]}_{name["mode"]}'
        try:
            reference = search_nisar(
                'L1', 'RSLC', granule_name=f'NISAR_L1_PR_RSLC_{int(name["cycle"]) - 1:03d}_{frame}_*'
            )[0]
            break
        except ValueError:
            continue
    else:
        pytest.fail('No RSLC pair found in 10 tries')

    scenes = [reference['umm']['GranuleUR'], secondary['umm']['GranuleUR']]
    print(f'pair: {scenes} subset: {subset}')
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = process.process_isce3(scenes[0], scenes[1], subset=subset)
    check_gunw(zip_path)


@pytest.mark.weekly
def test_focus_random_recent_l0b(tmp_path, monkeypatch):
    # A random recent L0B from ASF, focused over a small box of one frame it holds and checked for a well formed RSLC.
    rng = seeded_random()
    earthaccess.login()
    for _ in range(10):
        # The frame and box come from a production RSLC; its L0B is the one whose times hold the RSLC's.
        # The box is very small (about 1 km) so a CPU focus stays short.
        rslc, subset = random_recent_rslc(rng, 0.01)
        name = decode_name(rslc['umm']['GranuleUR'], 'RSLC')
        try:
            l0bs = search_nisar('L0B', 'RRSD', temporal=(name['start_time'], name['end_time']))  # type: ignore[arg-type]
        except ValueError:
            continue
        l0b_names = [l0b['umm']['GranuleUR'] for l0b in l0bs]
        # A frame cut from two L0Bs cannot be subset, so the L0B must hold the whole frame.
        holding = [
            l0b_name
            for l0b_name in l0b_names
            if decode_name(l0b_name, 'L0B')['start_time'] <= name['start_time']
            and decode_name(l0b_name, 'L0B')['end_time'] >= name['end_time']
        ]
        if holding and name['bandwidth_mhz']:
            break
    else:
        pytest.fail('No L0B holding a whole frame found in 10 tries')

    # Focus one co-polarized channel: VV on vertical transmit modes, else HH.
    polarization = 'VV' if name['polarizations'][1] == 'V' else 'HH'
    print(f'l0b: {holding[0]} frame: {name["frame"]} polarization: {polarization} subset: {subset}')
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = focus_process.process_focus(holding[0], int(name['frame']), [polarization], subset, GPU)
    check_rslc(zip_path, polarization)


@pytest.mark.weekly
def test_gcov_random_recent_rslc(tmp_path, monkeypatch):
    # A random recent RSLC from ASF, of any mode, checked only for a well formed product.
    rng = seeded_random()
    earthaccess.login()
    rslc, subset = random_recent_rslc(rng, 0.1)
    scene = rslc['umm']['GranuleUR']
    print(f'scene: {scene} subset: {subset}')
    monkeypatch.chdir(tmp_path)
    with skip_if_asf_down():
        zip_path = gcov_process.process_gcov(scene, subset=subset)
    check_gcov(zip_path)

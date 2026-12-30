"""Tests for the GUNW runconfig, product name and pair handling (hyp3_isce3.gunw)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from hyp3_isce3.grid import get_multilook_looks
from hyp3_isce3.gunw import process, runconfig
from hyp3_isce3.gunw.runconfig import get_config, get_gunw_template, get_processed_polarizations


REFERENCE = 'NISAR_L1_PR_RSLC_005_019_A_011_4005_DHDH_A_20251111T120539_20251111T120614_P05023_N_F_J_001'
SECONDARY = 'NISAR_L1_PR_RSLC_006_019_A_011_4005_DHDH_A_20251123T120540_20251123T120614_P05023_N_F_J_001'


def _make_template() -> dict:
    """Return a production-like GUNW runconfig with job-local paths and production identity."""
    return {
        'runconfig': {
            'name': 'NISAR_INSAR_RUNCONFIG',
            'groups': {
                'pge_name_group': {'pge_name': 'INSAR_L_PGE'},
                'input_file_group': {
                    'reference_rslc_file': '/data/work/ref.h5',
                    'secondary_rslc_file': '/data/work/sec.h5',
                    'qa_gunw_input_file': 'output/product.h5',
                },
                'dynamic_ancillary_file_group': {
                    'dem_file': '/data/work/dem.vrt',
                    'dem_file_description': 'NISAR DEM',
                    'water_mask_file': '/data/work/wm.vrt',
                    'orbit_files': {'reference_orbit_file': '/data/a.xml', 'secondary_orbit_file': '/data/b.xml'},
                    'troposphere_weather_model_files': {
                        'reference_troposphere_file': '/data/a.nc',
                        'secondary_troposphere_file': '/data/b.nc',
                    },
                    'tec_file': '/data/tec.json',
                    'static_layers_file': '/data/work/static.h5',
                },
                'primary_executable': {
                    'product_type': 'GUNW',
                    'product_version': {'gunw_version': '1.0.11'},
                    'product_doi': {'gunw_doi': '10.5067/NIL2GUNW-P1'},
                    'composite_release_id': 'P05023',
                    'processing_type': 'PR',
                    'processing_center': 'J',
                    'partial_granule_id': 'production pattern',
                },
                'product_path_group': {'product_path': '/data/work/output', 'sas_output_file': '/data/work/out.h5'},
                'processing': {
                    'dem_download': {'top_left': {'x': None, 'y': None}, 'bottom_right': {'x': None, 'y': None}},
                    'geocode': {
                        'output_epsg': 9999,
                        'top_left': {'y_abs': 0.0, 'x_abs': 0.0},
                        'bottom_right': {'y_abs': 0.0, 'x_abs': 0.0},
                    },
                    'radar_grid_cubes': {
                        'output_epsg': 9999,
                        'top_left': {'y_abs': None, 'x_abs': None},
                        'bottom_right': {'y_abs': None, 'x_abs': None},
                    },
                    'crossmul': {'range_looks': 5, 'azimuth_looks': 6},
                },
            },
        }
    }


def _get_config(
    subset_utm: tuple[float, float, float, float] | None = None,
    output_epsg: int | None = None,
) -> dict:
    yaml_path = get_config(
        f'{REFERENCE}.h5',
        f'{SECONDARY}.h5',
        'REFORB.xml',
        'SECORB.xml',
        'REFTROP.nc',
        'SECTROP.nc',
        'DEM.tif',
        'TEC.json',
        'WMASK.vrt',
        _make_template(),
        subset_utm=subset_utm,
        output_epsg=output_epsg,
    )
    return yaml.safe_load(yaml_path.read_text())['runconfig']['groups']


def test_get_config(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # get_config writes insar.yaml to cwd
    groups = _get_config()

    # Our inputs and ancillary files replace production's job-local paths.
    inputs = groups['input_file_group']
    assert inputs['reference_rslc_file'] == f'{REFERENCE}.h5'
    assert inputs['secondary_rslc_file'] == f'{SECONDARY}.h5'
    assert inputs['qa_gunw_input_file'] == 'output/GUNW_product.h5'
    ancillary = groups['dynamic_ancillary_file_group']
    assert ancillary['dem_file'] == 'DEM.tif'
    assert ancillary['water_mask_file'] == 'WMASK.vrt'
    assert ancillary['tec_file'] == 'TEC.json'
    assert ancillary['orbit_files'] == {'reference_orbit_file': 'REFORB.xml', 'secondary_orbit_file': 'SECORB.xml'}
    assert ancillary['troposphere_weather_model_files'] == {
        'reference_troposphere_file': 'REFTROP.nc',
        'secondary_troposphere_file': 'SECTROP.nc',
    }
    # Descriptions are carried over; production-only file paths are dropped.
    assert ancillary['dem_file_description'] == 'NISAR DEM'
    assert 'static_layers_file' not in ancillary
    # Output locations are ours, not production's job directory.
    assert groups['product_path_group']['product_path'] == 'output'
    assert groups['product_path_group']['sas_output_file'] == 'output/product.h5'

    # Production's release metadata is kept; the product is labeled ASF on-demand.
    executable = groups['primary_executable']
    assert executable['composite_release_id'] == 'P05023'
    assert executable['product_version'] == {'gunw_version': '1.0.11'}
    assert executable['product_doi'] == {'gunw_doi': '10.5067/NIL2GUNW-P1'}
    assert executable['product_type'] == 'RIFG_RUNW_GUNW'
    assert executable['processing_type'] == 'OD'
    assert executable['processing_center'] == 'A'
    assert executable['partial_granule_id'] == (
        'NISAR_{Level}_OD_{ProductType}_005_019_A_011_006_{MODE}_{PO}_'
        '{RefStartDateTime}_{RefEndDateTime}_{SecStartDateTime}_{SecEndDateTime}_P05023_N_F_A_001'
    )

    # Without a subset the processing settings pass through untouched.
    assert groups['processing']['geocode']['output_epsg'] == 9999
    assert groups['processing']['crossmul'] == {'range_looks': 5, 'azimuth_looks': 6}


def test_get_multilook_looks():
    # Production-like looks: crossmul 6 az x 5 rg, phase_unwrap 16 az x 13 rg.
    looks = {
        'crossmul': {'range_looks': 5, 'azimuth_looks': 6},
        'phase_unwrap': {'range_looks': 13, 'azimuth_looks': 16},
    }
    rc = {'runconfig': {'groups': {'processing': looks}}}
    # Snap steps are the lcm of both grids (48 az, 65 rg); frequencyB uses the unwrap range looks.
    assert get_multilook_looks(rc) == (48, 65, 13)


def test_get_config_keeps_the_template_crid(monkeypatch, tmp_path):
    # The product carries the template's release (the settings it ran with), not the reference RSLC's P05023.
    monkeypatch.chdir(tmp_path)
    template = _make_template()
    template['runconfig']['groups']['primary_executable']['composite_release_id'] = 'P05036'
    yaml_path = get_config(
        f'{REFERENCE}.h5',
        f'{SECONDARY}.h5',
        'REFORB.xml',
        'SECORB.xml',
        'REFTROP.nc',
        'SECTROP.nc',
        'DEM.tif',
        'TEC.json',
        'WMASK.vrt',
        template,
    )
    executable = yaml.safe_load(yaml_path.read_text())['runconfig']['groups']['primary_executable']
    assert executable['composite_release_id'] == 'P05036'
    assert executable['partial_granule_id'].endswith('_P05036_N_F_A_001')


def test_get_config_5mhz_mode(monkeypatch, tmp_path):
    # isce3 has no mode code for a 5 MHz frequency A and would write 'nan', so the name carries 0500.
    monkeypatch.chdir(tmp_path)
    reference, secondary = (name.replace('4005_DHDH', '0505_SVSH') for name in (REFERENCE, SECONDARY))
    template = _make_template()
    yaml_path = get_config(
        f'{reference}.h5', f'{secondary}.h5', 'R.xml', 'S.xml', 'R.nc', 'S.nc', 'DEM.tif', 'TEC.json', 'W.vrt', template
    )
    executable = yaml.safe_load(yaml_path.read_text())['runconfig']['groups']['primary_executable']
    assert '_011_006_0500_{PO}_' in executable['partial_granule_id']


def test_get_config_subset(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    groups = _get_config(subset_utm=(100.0, 200.0, 300.0, 400.0), output_epsg=32611)

    # output_epsg and corners pinned to the AOI on both geocode and radar_grid_cubes:
    # top_left = (xmin, ymax), bottom_right = (xmax, ymin).
    for block in ('geocode', 'radar_grid_cubes'):
        grid = groups['processing'][block]
        assert grid['output_epsg'] == 32611
        assert grid['top_left'] == {'x_abs': 100.0, 'y_abs': 400.0}
        assert grid['bottom_right'] == {'x_abs': 300.0, 'y_abs': 200.0}
    # dem_download uses x/y (not x_abs/y_abs) and is left untouched.
    assert groups['processing']['dem_download']['top_left'] == {'x': None, 'y': None}
    # A subset is a partial-frame product, so the coverage field is 'P'.
    assert groups['primary_executable']['partial_granule_id'].endswith('_P05023_N_P_A_001')


def test_get_config_keeps_production_epsg(monkeypatch, tmp_path):
    # A full-frame run on a production template keeps its projection even when a scene EPSG is passed.
    monkeypatch.chdir(tmp_path)
    groups = _get_config(output_epsg=32611)
    assert groups['processing']['geocode']['output_epsg'] == 9999
    assert groups['processing']['radar_grid_cubes']['output_epsg'] == 9999
    assert groups['processing']['geocode']['top_left'] == {'y_abs': 0.0, 'x_abs': 0.0}


def test_get_config_fills_blank_epsg(monkeypatch, tmp_path):
    # A template with a blank geocode output_epsg (the fallback runconfig) gets the scene's UTM zone, not the DEM's.
    monkeypatch.chdir(tmp_path)
    template = _make_template()
    for block in ('geocode', 'radar_grid_cubes'):
        template['runconfig']['groups']['processing'][block]['output_epsg'] = None
    yaml_path = get_config(
        f'{REFERENCE}.h5',
        f'{SECONDARY}.h5',
        'REFORB.xml',
        'SECORB.xml',
        'REFTROP.nc',
        'SECTROP.nc',
        'DEM.tif',
        'TEC.json',
        'WMASK.vrt',
        template,
        output_epsg=32611,
    )
    processing = yaml.safe_load(yaml_path.read_text())['runconfig']['groups']['processing']
    assert processing['geocode']['output_epsg'] == 32611
    # radar_grid_cubes is left blank; isce3 copies the geocode EPSG into it.
    assert processing['radar_grid_cubes']['output_epsg'] is None
    # Without a subset the corners pass through untouched (blank in the fallback, so isce3 sizes the grid).
    assert processing['geocode']['top_left'] == {'y_abs': 0.0, 'x_abs': 0.0}


def test_get_gunw_template_fallback(monkeypatch):
    # With no production GUNW on the frame, the shipped fallback runconfig is used.
    def no_gunw(*args, **kwargs):
        raise ValueError('no granules')

    monkeypatch.setattr(runconfig, 'search_nisar', no_gunw)
    template = get_gunw_template('019_A_011', 40)
    fallback = Path(runconfig.__file__).parents[1] / 'schemas' / 'gunw_40MHz_solid_earth.yaml'
    assert template == yaml.safe_load(fallback.read_text())
    groups = template['runconfig']['groups']
    assert groups['processing']['geocode']['output_epsg'] is None
    assert groups['processing']['crossmul'] == {'range_looks': 5, 'azimuth_looks': 6}


def test_check_pair_ignores_polarization_field():
    # A dual-pol production RSLC and an HH-only refocus of the same track, frame and mode pass the check.
    process.check_pair(REFERENCE, SECONDARY.replace('DHDH', 'SHSH'))


def test_check_pair_allows_mixed_mode():
    # A 40+5 MHz dual-pol and a 20+5 MHz quad-pol RSLC of the same track and frame pass the check.
    reference = 'NISAR_L1_PR_RSLC_020_164_A_034_4005_DHDH_A_20260520T134201_20260520T134237_P05036_P_F_J_001'
    secondary = 'NISAR_L1_PR_RSLC_021_164_A_034_2005_QPDH_A_20260601T134200_20260601T134237_P05036_N_F_J_001'
    process.check_pair(reference, secondary)
    # A mixed-mode focused secondary (source M) passes too.
    process.check_pair(reference, secondary.replace('_QPDH_A_', '_QPDH_M_'))


def test_check_pair_allows_adjacent_frame():
    # Frame 009 on one date and frame 008 on the next overlap along track over Erta Ale.
    reference = 'NISAR_L1_PR_RSLC_005_172_A_009_2005_DHDH_A_20251122T024651_20251122T024726_P05023_N_F_J_001'
    secondary = 'NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_20251204T024653_P05023_N_F_J_001'
    process.check_pair(reference, secondary)


@pytest.mark.parametrize('crid', ['P05023', 'P05026', 'P05036'])
def test_check_pair_warns_for_different_crids(caplog, crid):
    process.check_pair(f'/data/{REFERENCE}.h5', f'/data/{SECONDARY.replace("P05023", crid)}.h5')

    if crid == 'P05023':
        assert not caplog.records
    else:
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == 'WARNING'
        assert 'P05023' in caplog.text and crid in caplog.text
        assert 'check this GUNW for artifacts' in caplog.text


@pytest.mark.parametrize(
    'replacement', [('_019_A_011_', '_019_A_013_'), ('_019_A_011_', '_020_A_011_'), ('_019_A_011_', '_019_D_011_')]
)
def test_check_pair_rejects_other_pass_or_distant_frame(replacement):
    # A frame two away, another track, or the other direction cannot overlap the reference.
    with pytest.raises(ValueError, match='incompatible'):
        process.check_pair(REFERENCE, SECONDARY.replace(*replacement))


def test_get_product_id_keeps_reference_fields():
    # The working-folder name carries the reference's mode, polarization and source fields.
    secondary = SECONDARY.replace('_4005_DHDH_A_', '_2005_QPDH_M_')
    assert process.get_product_id(REFERENCE, secondary).startswith('NISAR_L2_OD_GUNW_005_019_A_011_4005_DHDH_A_')


def test_stage_pair_template_uses_narrower_bandwidth(tmp_path, monkeypatch):
    # A 40+5 MHz reference and a 20+5 MHz secondary get the 20 MHz template.
    reference = 'NISAR_L1_PR_RSLC_020_164_A_034_4005_DHDH_A_20260520T134201_20260520T134237_P05036_P_F_J_001'
    secondary = 'NISAR_L1_PR_RSLC_021_164_A_034_2005_QPDH_A_20260601T134200_20260601T134237_P05036_N_F_J_001'
    requested = []

    def stop(scene):
        raise RuntimeError('stop after the template request')

    # Replace the downloads, record the template request, and stop at the first RSLC download.
    monkeypatch.setattr(process.earthaccess, 'login', lambda: None)
    monkeypatch.setattr(process, 'get_tropo', lambda scene, subset: None)
    monkeypatch.setattr(process, 'get_orbit', lambda scene: None)
    monkeypatch.setattr(process, 'get_tec', lambda scene: None)
    monkeypatch.setattr(process, 'get_gunw_template', lambda frame, bandwidth: requested.append((frame, bandwidth)))
    monkeypatch.setattr(process, 'get_rslc', stop)
    # Threads, so the replacements above reach the staging jobs.
    monkeypatch.setattr(process, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match='stop after'):
        process.stage_pair(reference, secondary, subset=None)
    assert requested == [('164_A_034', 20)]


@pytest.mark.parametrize('gpu', [True, False])
def test_stage_pair_sets_the_gpu_choice(tmp_path, monkeypatch, gpu):
    staged = []

    def stop(template, *polarizations):
        staged.append(template)
        raise RuntimeError('stop after the gpu setting')

    # Replace the downloads and RSLC readers, and stop at the first step after the setting.
    monkeypatch.setattr(process.earthaccess, 'login', lambda: None)
    for name in ('get_tropo', 'get_orbit', 'get_tec', 'get_rslc', 'get_epsg_code', 'mosaic_tiles', 'get_polarizations'):
        monkeypatch.setattr(process, name, lambda *args: None)
    monkeypatch.setattr(process, 'SLC', lambda hdf5file: None)
    monkeypatch.setattr(process, 'get_gunw_template', lambda frame, bandwidth: _make_template())
    monkeypatch.setattr(process, 'fit_template_to_rslcs', stop)
    monkeypatch.setattr(process, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match='stop after'):
        process.stage_pair(REFERENCE, SECONDARY, subset=None, gpu=gpu)
    assert staged[0]['runconfig']['groups']['worker']['gpu_enabled'] is gpu


def _polarization_template(list_of_frequencies: dict | None, ionosphere: dict | None = None) -> dict:
    processing = {'input_subset': {'list_of_frequencies': list_of_frequencies}}
    if ionosphere:
        processing['ionosphere_phase_correction'] = ionosphere
    return {'runconfig': {'groups': {'processing': processing}}}


def test_get_processed_polarizations_includes_ionosphere():
    side_band = {'enabled': True, 'list_of_frequencies': {'A': ['HH'], 'B': ['HV']}}
    # A polarization only the ionosphere step reads is processed too.
    listed = get_processed_polarizations(_polarization_template({'A': ['HH']}, side_band))[0]
    assert listed == {'A': ['HH'], 'B': ['HV']}
    # Not when the ionosphere correction is switched off.
    listed = get_processed_polarizations(_polarization_template({'A': ['HH']}, dict(side_band, enabled=False)))[0]
    assert listed == {'A': ['HH']}
    # A frequency the ionosphere lists without polarizations adds nothing.
    listed = get_processed_polarizations(
        _polarization_template({'A': ['HH']}, {'enabled': True, 'list_of_frequencies': {'A': None, 'B': None}})
    )[0]
    assert listed == {'A': ['HH']}
    # A frequency processed whole stays whole.
    listed = get_processed_polarizations(_polarization_template({'A': None}, side_band))[0]
    assert listed == {'A': [], 'B': ['HV']}


def test_get_processed_polarizations_crop_keep():
    def keep(list_of_frequencies: dict | None, ionosphere: dict | None = None) -> list[str] | None:
        return get_processed_polarizations(_polarization_template(list_of_frequencies, ionosphere))[1]

    unlisted = {'enabled': True, 'list_of_frequencies': None}
    # The crop keeps the processed polarizations, and the ionosphere's own.
    assert keep({'A': ['HH']}, unlisted) == ['HH']
    assert keep({'A': ['HH']}, {'enabled': True, 'list_of_frequencies': {'A': ['HH'], 'B': ['HV']}}) == [
        'HH',
        'HV',
    ]
    # A cross-pol run with no ionosphere polarizations listed: isce3 reads the RSLCs' co-pols for it.
    assert keep({'A': ['HV']}, unlisted) == ['HH', 'HV', 'VV']
    assert keep({'A': ['HV']}, {'enabled': False}) == ['HV']
    listed = {'enabled': True, 'list_of_frequencies': {'A': ['HV'], 'B': ['HV']}}
    assert keep({'A': ['HV']}, listed) == ['HV']
    # Everything is kept when a frequency is processed whole, or none is listed.
    assert keep({'A': None}) is None
    assert keep(None) is None

    # Both RSLCs must hold the ionosphere's polarization.
    dual = {'frequencyA': ['HH', 'HV'], 'frequencyB': ['HH', 'HV']}
    single = {'frequencyA': ['HH'], 'frequencyB': ['HH']}
    runconfig.check_polarizations(dual, dual, {'A': ['HH'], 'B': ['HV']})
    with pytest.raises(ValueError, match='frequencyB HV'):
        runconfig.check_polarizations(dual, single, {'A': ['HH'], 'B': ['HV']})


def test_check_polarizations():
    dual = {'frequencyA': ['HH', 'HV'], 'frequencyB': ['HH', 'HV']}
    single = {'frequencyA': ['HH'], 'frequencyB': ['HH']}
    vertical = {'frequencyA': ['VV'], 'frequencyB': ['VV']}

    # HH is listed and both RSLCs hold it, so a dual-pol / single-pol pair is fine.
    hh_only = get_processed_polarizations(_polarization_template({'A': ['HH']}))[0]
    runconfig.check_polarizations(dual, single, hh_only)
    # A listed polarization missing from either RSLC is an error.
    with pytest.raises(ValueError, match='frequencyA HH'):
        runconfig.check_polarizations(dual, vertical, hh_only)
    with pytest.raises(ValueError, match='frequencyA HV'):
        runconfig.check_polarizations(
            dual, single, get_processed_polarizations(_polarization_template({'A': ['HH', 'HV']}))[0]
        )

    # Nothing listed means every polarization is processed, so the RSLCs must match.
    for listed in (None, {'A': None}):
        everything = get_processed_polarizations(_polarization_template(listed))[0]
        runconfig.check_polarizations(dual, dual, everything)
        with pytest.raises(ValueError, match='every frequencyA polarization'):
            runconfig.check_polarizations(dual, single, everything)


def test_get_config_wraps_single_mask_type(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    template = _make_template()
    mask = {'mask': {'mask_type': 'subswath_mask'}}
    template['runconfig']['groups']['processing']['phase_unwrap'] = {'preprocess_wrapped_phase': mask}

    yaml_file = get_config(REFERENCE, SECONDARY, 'a', 'b', 'c', 'd', 'dem', 'tec', 'wm', template)

    written = yaml.safe_load(yaml_file.read_text())['runconfig']['groups']['processing']['phase_unwrap']
    assert written['preprocess_wrapped_phase']['mask']['mask_type'] == ['subswath_mask']


def test_earlier_granule_first():
    earlier = 'NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001'
    later = 'NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_20251204T024653_X05007_N_F_J_001'
    # The earlier acquisition is the reference whichever order they are given in, as names or as local paths.
    assert process.earlier_granule_first(later, earlier) == (earlier, later)
    assert process.earlier_granule_first(earlier, later) == (earlier, later)
    assert process.earlier_granule_first(f'/data/{later}.h5', earlier) == (earlier, f'/data/{later}.h5')


def test_main_makes_local_rslc_paths_absolute(tmp_path, monkeypatch):
    # The run changes into its own folder, so a relative path to a local RSLC would stop resolving.
    (tmp_path / 'refocused.h5').touch()
    monkeypatch.chdir(tmp_path)
    called: dict = {}
    monkeypatch.setattr(
        process, 'process_isce3', lambda g1, g2, subset, runconfig_overrides: called.update(granules=[g1, g2])
    )
    monkeypatch.setattr('sys.argv', ['gunw', 'refocused.h5', 'NISAR_L1_PR_RSLC_a_granule_name'])
    process.main()
    assert called['granules'] == [str((tmp_path / 'refocused.h5').resolve()), 'NISAR_L1_PR_RSLC_a_granule_name']


def test_parse_runconfig_overrides():
    key = 'processing.rubbersheet.polyfitting.enabled'
    # HyP3 hands a list over as one space-separated string, and an unset one as None
    assert runconfig.parse_runconfig_overrides([[f'{key}=false']]) == {key: False}
    assert runconfig.parse_runconfig_overrides([[]]) == {}
    assert runconfig.parse_runconfig_overrides(None) == {}
    with pytest.raises(ValueError, match='cannot be overridden'):
        runconfig.parse_runconfig_overrides([['processing.geocode.x_posting=1']])
    with pytest.raises(ValueError, match='cannot be set'):
        runconfig.parse_runconfig_overrides([[f'{key}=1']])


def test_apply_runconfig_overrides():
    template = _make_template()
    runconfig.apply_runconfig_overrides(template, {'processing.rubbersheet.polyfitting.enabled': False})
    processing = template['runconfig']['groups']['processing']
    assert processing['rubbersheet']['polyfitting']['enabled'] is False

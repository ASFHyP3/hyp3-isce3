"""Tests for the runconfig template a pair gets, per radar mode (issue 46)."""

from pathlib import Path

import pytest
import yaml

from hyp3_isce3.gunw import runconfig
from hyp3_isce3.gunw.runconfig import get_processed_polarizations


# The modes found in one 12-day cycle of NISAR_L1_RSLC_PROVISIONAL_V1 (8 to 20 August 2026), plus the rare 4000 and 2000.
# RSLC name fields <bandwidth A><bandwidth B>_<polarization A><polarization B>, 00 / NA = band absent.
MODES = [
    '4005_DHDH',
    '4005_SHSH',
    '4000_DHNA',
    '2005_DHDH',
    '2005_SHSH',
    '2005_QPDH',
    '2005_DVDV',
    '2000_DVNA',
    '7700_SHNA',
    '0505_SVSH',
    '0505_SHSV',
    '0500_SHNA',
    '0500_SVNA',
]
# Modes with no frequency A, which the InSAR workflow cannot process.
NO_FREQUENCY_A_MODES = ['0005_NASV', '0005_NASH', '0005_NADV']
# Polarizations each name code stands for.
POLARIZATION_CODES = {
    'SH': ['HH'],
    'SV': ['VV'],
    'DH': ['HH', 'HV'],
    'DV': ['VV', 'VH'],
    'QP': ['HH', 'HV', 'VH', 'VV'],
}
# (crossmul range, crossmul azimuth, phase_unwrap range, phase_unwrap azimuth) looks of production GUNW
# runconfigs by frequency A bandwidth in MHz. Production makes no GUNW from a 5 MHz frequency A, so
# there is no reference for it.
PRODUCTION_LOOKS = {'20': (3, 6, 7, 16), '40': (5, 6, 13, 16), '77': (10, 6, 26, 16)}
# isce3's ionosphere methods that read frequency B (nisar.workflows.ionosphere_runconfig).
SIDE_BAND_METHODS = ('main_side_band', 'main_diff_ms_band')


def _held_polarizations(mode: str) -> dict[str, list[str]]:
    """Return the polarizations per frequency group an RSLC of this mode holds, as get_polarizations does."""
    codes = mode.split('_')[1]
    held = {'frequencyA': POLARIZATION_CODES.get(codes[:2]), 'frequencyB': POLARIZATION_CODES.get(codes[2:])}
    return {frequency: pols for frequency, pols in held.items() if pols}


def _no_gunw(*args, **kwargs):
    raise ValueError('no granules')


def _fitted_template(monkeypatch, mode: str) -> dict:
    """Return the fitted template for a mode on a frame with no production GUNW."""
    monkeypatch.setattr(runconfig, 'search_nisar', _no_gunw)
    template = runconfig.get_gunw_template('034_A_038', int(mode[:2]))
    held = _held_polarizations(mode)
    runconfig.fit_template_to_rslcs(template, held, held)
    return template


@pytest.mark.parametrize('mode', MODES)
def test_template_polarizations(monkeypatch, mode):
    # Each frequency and polarization the runconfig lists must be in the RSLCs, or isce3 stops at its
    # runconfig check (nisar.workflows.runconfig.RunConfig.prep_frequency_and_polarizations).
    template = _fitted_template(monkeypatch, mode)
    processing = template['runconfig']['groups']['processing']
    held = _held_polarizations(mode)
    assert processing['input_subset']['list_of_frequencies'] == {'A': sorted(held['frequencyA'])}
    # The pre-crop check agrees.
    listed = get_processed_polarizations(template)[0]
    runconfig.check_polarizations(held, held, listed)


@pytest.mark.parametrize('mode', NO_FREQUENCY_A_MODES)
def test_template_needs_frequency_a(monkeypatch, mode):
    with pytest.raises(ValueError, match='share no frequency A polarization'):
        _fitted_template(monkeypatch, mode)


@pytest.mark.parametrize('mode', MODES)
def test_template_ionosphere_band(monkeypatch, mode):
    # A side-band ionosphere method needs frequency B to hold a co-polarization processed on frequency A.
    processing = _fitted_template(monkeypatch, mode)['runconfig']['groups']['processing']
    ionosphere = processing['ionosphere_phase_correction']
    if ionosphere['enabled'] and ionosphere['spectral_diversity'] in SIDE_BAND_METHODS:
        co_pols = {'HH', 'VV'} & set(processing['input_subset']['list_of_frequencies']['A'])
        assert co_pols & set(_held_polarizations(mode).get('frequencyB', []))


@pytest.mark.parametrize('mode', [mode for mode in MODES if mode[:2] in PRODUCTION_LOOKS])
def test_template_looks(monkeypatch, mode):
    # The multilook looks must be the ones production uses for this frequency A bandwidth.
    processing = _fitted_template(monkeypatch, mode)['runconfig']['groups']['processing']
    crossmul, unwrap = processing['crossmul'], processing['phase_unwrap']
    looks = (crossmul['range_looks'], crossmul['azimuth_looks'], unwrap['range_looks'], unwrap['azimuth_looks'])
    assert looks == PRODUCTION_LOOKS[mode[:2]]


def test_template_5mhz(monkeypatch):
    # The issue 46 pair (VV on a 5 MHz frequency A, HH on frequency B): VV is processed with the looks
    # scaled to 5 MHz, the ionosphere correction is off, and the crop keeps VV only.
    template = _fitted_template(monkeypatch, '0505_SVSH')
    processing = template['runconfig']['groups']['processing']
    assert processing['input_subset']['list_of_frequencies'] == {'A': ['VV']}
    assert processing['crossmul'] == {'range_looks': 1, 'azimuth_looks': 6}
    assert (processing['phase_unwrap']['range_looks'], processing['phase_unwrap']['azimuth_looks']) == (2, 16)
    assert processing['dense_offsets']['skip_range'] == 10
    assert processing['ionosphere_phase_correction']['enabled'] is False
    assert get_processed_polarizations(template) == ({'A': ['VV']}, ['VV'])


@pytest.mark.parametrize('modes', [('4005_DHDH', '4000_DHNA'), ('4000_DHNA', '4005_DHDH')])
def test_template_ionosphere_off_when_one_rslc_lacks_frequency_b(monkeypatch, modes):
    monkeypatch.setattr(runconfig, 'search_nisar', _no_gunw)
    template = runconfig.get_gunw_template('034_A_038', 40)
    runconfig.fit_template_to_rslcs(template, *(_held_polarizations(mode) for mode in modes))
    assert template['runconfig']['groups']['processing']['ionosphere_phase_correction']['enabled'] is False


@pytest.mark.parametrize('mode', ['4005_DHDH', '2005_DHDH', '7700_SHNA'])
def test_template_keeps_ionosphere(monkeypatch, mode):
    # 77 MHz has no frequency B either, but its method splits frequency A instead.
    processing = _fitted_template(monkeypatch, mode)['runconfig']['groups']['processing']
    assert processing['ionosphere_phase_correction']['enabled'] is True


def test_fit_template_processes_common_polarizations():
    def fitted(reference: list[str], secondary: list[str]) -> list[str]:
        listed = {'input_subset': {'list_of_frequencies': {'A': ['HH']}}}
        template = {'runconfig': {'groups': {'processing': listed}}}
        runconfig.fit_template_to_rslcs(template, {'frequencyA': reference}, {'frequencyA': secondary})
        return template['runconfig']['groups']['processing']['input_subset']['list_of_frequencies']['A']

    # Every polarization both hold is processed, co-pol or cross-pol, whatever the template listed.
    assert fitted(['HH', 'HV'], ['HH', 'HV']) == ['HH', 'HV']
    assert fitted(['HH', 'HV', 'VH', 'VV'], ['HH', 'HV', 'VH', 'VV']) == ['HH', 'HV', 'VH', 'VV']
    assert fitted(['VV'], ['VV']) == ['VV']
    assert fitted(['HV'], ['HV']) == ['HV']
    # A polarization only one RSLC holds is left out.
    assert fitted(['HH', 'HV'], ['HH']) == ['HH']
    with pytest.raises(ValueError, match='share no frequency A polarization'):
        fitted(['HH'], ['VV'])


TIMES = '20260601T000000_20260601T000030_20260613T000000_20260613T000030'

# Mode pairs seen together on one frame's production GUNWs (e.g. 002_A_163 and 002_A_035), in both listing orders.
FRAME_GUNW_MODES = [('2000_SH', '4000_SH'), ('4000_SH', '2000_SH'), ('4000_SH', '7700_SH'), ('7700_SH', '4000_SH')]


@pytest.mark.parametrize('gunw_modes,bandwidth', [(modes, mode[:2]) for modes in FRAME_GUNW_MODES for mode in modes])
def test_production_runconfig_looks_match_bandwidth(monkeypatch, tmp_path, gunw_modes, bandwidth):
    # On a frame with production GUNWs in two modes, a pair must get the looks of its own frequency A bandwidth.
    monkeypatch.chdir(tmp_path)

    class Gunw:
        """A stand-in CMR result and asf_search result for one production GUNW of a mode."""

        def __init__(self, mode: str) -> None:
            self.name = f'NISAR_L2_PR_GUNW_023_002_A_163_029_{mode}_{TIMES}_P05023_N_F_J_001'

        def data_links(self) -> list[str]:
            return [f'https://example.com/{self.name}/{self.name}.h5']

        def find_urls(self, pattern: str) -> list[str]:
            return [f'https://example.com/{self.name}/{self.name}.rc.yaml']

    def download_runconfig(url: str, path: str, filename: str) -> None:
        # Write a runconfig carrying the production looks of the GUNW's bandwidth.
        crossmul_rg, crossmul_az, unwrap_rg, unwrap_az = PRODUCTION_LOOKS[url.split('_')[9][:2]]
        processing = {
            'crossmul': {'range_looks': crossmul_rg, 'azimuth_looks': crossmul_az},
            'phase_unwrap': {'range_looks': unwrap_rg, 'azimuth_looks': unwrap_az},
        }
        (tmp_path / filename).write_text(yaml.safe_dump({'runconfig': {'groups': {'processing': processing}}}))

    monkeypatch.setattr(runconfig, 'search_nisar', lambda *args, **kwargs: [Gunw(mode) for mode in gunw_modes])
    monkeypatch.setattr(
        runconfig.asf, 'granule_search', lambda name: Gunw(name.split('_')[9] + '_' + name.split('_')[10])
    )
    monkeypatch.setattr(runconfig.asf, 'download_url', download_runconfig)

    template = runconfig.get_gunw_template('002_A_163', int(bandwidth))
    processing = template['runconfig']['groups']['processing']
    crossmul, unwrap = processing['crossmul'], processing['phase_unwrap']
    looks = (crossmul['range_looks'], crossmul['azimuth_looks'], unwrap['range_looks'], unwrap['azimuth_looks'])
    assert looks == PRODUCTION_LOOKS[bandwidth]
    # The downloaded file is cleaned up once read.
    assert not (tmp_path / 'temp.yaml').exists()


@pytest.mark.parametrize('fallback', ['gunw_fallback_05', 'gunw_fallback_20', 'gunw_fallback_40', 'gunw_fallback_77'])
def test_fallback_runconfig_passes_the_isce3_schema(tmp_path, monkeypatch, fallback):
    # isce3 checks the runconfig against its own schema at the start of a run, so a release that changes
    # the schema would stop every pair that uses a fallback.
    import yamale
    from nisar.workflows import helpers

    monkeypatch.chdir(tmp_path)
    scene = 'NISAR_L1_PR_RSLC_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001'
    template = yaml.safe_load((Path(runconfig.__file__).parents[1] / 'schemas' / f'{fallback}.yaml').read_text())
    yaml_path = runconfig.get_config(
        f'{scene}.h5',
        f'{scene}.h5',
        'a.xml',
        'b.xml',
        'a.nc',
        'b.nc',
        'dem.tif',
        'tec.json',
        'water.tif',
        template,
        subset_utm=None,
        output_epsg=32637,
    )
    schema = yamale.make_schema(f'{helpers.WORKFLOW_SCRIPTS_DIR}/schemas/insar.yaml', parser='ruamel')
    yamale.validate(schema, yamale.make_data(str(yaml_path), parser='ruamel'))

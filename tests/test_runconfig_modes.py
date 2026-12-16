"""Issue 46: the runconfig template a pair gets, per radar mode.

The modes are the RSLC mode and polarization name fields found in one 12-day cycle of
NISAR_L1_RSLC_PROVISIONAL_V1 (8 to 20 August 2026).
"""

import pytest
import yaml

from hyp3_isce3 import process


# RSLC name fields <bandwidth A><bandwidth B>_<polarization A><polarization B>, 00 / NA = band absent.
MODES = [
    '4005_DHDH',
    '4005_SHSH',
    '2005_DHDH',
    '2005_SHSH',
    '2005_QPDH',
    '2005_DVDV',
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


def _template_processing(monkeypatch, tmp_path, mode: str) -> dict:
    """Return the processing group of the fitted template for a mode on a frame with no production GUNW."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(process, 'search_nisar', _no_gunw)
    template = process.get_template_yaml('034_A_038', int(mode[:2]))
    held = _held_polarizations(mode)
    process.fit_template_to_rslcs(template, held, held)
    return yaml.safe_load(template.read_text())['runconfig']['groups']['processing']


@pytest.mark.parametrize('mode', MODES)
def test_template_polarizations(monkeypatch, tmp_path, mode):
    # Each frequency and polarization the runconfig lists must be in the RSLCs, or isce3 stops at its
    # runconfig check (nisar.workflows.runconfig.RunConfig.prep_frequency_and_polarizations).
    processing = _template_processing(monkeypatch, tmp_path, mode)
    held = _held_polarizations(mode)
    assert processing['input_subset']['list_of_frequencies'] == {'A': sorted(held['frequencyA'])}
    # The pre-crop check agrees.
    listed = process.get_processed_polarizations(tmp_path / 'temp.yaml')[0]
    process.check_polarizations(held, held, listed)


@pytest.mark.parametrize('mode', NO_FREQUENCY_A_MODES)
def test_template_needs_frequency_a(monkeypatch, tmp_path, mode):
    with pytest.raises(ValueError, match='share no frequency A polarization'):
        _template_processing(monkeypatch, tmp_path, mode)


@pytest.mark.parametrize('mode', MODES)
def test_template_ionosphere_band(monkeypatch, tmp_path, mode):
    # A side-band ionosphere method needs frequency B to hold a co-polarization processed on frequency A.
    processing = _template_processing(monkeypatch, tmp_path, mode)
    ionosphere = processing['ionosphere_phase_correction']
    if ionosphere['enabled'] and ionosphere['spectral_diversity'] in SIDE_BAND_METHODS:
        co_pols = {'HH', 'VV'} & set(processing['input_subset']['list_of_frequencies']['A'])
        assert co_pols & set(_held_polarizations(mode).get('frequencyB', []))


@pytest.mark.parametrize('mode', [mode for mode in MODES if mode[:2] in PRODUCTION_LOOKS])
def test_template_looks(monkeypatch, tmp_path, mode):
    # The multilook looks must be the ones production uses for this frequency A bandwidth.
    processing = _template_processing(monkeypatch, tmp_path, mode)
    crossmul, unwrap = processing['crossmul'], processing['phase_unwrap']
    looks = (crossmul['range_looks'], crossmul['azimuth_looks'], unwrap['range_looks'], unwrap['azimuth_looks'])
    assert looks == PRODUCTION_LOOKS[mode[:2]]


def test_template_5mhz(monkeypatch, tmp_path):
    # The issue 46 pair (VV on a 5 MHz frequency A, HH on frequency B): VV is processed with the looks
    # scaled to 5 MHz, the ionosphere correction is off, and the crop keeps VV only.
    processing = _template_processing(monkeypatch, tmp_path, '0505_SVSH')
    assert processing['input_subset']['list_of_frequencies'] == {'A': ['VV']}
    assert processing['crossmul'] == {'range_looks': 1, 'azimuth_looks': 6}
    assert (processing['phase_unwrap']['range_looks'], processing['phase_unwrap']['azimuth_looks']) == (2, 16)
    assert processing['dense_offsets']['skip_range'] == 10
    assert processing['ionosphere_phase_correction']['enabled'] is False
    assert process.get_processed_polarizations(tmp_path / 'temp.yaml') == ({'A': ['VV']}, ['VV'])


def test_fit_template_processes_common_polarizations(tmp_path):
    def fitted(reference: list[str], secondary: list[str]) -> list[str]:
        template = tmp_path / 'template.yaml'
        listed = {'input_subset': {'list_of_frequencies': {'A': ['HH']}}}
        template.write_text(yaml.safe_dump({'runconfig': {'groups': {'processing': listed}}}))
        process.fit_template_to_rslcs(template, {'frequencyA': reference}, {'frequencyA': secondary})
        return yaml.safe_load(template.read_text())['runconfig']['groups']['processing']['input_subset'][
            'list_of_frequencies'
        ]['A']

    # Every polarization both hold is processed, co-pol or cross-pol, whatever the template listed.
    assert fitted(['HH', 'HV'], ['HH', 'HV']) == ['HH', 'HV']
    assert fitted(['HH', 'HV', 'VH', 'VV'], ['HH', 'HV', 'VH', 'VV']) == ['HH', 'HV', 'VH', 'VV']
    assert fitted(['VV'], ['VV']) == ['VV']
    assert fitted(['HV'], ['HV']) == ['HV']
    # A polarization only one RSLC holds is left out.
    assert fitted(['HH', 'HV'], ['HH']) == ['HH']
    with pytest.raises(ValueError, match='share no frequency A polarization'):
        fitted(['HH'], ['VV'])


# Mode pairs seen together on one frame's production GUNWs (e.g. 002_A_163 and 002_A_035), in both listing orders.
FRAME_GUNW_MODES = [('2000_SH', '4000_SH'), ('4000_SH', '2000_SH'), ('4000_SH', '7700_SH'), ('7700_SH', '4000_SH')]


@pytest.mark.parametrize('gunw_modes,bandwidth', [(modes, mode[:2]) for modes in FRAME_GUNW_MODES for mode in modes])
def test_production_runconfig_looks_match_bandwidth(monkeypatch, tmp_path, gunw_modes, bandwidth):
    # On a frame with production GUNWs in two modes, a pair must get the looks of its own frequency A bandwidth.
    monkeypatch.chdir(tmp_path)

    class Gunw:
        """A stand-in CMR result and asf_search result for one production GUNW of a mode."""

        def __init__(self, mode: str) -> None:
            self.name = f'NISAR_L2_PR_GUNW_023_002_A_163_029_{mode}_GUNW'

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

    monkeypatch.setattr(process, 'search_nisar', lambda *args, **kwargs: [Gunw(mode) for mode in gunw_modes])
    monkeypatch.setattr(
        process.asf, 'granule_search', lambda name: Gunw(name.split('_')[9] + '_' + name.split('_')[10])
    )
    monkeypatch.setattr(process.asf, 'download_url', download_runconfig)

    template = process.get_template_yaml('002_A_163', int(bandwidth))
    processing = yaml.safe_load(template.read_text())['runconfig']['groups']['processing']
    crossmul, unwrap = processing['crossmul'], processing['phase_unwrap']
    looks = (crossmul['range_looks'], crossmul['azimuth_looks'], unwrap['range_looks'], unwrap['azimuth_looks'])
    assert looks == PRODUCTION_LOOKS[bandwidth]

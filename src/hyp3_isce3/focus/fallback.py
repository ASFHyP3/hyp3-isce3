"""Focus a frame that has no production RSLC, as on a low-latency run before JPL has made one.

A production runconfig gives the settings, the ancillary files, the L0Bs and the output times. Without
one, :func:`fallback_inputs` finds each of them another way: the shipped fallback runconfig, the newest
ancillary files, the frame polygon's time span, and every L0B segment of the pass that covers it.
Nothing here runs when a production runconfig exists.
"""

import logging
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import earthaccess
import geopandas as gpd
import isce3
import numpy as np
import shapely
import yaml
from nisar.products.readers.orbit import load_orbit_from_xml

import hyp3_isce3
from hyp3_isce3.focus.pulses import to_datetime
from hyp3_isce3.names import decode_name
from hyp3_isce3.search import search_nisar


log = logging.getLogger(__name__)


def get_fallback_template(l0b_name: str, frame: int) -> dict:
    """Load the shipped fallback runconfig and fill in the frame's geometry and granule ID.

    The fallback's output_grid times are blank, so its frame-specific fields come from the L0B name and
    the track-frame database.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number.

    Returns:
        The runconfig template.
    """
    fallback = Path(hyp3_isce3.__file__).parent / 'schemas' / 'focus_fallback.yaml'
    runconfig = yaml.safe_load(fallback.read_text())

    l0b = decode_name(l0b_name, 'L0B')
    groups = runconfig['runconfig']['groups']
    groups['geometry'].update(
        {
            'relative_orbit_number': int(l0b['track']),
            'frame_number': frame,
            'cycle_number': int(l0b['cycle']),
            'orbit_direction': 'Ascending' if l0b['direction'] == 'A' else 'Descending',
            'track_frame_polygon': get_frame_polygon(int(l0b['track']), frame),
        }
    )
    # Same layout as a production RSLC ID; isce3 fills the {...} tokens.
    groups['primary_executable']['composite_release_id'] = l0b['crid']
    groups['primary_executable']['partial_granule_id'] = (
        f'NISAR_L1_OD_RSLC_{l0b["cycle"]}_{l0b["track"]}_{l0b["direction"]}_{frame:03d}_{{MODE}}_{{POLE}}_A_'
        f'{{StartDateTime}}_{{EndDateTime}}_{l0b["crid"]}_N_{{C}}_A_001'
    )
    # The L0B input stays in the template so the caller reads it the same way as a production one.
    groups['input_file_group']['input_file_path'] = [f'{l0b_name}.h5']
    return runconfig


def get_ancillary_by_time(short_name: str, patterns: list[str], start: datetime, end: datetime) -> str:
    """Download the newest file covering [start, end], trying patterns from most to least accurate."""
    temporal = (start.strftime('%Y-%m-%d %H:%M:%S'), end.strftime('%Y-%m-%d %H:%M:%S'))
    for pattern in patterns:
        results = earthaccess.search_data(short_name=short_name, granule_name=pattern, temporal=temporal)
        if results:
            break
    else:
        raise RuntimeError(f'No {short_name} file matching {patterns} covers {temporal}')
    files = sorted(earthaccess.download(results))
    log.info(f'Using {Path(files[-1]).name}')
    return str(files[-1])


def get_newest_ancillary(short_name: str, prefix: str) -> str:
    """Download the newest granule whose name starts with prefix; names end in a date and version, so sort works."""
    results = earthaccess.search_data(short_name=short_name, granule_name=f'{prefix}*')
    if not results:
        raise RuntimeError(f'No {prefix}* granule found in {short_name}')
    newest = max(results, key=lambda g: g['umm']['GranuleUR'])
    log.info(f'Using {newest["umm"]["GranuleUR"]}')
    return str(earthaccess.download([newest])[0])


def get_latest_ancillaries(start: datetime, end: datetime) -> dict:
    """Pick ancillary files for an L0B with no production runconfig: by time, and newest calibration.

    Args:
        start: L0B start time.
        end: L0B end time.

    Returns:
        Local path of each ancillary file, keyed by runconfig field.
    """
    return {
        # Most to least accurate: precise, medium, near-real-time, then forecast orbit ephemeris.
        'orbit': get_ancillary_by_time('NISAR_OE', ['*POE*', '*MOE*', '*NOE*', '*FOE*'], start, end),
        # L-band radar pointing, most to least accurate: precise, near-real-time, then forecast.
        'pointing': get_ancillary_by_time(
            'NISAR_RP', ['NISAR_ANC_L_PR_PRP*', 'NISAR_ANC_L_PR_NRP*', 'NISAR_ANC_L_PR_FRP*'], start, end
        ),
        'external_calibration': get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_LSAR_EXT_CAL_'),
        'internal_calibration': get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_LSAR_INT_CAL_'),
        'antenna_pattern': get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_ANTPAT_'),
    }


def get_frame_polygon(track: int, frame: int) -> str:
    """Read a frame's polygon from the newest NISAR track-frame database, as GeoJSON."""
    gpkg = get_newest_ancillary('NISAR_ANC_AUX', 'NISAR_TrackFrame_L_')
    frames = gpd.read_file(gpkg)
    match = frames[(frames.track == track) & (frames.frame == frame)]
    if match.empty:
        raise ValueError(f'Track {track} frame {frame} not in {Path(gpkg).name}')
    return shapely.to_geojson(match.geometry.iloc[0])


def get_frame_times(
    orbit_path: str, track_frame_polygon: str, near: tuple[datetime, datetime]
) -> tuple[datetime, datetime]:
    """Find the zero-Doppler time span of a frame polygon, to cut the focus output to that frame.

    Each polygon vertex (on the ellipsoid) is projected to radar time with geo2rdr; the frame spans
    the earliest to the latest vertex time. On production frames this lands within 1 s of the
    production output_grid times, which are whole seconds. :func:`cut_to_raw` then rounds it.

    Args:
        orbit_path: Path of the orbit XML file.
        track_frame_polygon: Frame polygon as GeoJSON.
        near: Start and end of the named L0B, to pick this pass of a multi-pass orbit file.

    Returns:
        start_time: Zero-Doppler time of the frame's first line (UTC).
        end_time: Zero-Doppler time of the frame's last line (UTC).
    """
    # Crop the orbit to the pass, so geo2rdr's search starts on this pass of a multi-pass orbit
    # file. The margin keeps vertices of a frame that extends past the L0B inside the orbit.
    margin = timedelta(seconds=60)
    orbit = load_orbit_from_xml(orbit_path)
    orbit = orbit.crop(isce3.core.DateTime(near[0] - margin), isce3.core.DateTime(near[1] + margin), 3)

    times = []
    for lon, lat in shapely.get_coordinates(shapely.from_geojson(track_frame_polygon)):
        llh = np.array([np.radians(lon), np.radians(lat), 0.0])
        # With zero Doppler the solved time does not depend on the wavelength; the L-band one is given.
        # NISAR looks left; geo2rdr does not converge on the wrong side.
        t, _ = isce3.geometry.geo2rdr(
            llh, isce3.core.Ellipsoid(), orbit, isce3.core.LUT2d(), 0.24, isce3.core.LookSide.Left
        )
        times.append(t)

    # Orbit times are seconds since its reference epoch; isce3 prints nanoseconds, Python keeps microseconds.
    epoch = to_datetime(orbit.reference_epoch)
    return epoch + timedelta(seconds=min(times)), epoch + timedelta(seconds=max(times))


def find_l0b_segments(l0b_name: str, start: datetime, end: datetime) -> list[earthaccess.DataGranule]:
    """Find every L0B segment of the named L0B's pass that overlaps a time span, for a frame with no production RSLC.

    A frame that crosses a radar mode switch is focused from two or three segments. On frames JPL produced,
    this picks production's segments, except where production splits a frame by mode (a 5 MHz-only segment
    next to a 40 MHz one is a separate RSLC), so those frames take production's list instead. Like production,
    no segment is added for the synthetic aperture alone (about 4 s before the output start), so where a
    segment ends just before the frame, its first lines are focused from a cut aperture. The named L0B is
    used at the version given, each other segment at its preferred version (highest CRID, then newest reissue),
    so a segment that exists only under another CRID than the named L0B's is still found.

    Args:
        l0b_name: Name of an L0B of the pass, which must overlap the span.
        start: Start of the output span (UTC).
        end: End of the output span (UTC).

    Returns:
        The segments, in time order.
    """
    l0b = decode_name(l0b_name, 'L0B')
    pattern = f'NISAR_L0_*_RRSD_{l0b["cycle"]}_{l0b["track"]}_{l0b["direction"]}_*'
    # Segment names carry whole seconds, so an overlap of a second or less cannot be told from none;
    # production leaves such a segment out (019_A_021 2026-12-12 drops a 238S segment named one second before its end).
    second = timedelta(seconds=1)
    # search_nisar sorts the preferred version first, so the first granule seen of each segment is kept.
    segments: dict[tuple, earthaccess.DataGranule] = {}
    named = {}
    for granule in search_nisar('L0B', 'RRSD', granule_name=pattern):
        fields = decode_name(granule['umm']['GranuleUR'], 'L0B')
        if fields['end_time'] > start + second and fields['start_time'] < end - second:
            key = (fields['radar_mode'], fields['start_time'], fields['end_time'])
            segments.setdefault(key, granule)
            if granule['umm']['GranuleUR'] == l0b_name:
                named[key] = granule
    if not segments:
        raise ValueError(f'No L0B of pass {pattern} overlaps {start} to {end}')
    keys = sorted(segments, key=lambda key: key[1])

    # Adjoining segments share a boundary second; a longer gap is missing raw.
    for (_, _, previous_end), (_, next_start, _) in pairwise(keys):
        if next_start - previous_end > second:
            raise ValueError(f'No L0B covers {previous_end} to {next_start}; the raw data of that gap is missing')
    if not named:
        raise ValueError(f'{l0b_name} does not overlap the frame; name an L0B of the pass that does')
    segments.update(named)

    names = [segments[key]['umm']['GranuleUR'] for key in keys]
    log.info(f'L0B segments covering {start} to {end}: {names}')
    return [segments[key] for key in keys]


def fallback_inputs(l0b_name: str, frame: int) -> tuple[dict, dict, list[earthaccess.DataGranule]]:
    """Everything a focus takes from a production runconfig, for a frame that has none.

    Args:
        l0b_name: Name of the L0B granule.
        frame: Frame number to focus.

    Returns:
        runconfig: The fallback runconfig template, with the frame's geometry and, as its output times, the
            frame polygon's start and end (UTC). :func:`pulses.cut_to_raw` then cuts them to the L0Bs.
        ancillaries: Local path of each ancillary file, keyed by runconfig field.
        l0b_granules: Every L0B segment of the pass that covers the frame, in time order.
    """
    log.warning(
        f'No production RSLC found from {l0b_name} on frame {frame}; using the fallback runconfig, '
        'cut to the frame polygon.'
    )
    runconfig = get_fallback_template(l0b_name, frame)
    l0b = decode_name(l0b_name, 'L0B')
    ancillaries = get_latest_ancillaries(l0b['start_time'], l0b['end_time'])
    groups = runconfig['runconfig']['groups']
    polygon = groups['geometry']['track_frame_polygon']
    frame_times = get_frame_times(ancillaries['orbit'], polygon, (l0b['start_time'], l0b['end_time']))
    groups['processing']['output_grid'].update({'start_time': frame_times[0], 'end_time': frame_times[1]})
    return runconfig, ancillaries, find_l0b_segments(l0b_name, *frame_times)

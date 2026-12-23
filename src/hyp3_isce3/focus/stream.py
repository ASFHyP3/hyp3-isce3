"""Stream an L0B over HTTPS: a skeleton of the file, then the pulses a focus needs into it.

The skeleton holds every other dataset whole, so the focus matches a full-L0B focus on the same grid.
"""

import contextlib
import gc
import logging
from collections.abc import Iterator
from pathlib import Path

import earthaccess
import h5py
import shapely


log = logging.getLogger(__name__)

# Pulses copied per read of the signal arrays (chunked 512 pulses, so this reads whole chunk rows).
BLOCK_PULSES = 2048


@contextlib.contextmanager
def open_remote_l0b(granule: earthaccess.DataGranule) -> Iterator[h5py.File]:
    """Open an L0B granule's raw .h5 over HTTPS as an h5py handle (no download), closing every granule file after.

    Never walk this handle with visititems: an object visit makes HDF5 walk the signal arrays'
    chunk indexes, whose nodes are spread through the file, which streams the whole file.
    """
    name = granule['umm']['GranuleUR']
    # h5py holds its lock while it waits on fsspec's event-loop thread for remote bytes. A garbage collection on
    # that thread that frees a leftover h5py object waits on the same lock: a deadlock, seen when streaming a
    # second L0B (h5py/h5py#2019). So collect here, on this thread, and not at all while the remote file is open.
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    # earthaccess.open handles auth and block-caches reads; the granule also carries a QA stats file.
    files = earthaccess.open([granule])
    try:
        h5_files = [f for f in files if str(f.path).endswith(f'{name}.h5')]
        if not h5_files:
            raise RuntimeError(f'No {name}.h5 among the granule files')
        # Closing the h5py handle does not close the remote file under it, so close each one here.
        with h5py.File(h5_files[0], 'r', driver='fileobj') as h5:
            yield h5
    finally:
        for f in files:
            f.close()
        if gc_was_enabled:
            gc.enable()


def is_signal(dataset: h5py.Dataset) -> bool:
    """The BFPQ-encoded signal arrays: 2-D with a compound (r, i) dtype."""
    return dataset.ndim == 2 and dataset.dtype.fields is not None


def write_skeleton(src: h5py.File, skeleton_path: str | Path) -> Path:
    """Copy an L0B with the signal arrays left empty: full structure, every other dataset whole.

    The tree is walked by name (see open_remote_l0b). The signal arrays keep their shape and
    chunking, so isce3 reads the skeleton as the L0B once fill_pulses has written its pulse window.

    Args:
        src: Open source L0B (typically a remote handle).
        skeleton_path: Path of the skeleton to write.

    Returns:
        skeleton_path: Path of the written skeleton.
    """
    skeleton_path = Path(skeleton_path)
    with h5py.File(skeleton_path, 'w') as dst:
        dst.attrs.update(src.attrs)

        def copy_group(group: h5py.Group, path: str) -> None:
            for name in group:
                obj = group[name]
                child = f'{path}/{name}' if path else name
                if isinstance(obj, h5py.Group):
                    dst.require_group(child).attrs.update(obj.attrs)
                    copy_group(obj, child)
                elif is_signal(obj):
                    empty = dst.create_dataset(
                        child,
                        shape=obj.shape,
                        dtype=obj.dtype,
                        chunks=obj.chunks,
                        compression=obj.compression,
                        compression_opts=obj.compression_opts,
                    )
                    empty.attrs.update(obj.attrs)
                else:
                    dst.copy(obj, child)

        copy_group(src, '')
    log.info(f'Wrote L0B skeleton: {skeleton_path} ({skeleton_path.stat().st_size / 1e6:.0f} MB)')
    return skeleton_path


def fill_pulses(skeleton_path: str, windows: dict[str, tuple[int, int]], src: h5py.File) -> None:
    """Write the pulse windows of every signal array from src into the skeleton.

    Every polarization is filled, not only the focused ones: for quad-pol data the focus reads the
    noise-only pulses of the other transmit's array.

    Args:
        skeleton_path: Path of the skeleton (signal arrays empty).
        windows: {tx: (start, stop)} from pulses.pulse_windows.
        src: Handle the signal arrays are read from (typically the remote L0B).
    """
    with h5py.File(skeleton_path, 'r+') as dst:
        signals = []

        def collect(path: str, obj: h5py.Group | h5py.Dataset) -> None:
            if isinstance(obj, h5py.Dataset) and is_signal(obj):
                signals.append(path)

        dst.visititems(collect)  # local, and the visit only reads object headers
        for path in signals:
            txs = [tx for tx in windows if f'/tx{tx}/' in f'/{path}/']
            if not txs:
                raise ValueError(f'No pulse window for signal array {path}; windows are for tx {sorted(windows)}')
            start, stop = windows[txs[0]]
            for i in range(start, stop, BLOCK_PULSES):
                j = min(i + BLOCK_PULSES, stop)
                dst[path][i:j] = src[path][i:j]
    log.info(f'Streamed pulses {windows} of {len(signals)} signal arrays into {skeleton_path}')


def get_l0b_footprint(granule: earthaccess.DataGranule) -> shapely.Polygon:
    """Read an L0B granule's ground footprint from its CMR metadata."""
    geometry = granule['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']
    points = geometry['GPolygons'][0]['Boundary']['Points']
    return shapely.Polygon([(p['Longitude'], p['Latitude']) for p in points])

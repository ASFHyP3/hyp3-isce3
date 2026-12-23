"""Everything this package overrides in isce3's focus workflow, in one place to check when the isce3 pin moves.

Both are applied only while the focus runs. read_filled_pulses is on for every focus, since every focus
reads streamed pulses from L0B skeletons; only_polarizations is on only for --polarizations.
"""

import contextlib
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from pathlib import Path

from nisar.mixed_mode import PolChannelSet
from nisar.products.readers.Raw import open_rrsd
from nisar.products.readers.Raw.Raw import RawBase
from nisar.workflows import focus as nisar_focus

from hyp3_isce3.focus.rfi import RfiBlocks, align_rfi_spans


@contextlib.contextmanager
def only_polarizations(polarizations: list[str] | None) -> Iterator[None]:
    """Restrict the isce3 focus to the given polarizations, in every frequency the L0B carries.

    The focus runconfig has no channel selection: isce3 focuses every channel it finds through
    PolChannelSet.from_raw. Filtering there, rather than the output mode, also keeps the product's
    mixed-mode flag false, since isce3 sets that flag by comparing from_raw with the output mode.

    Args:
        polarizations: Polarizations to keep, e.g. ['HH']. None keeps every channel.
    """
    if not polarizations:
        yield
        return

    from_raw = PolChannelSet.__dict__['from_raw']

    def from_raw_kept(cls: type, raw: RawBase) -> PolChannelSet:
        channels = from_raw.__func__(cls, raw)
        kept = cls(channel for channel in channels if channel.pol in polarizations)
        if not kept:
            raise ValueError(f'None of {polarizations} are in the L0B, which has {sorted(c.pol for c in channels)}')
        return kept

    PolChannelSet.from_raw = classmethod(from_raw_kept)
    try:
        yield
    finally:
        PolChannelSet.from_raw = from_raw


@contextlib.contextmanager
def read_filled_pulses(
    skeleton_paths: list[str], all_windows: list[dict[str, tuple[int, int]]], all_blocks: list[RfiBlocks] | None
) -> Iterator[None]:
    """Run the focus on the filled skeleton: RFI-aligned span, and an error if it would read unfilled pulses.

    The focus picks its pulses by bisecting each channel's pulse times against nisar_focus.total_bounds;
    that is patched to widen the span (align_rfi_blocks) and to check it against the filled windows.
    Unfilled pulses would otherwise read silently as zeros. The focus must call it exactly once (as
    isce3 0.25 does); any other count means the patch did not govern the read, which is an error.

    Args:
        skeleton_paths: Paths of the filled skeletons, the focus inputs, in time order.
        all_windows: {tx: (start, stop)} that fill_pulses wrote into each skeleton.
        all_blocks: The production run's RFI blocks of each L0B, or None.
    """
    orig_total = nisar_focus.total_bounds
    raws = [open_rrsd(path) for path in skeleton_paths]
    epoch = nisar_focus.get_total_grid_bounds(skeleton_paths)[0]
    calls = 0

    def total_bounds(blocks_bounds: list) -> tuple[float, float]:
        nonlocal calls
        calls += 1
        begin, end = orig_total(blocks_bounds)
        if all_blocks is not None:
            begin, end = align_rfi_spans(all_blocks, begin, end)
        for path, raw, windows in zip(skeleton_paths, raws, all_windows, strict=True):
            for tx, (start, stop) in windows.items():
                times, _ = raw.getRadarGrid(raw.frequencies[0], tx=tx, epoch=epoch)
                first, last = bisect_left(times, begin), bisect_right(times, end)
                # A file the span does not reach reads no pulses (first == last) and needs none streamed.
                if first < last and not (start <= first and last <= stop):
                    raise ValueError(
                        f'The focus would read tx{tx} pulses [{first}, {last}) of {Path(path).name} '
                        f'outside the streamed [{start}, {stop})'
                    )
        return begin, end

    nisar_focus.total_bounds = total_bounds
    try:
        yield
    finally:
        nisar_focus.total_bounds = orig_total
    if calls != 1:
        raise RuntimeError(f'The focus called total_bounds {calls} times, not once; the pulse span went unchecked')

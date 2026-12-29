"""Match a subset focus to the tone-rank RFI blocks of the full-frame focus.

Tone-rank mitigates RFI in blocks of pulses, counted per L0B from the first pulse the focus reads of it.
A subset focus reads fewer pulses, so it widens its read to start and end on production's block edges.
"""

import logging
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nisar.products.readers.Raw import open_rrsd
from nisar.workflows import focus as nisar_focus

from hyp3_isce3.focus.pulses import FocusGeometry, needed_raw_span


log = logging.getLogger(__name__)


@dataclass
class RfiBlocks:
    """The tone-rank RFI blocks of the full-frame (production) focus, on one transmit polarization's pulses."""

    tx: str
    times: np.ndarray  # pulse times of the full file, s since the focus's grid epoch
    start: int  # first pulse the full-frame focus reads
    stop: int  # one past the last
    size: int  # pulses per block


def production_rfi_blocks(
    cfg: nisar_focus.Struct, geometry: FocusGeometry, skeleton_paths: list[str], polarizations: list[str] | None
) -> list[RfiBlocks] | None:
    """The tone-rank RFI blocks of a full-frame focus, one per L0B, or None when the runconfig does not use tone-rank.

    The focus cuts each L0B's pulses into its own blocks, from the first pulse it reads of that L0B.

    Args:
        cfg: The loaded runconfig's groups, naming the skeletons and carrying the frame's output grid.
        geometry: focus_geometry(cfg).
        skeleton_paths: Paths of the skeletons, in the runconfig's (time) order.
        polarizations: The polarizations to focus; None focuses every channel.
    """
    rfi = cfg.processing.radio_frequency_interference
    # Only tone-rank mitigation changes the pulses block by block (detection alone leaves them as read).
    if not (rfi.detection_enabled and rfi.mitigation_enabled and rfi.mitigation_algorithm.lower() == 'tone-rank'):
        return None
    raws = [open_rrsd(path) for path in skeleton_paths]
    txs = {
        pol[0]
        for raw in raws
        for frequency in raw.frequencies
        for pol in raw.polarizations[frequency]
        if not polarizations or pol in polarizations
    }
    # Each transmit has its own pulse axis and so its own blocks, but focus reads one span for all.
    if len(txs) != 1:
        raise NotImplementedError(
            f'RFI block alignment needs one transmit polarization; focusing tx {sorted(txs)}. '
            'Pass --polarizations with a single transmit (e.g. HH HV) to subset this L0B.'
        )
    (tx,) = txs
    epoch, begin, end = needed_raw_span(cfg, geometry)
    all_blocks = []
    for path, raw in zip(skeleton_paths, raws):
        times = np.asarray(raw.getRadarGrid(raw.frequencies[0], tx=tx, epoch=epoch)[0])
        blocks = RfiBlocks(tx, times, bisect_left(times, begin), bisect_right(times, end), rfi.tone_rank.block_dims[0])
        log.info(
            f'Full-frame focus reads tx{tx} pulses [{blocks.start}, {blocks.stop}) of {Path(path).name} '
            f'in RFI blocks of {blocks.size}'
        )
        all_blocks.append(blocks)
    return all_blocks


def align_rfi_blocks(blocks: RfiBlocks, begin: float, end: float) -> tuple[float, float]:
    """Widen the raw span [begin, end] so the pulses read tile into the same RFI blocks as the production run.

    The tone-rank step cuts the pulses read into blocks of blocks.size from the first pulse read, and
    slides its last block back to end at the last pulse (isce3.noise.noise_power_est_func.cpi_slice_gen).
    The window starts a whole number of blocks after the production run's first pulse and holds a
    whole number of blocks; if it reaches into the production run's slid last block it ends where the
    production run does, so its own last block slides back onto the same pulses. A span reaching past
    the production run's pulses is cut to them: production focused without those pulses too.

    Args:
        blocks: The production run's RFI blocks.
        begin: Start of the span the focus plans to read (s since the blocks' epoch).
        end: End of that span (s).

    Returns:
        The widened span, between pulse times so a bisection picks exactly the aligned pulses.
    """
    # A small difference from production remains: isce3's tone-rank step carries its block buffer between blocks.
    t, size = blocks.times, blocks.size
    first, last = bisect_left(t, begin), bisect_right(t, end)
    if first < blocks.start or last > blocks.stop:
        log.warning(
            f'The focus plans pulses [{first}, {last}) past production [{blocks.start}, {blocks.stop}); '
            "reading only production's, so the edge lines' aperture is cut as in production"
        )
    start = max(blocks.start, blocks.start + (first - blocks.start) // size * size)
    stop = start + math.ceil((last - start) / size) * size
    if stop > blocks.stop - size:
        stop = blocks.stop
    log.info(f'RFI block alignment: reading pulses [{start}, {stop}) of production [{blocks.start}, {blocks.stop})')
    # At a file end the span ends on the end pulse itself, so it reaches no pulse of a neighbouring L0B.
    begin = (t[start - 1] + t[start]) / 2 if start > 0 else t[0]
    end = (t[stop - 1] + t[stop]) / 2 if stop < len(t) else t[-1]
    return begin, end


def align_rfi_spans(all_blocks: list[RfiBlocks], begin: float, end: float) -> tuple[float, float]:
    """Widen the raw span [begin, end] so every L0B it reaches is read in production's RFI blocks.

    The focus reads one span from every L0B. Its start falls in the first L0B the span reaches and its
    end in the last; the L0Bs between are read whole. So the start is aligned on the first L0B's blocks
    and the end on the last's (:func:`align_rfi_blocks` on each, with the span cut to that L0B's pulses).

    Args:
        all_blocks: Production's RFI blocks of each L0B, in time order.
        begin: Start of the span the focus plans to read (s since the blocks' epoch).
        end: End of that span (s).

    Returns:
        The widened span.
    """
    aligned = []
    for blocks in all_blocks:
        first, last = max(begin, blocks.times[0]), min(end, blocks.times[-1])
        if first <= last:
            aligned.append(align_rfi_blocks(blocks, first, last))
    if not aligned:
        raise ValueError(f'The raw span [{begin}, {end}] reaches no pulse of the L0Bs')
    return aligned[0][0], aligned[-1][1]

"""Generic bearing measurement interface.

Defines the protocol that any bearing source (simulated GSM, real SDR, etc.)
must satisfy for the estimators to consume it.  The estimators depend only
on this interface, so swapping the measurement backend requires no estimator
changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Per-measurement data
# ---------------------------------------------------------------------------

@dataclass
class BearingMeasurement:
    """A single bearing observation from a known transmitter.

    This is the minimal data the estimators need.  Subclasses or wrappers
    may carry additional fields (ARFCN, cell_id, …) for logging or
    diagnostics.
    """

    station_position: NDArray   # (2,) transmitter x, y in metres
    bearing: float              # measured bearing in radians
    confidence: float = 1.0     # 0.0–1.0, used for weighting


# ---------------------------------------------------------------------------
# Per-timestep snapshot
# ---------------------------------------------------------------------------

@dataclass
class BearingSnapshot:
    """All bearing observations available at one timestep."""

    timestamp: float
    measurements: list[BearingMeasurement]


# ---------------------------------------------------------------------------
# Source protocol — anything that can produce bearing snapshots
# ---------------------------------------------------------------------------

@runtime_checkable
class BearingSource(Protocol):
    """Protocol for any system that yields sequential bearing snapshots.

    Implement this to plug a real SDR receiver or an alternative simulator
    into the estimator pipeline.
    """

    def __iter__(self) -> BearingSource: ...
    def __next__(self) -> BearingSnapshot: ...


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def snapshots_to_arrays(
    snapshots: list[BearingSnapshot],
    station_positions: NDArray,
) -> tuple[NDArray, NDArray, NDArray]:
    """Convert a list of BearingSnapshots to the dense (T, N) arrays.

    Parameters
    ----------
    snapshots : list of BearingSnapshot
    station_positions : (N, 2) reference ordering of stations

    Returns
    -------
    measurements : (T, N) bearing values (NaN where missing)
    valid_mask : (T, N) boolean
    confidences : (T, N) confidence values (0.0 where missing)
    """
    n_steps = len(snapshots)
    n_stations = len(station_positions)

    measurements = np.full((n_steps, n_stations), np.nan)
    valid_mask = np.zeros((n_steps, n_stations), dtype=bool)
    confidences = np.zeros((n_steps, n_stations))

    # Build a position → index lookup (match by proximity)
    for t, snap in enumerate(snapshots):
        for m in snap.measurements:
            dists = np.linalg.norm(station_positions - m.station_position, axis=1)
            idx = int(np.argmin(dists))
            if dists[idx] < 1.0:  # must be within 1 m to match
                measurements[t, idx] = m.bearing
                valid_mask[t, idx] = True
                confidences[t, idx] = m.confidence

    return measurements, valid_mask, confidences

"""GSM/2G AoA measurement simulator with noise, outliers, and dropout."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .geometry import bearing
from .bearing_interface import BearingMeasurement, BearingSnapshot


@dataclass
class GsmCell:
    """A single GSM transmitter (one sector of a BTS site)."""

    arfcn: int              # Absolute Radio Frequency Channel Number
    cell_id: int            # GSM Cell Identity (CI)
    position: NDArray       # (2,) x, y in metres
    bsic: int | None = None # Base Station Identity Code (NCC + BCC), optional
    sector_orientation: float | None = None  # boresight azimuth in radians, optional


@dataclass
class GsmAoAMeasurement:
    """A single passive AoA measurement from a decoded GSM broadcast."""

    timestamp: float
    arfcn: int
    cell_id: int
    measured_aoa: float     # radians, from receiver antenna
    true_aoa: float         # radians, ground-truth (simulation only)
    confidence: float       # 0.0–1.0
    is_los: bool | None = None  # True = LOS, False = NLOS, None = unknown


@dataclass
class GsmEnvironment:
    """GSM cell environment: the set of all known BTS transmitters.

    Acts as the cell-identity-to-location lookup table that the navigation
    system consults when it receives an AoA measurement tagged with
    (arfcn, cell_id).
    """

    cells: list[GsmCell] = field(default_factory=list)

    # --- lookup indices (built lazily) ---
    _by_cell_id: dict[int, int] | None = field(default=None, repr=False)
    _by_arfcn: dict[int, list[int]] | None = field(default=None, repr=False)

    def _build_indices(self) -> None:
        self._by_cell_id = {}
        self._by_arfcn = {}
        for idx, cell in enumerate(self.cells):
            self._by_cell_id[cell.cell_id] = idx
            self._by_arfcn.setdefault(cell.arfcn, []).append(idx)

    def lookup_by_cell_id(self, cell_id: int) -> GsmCell | None:
        if self._by_cell_id is None:
            self._build_indices()
        idx = self._by_cell_id.get(cell_id)  # type: ignore[union-attr]
        return self.cells[idx] if idx is not None else None

    def lookup_by_arfcn(self, arfcn: int) -> list[GsmCell]:
        if self._by_arfcn is None:
            self._build_indices()
        return [self.cells[i] for i in self._by_arfcn.get(arfcn, [])]  # type: ignore[union-attr]

    def positions_array(self) -> NDArray:
        """(N, 2) array of all cell positions, ordered by list index."""
        return np.array([c.position for c in self.cells], dtype=float)

    @property
    def n_cells(self) -> int:
        return len(self.cells)


def build_gsm_environment(
    site_positions: NDArray,
    sectors_per_site: int = 3,
    arfcn_start: int = 50,
    cell_id_start: int = 1000,
    bsic_start: int = 10,
) -> GsmEnvironment:
    """Create a GsmEnvironment from BTS site locations.

    Each site gets `sectors_per_site` sectors with sequential ARFCNs,
    cell IDs, BSICs, and evenly-spaced sector orientations.

    Parameters
    ----------
    site_positions : (N, 2) array of BTS site (x, y) positions
    sectors_per_site : sectors per physical site
    arfcn_start : first ARFCN to assign
    cell_id_start : first cell_id to assign
    bsic_start : first BSIC to assign
    """
    cells: list[GsmCell] = []
    counter = 0
    for site_idx, pos in enumerate(site_positions):
        for sec in range(sectors_per_site):
            orientation = sec * (2 * np.pi / sectors_per_site)
            cells.append(GsmCell(
                arfcn=arfcn_start + counter,
                cell_id=cell_id_start + counter,
                position=np.asarray(pos, dtype=float),
                bsic=bsic_start + counter,
                sector_orientation=orientation,
            ))
            counter += 1
    return GsmEnvironment(cells=cells)


def simulate_gsm_aoa_measurements(
    uav_positions: NDArray,
    env: GsmEnvironment,
    dt: float = 0.5,
    noise_std: float = 0.05,
    outlier_prob: float = 0.05,
    dropout_prob: float = 0.1,
    nlos_prob: float = 0.15,
    nlos_extra_noise: float = 0.15,
    rng: np.random.Generator | None = None,
) -> tuple[list[list[GsmAoAMeasurement]], NDArray, NDArray, NDArray]:
    """Simulate passive AoA measurements from GSM broadcast channels.

    The UAV passively receives GSM BCCH carriers, decodes cell identity
    (ARFCN + CI), and estimates AoA.  This function simulates that process
    with configurable noise, outliers, dropout, and NLOS.

    Parameters
    ----------
    uav_positions : (T, 2) UAV positions over time
    env : GsmEnvironment with all known cells
    dt : time step between positions (seconds)
    noise_std : Gaussian bearing noise std for LOS (radians)
    outlier_prob : probability of a spurious bearing per cell per step
    dropout_prob : probability of missing a cell per step
    nlos_prob : probability that a received signal is NLOS
    nlos_extra_noise : additional noise std for NLOS paths (radians)
    rng : random number generator

    Returns
    -------
    structured : list[list[GsmAoAMeasurement]]
        Per-timestep list of decoded measurements.
    measurements : (T, N) array of bearing values (NaN = dropout).
        Column order matches env.cells.
    valid_mask : (T, N) boolean array.
    confidences : (T, N) confidence values (0.0 where missing).
    """
    if rng is None:
        rng = np.random.default_rng()

    n_steps = len(uav_positions)
    n_cells = env.n_cells

    measurements = np.full((n_steps, n_cells), np.nan)
    valid_mask = np.zeros((n_steps, n_cells), dtype=bool)
    confidences = np.zeros((n_steps, n_cells))
    structured: list[list[GsmAoAMeasurement]] = [[] for _ in range(n_steps)]

    for t in range(n_steps):
        timestamp = t * dt
        for s, cell in enumerate(env.cells):
            if rng.random() < dropout_prob:
                continue

            true_aoa = bearing(cell.position, uav_positions[t])
            is_los = rng.random() >= nlos_prob

            if rng.random() < outlier_prob:
                measured = rng.uniform(-np.pi, np.pi)
                confidence = 0.1 + rng.random() * 0.2
            else:
                noise = rng.normal(0, noise_std)
                if not is_los:
                    noise += rng.normal(0, nlos_extra_noise)
                measured = true_aoa + noise

                dist = np.linalg.norm(cell.position - uav_positions[t])
                dist_factor = max(0.3, 1.0 - dist / 2000.0)
                los_factor = 1.0 if is_los else 0.5
                confidence = float(np.clip(dist_factor * los_factor, 0.1, 1.0))

            measurements[t, s] = measured
            valid_mask[t, s] = True
            confidences[t, s] = confidence

            structured[t].append(GsmAoAMeasurement(
                timestamp=timestamp,
                arfcn=cell.arfcn,
                cell_id=cell.cell_id,
                measured_aoa=float(measured),
                true_aoa=float(true_aoa),
                confidence=confidence,
                is_los=is_los,
            ))

    return structured, measurements, valid_mask, confidences


def gsm_measurements_to_snapshots(
    structured: list[list[GsmAoAMeasurement]],
    env: GsmEnvironment,
) -> list[BearingSnapshot]:
    """Convert GSM-specific measurements to generic BearingSnapshots.

    This bridges the GSM simulator to the generic estimator interface,
    so the same estimators can later consume real SDR-derived bearings.
    """
    snapshots: list[BearingSnapshot] = []
    for timestep_meas in structured:
        bms: list[BearingMeasurement] = []
        for m in timestep_meas:
            cell = env.lookup_by_cell_id(m.cell_id)
            if cell is None:
                continue
            bms.append(BearingMeasurement(
                station_position=cell.position.copy(),
                bearing=m.measured_aoa,
                confidence=m.confidence,
            ))
        ts = timestep_meas[0].timestamp if timestep_meas else 0.0
        snapshots.append(BearingSnapshot(timestamp=ts, measurements=bms))
    return snapshots

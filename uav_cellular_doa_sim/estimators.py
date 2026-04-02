"""Position estimators: baseline triangulation and EKF with motion prior.

Estimators consume dense (T, N) arrays of bearings and an optional (T, N)
confidence matrix.  These arrays can be produced from any BearingSource via
``bearing_interface.snapshots_to_arrays``, keeping the estimators decoupled
from the specific measurement backend (simulated GSM, real SDR, etc.).
"""

import numpy as np
from numpy.typing import NDArray

from .geometry import triangulate_bearings, wrap_angle


def baseline_triangulation(
    station_positions: NDArray,
    measurements: NDArray,
    valid_mask: NDArray,
) -> NDArray:
    """Per-timestep least-squares triangulation (no temporal fusion).

    Parameters
    ----------
    station_positions : (N, 2)
    measurements : (T, N) bearing measurements, NaN for missing
    valid_mask : (T, N) boolean

    Returns
    -------
    estimates : (T, 2) estimated positions. NaN where estimation failed.
    """
    n_steps = measurements.shape[0]
    estimates = np.full((n_steps, 2), np.nan)

    for t in range(n_steps):
        available = valid_mask[t]
        if available.sum() < 2:
            continue
        stations = station_positions[available]
        bearings = measurements[t, available]
        try:
            estimates[t] = triangulate_bearings(stations, bearings)
        except (np.linalg.LinAlgError, ValueError):
            continue

    return estimates


class EKFBearingNav:
    """Extended Kalman Filter fusing AoA measurements with a constant-velocity
    motion prior.

    State vector: [x, y, vx, vy]

    Supports optional per-measurement confidence weighting: a measurement
    with confidence *c* (0-1) is fused with effective measurement noise
    ``R_base / c``, so low-confidence observations are down-weighted.
    """

    def __init__(
        self,
        initial_pos: NDArray,
        initial_vel: NDArray = np.zeros(2),
        dt: float = 0.5,
        process_noise_pos: float = 1.0,
        process_noise_vel: float = 5.0,
        measurement_noise: float = 0.05,
        gate_threshold: float = 3.0,
    ):
        self.dt = dt
        self.state = np.array([
            initial_pos[0], initial_pos[1],
            initial_vel[0], initial_vel[1],
        ], dtype=float)

        # State covariance
        self.P = np.diag([10.0, 10.0, 5.0, 5.0])

        # Process noise — piecewise constant white noise acceleration model
        sigma_a = process_noise_vel
        q11 = dt**4 / 4
        q12 = dt**3 / 2
        q22 = dt**2
        self.Q = sigma_a**2 * np.array([
            [q11, 0,   q12, 0  ],
            [0,   q11, 0,   q12],
            [q12, 0,   q22, 0  ],
            [0,   q12, 0,   q22],
        ])

        # Base measurement noise (per bearing)
        self.R_base = measurement_noise ** 2

        # Innovation gate
        self.gate_threshold = gate_threshold

        # State transition (constant velocity)
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)

    def predict(self) -> None:
        """Predict step: propagate state with constant-velocity model."""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(
        self,
        station_positions: NDArray,
        bearings: NDArray,
        valid: NDArray,
        confidences: NDArray | None = None,
    ) -> None:
        """Update step: fuse available AoA measurements.

        Parameters
        ----------
        station_positions : (N, 2)
        bearings : (N,) measured bearings
        valid : (N,) boolean mask
        confidences : (N,) optional confidence in [0, 1] per measurement.
            Lower confidence increases effective measurement noise.
        """
        for i in range(len(station_positions)):
            if not valid[i]:
                continue

            sx, sy = station_positions[i]
            x, y = self.state[0], self.state[1]
            dx = x - sx
            dy = y - sy
            r2 = dx**2 + dy**2

            if r2 < 1e-6:
                continue

            # Expected bearing from station to UAV
            z_hat = np.arctan2(dy, dx)

            # Innovation
            innovation = wrap_angle(bearings[i] - z_hat)

            # Jacobian of arctan2(y-sy, x-sx) w.r.t. [x, y, vx, vy]
            H = np.array([[-dy / r2, dx / r2, 0.0, 0.0]])

            # Confidence-aware R: scale base noise inversely by confidence
            c = 1.0
            if confidences is not None:
                c = max(confidences[i], 0.05)  # floor to avoid division by ~0
            R = self.R_base / c

            S = H @ self.P @ H.T + R

            # Innovation gate: reject likely outliers
            normalized_innovation = innovation**2 / S[0, 0]
            if normalized_innovation > self.gate_threshold**2:
                continue

            K = self.P @ H.T / S[0, 0]

            self.state = self.state + K[:, 0] * innovation
            self.P = (np.eye(4) - K @ H) @ self.P

    def get_position(self) -> NDArray:
        return self.state[:2].copy()

    def get_velocity(self) -> NDArray:
        return self.state[2:4].copy()


def run_ekf(
    station_positions: NDArray,
    measurements: NDArray,
    valid_mask: NDArray,
    initial_pos: NDArray,
    initial_vel: NDArray = np.zeros(2),
    dt: float = 0.5,
    process_noise_pos: float = 1.0,
    process_noise_vel: float = 5.0,
    measurement_noise: float = 0.05,
    confidences: NDArray | None = None,
) -> NDArray:
    """Run EKF over all timesteps.

    Parameters
    ----------
    confidences : (T, N) optional confidence array.  When provided, each
        measurement's noise is scaled inversely by its confidence value.

    Returns
    -------
    estimates : (T, 2)
    """
    ekf = EKFBearingNav(
        initial_pos=initial_pos,
        initial_vel=initial_vel,
        dt=dt,
        process_noise_pos=process_noise_pos,
        process_noise_vel=process_noise_vel,
        measurement_noise=measurement_noise,
    )

    n_steps = measurements.shape[0]
    estimates = np.zeros((n_steps, 2))

    for t in range(n_steps):
        ekf.predict()
        conf_t = confidences[t] if confidences is not None else None
        ekf.update(station_positions, measurements[t], valid_mask[t], conf_t)
        estimates[t] = ekf.get_position()

    return estimates

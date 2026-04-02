# UAV Cellular DoA Navigation Simulator

A 2D geometric simulator for passive **GSM/2G**-based Direction-of-Arrival (DoA) navigation of a UAV in GNSS-denied environments.

> **Note:** This is a *high-level bearing simulation*, not a real AoA implementation.
> Bearing measurements are generated synthetically with configurable noise, NLOS,
> outliers, and dropout.  There is no antenna-array model, no RF waveform processing,
> and no real signal data.  The purpose is to study the *spatial estimation problem*
> — how well can a UAV localise itself given noisy bearing observations from known
> transmitters?

## Goal

Simulate a scenario where a UAV passively receives GSM broadcast channels (BCCH), decodes cell identity (ARFCN + CI), and estimates Angle-of-Arrival (AoA) for each received signal. The system resolves transmitter locations via a pre-loaded cell-ID-to-position lookup table, then fuses the bearing measurements to estimate the UAV's own position.

This enables autonomous navigation in environments where GPS/GNSS is jammed, spoofed, or unavailable.

## Assumptions

- **2D only** — all positions and trajectories are in a flat (x, y) plane; no altitude.
- **Known BTS positions** — the UAV carries a pre-loaded cell-ID-to-location database.
- **Synthetic bearings** — AoA measurements are generated geometrically with additive noise. No antenna array, no beamforming, no RF simulation. In a real system, AoA estimation would require a multi-element antenna array or interferometric processing.
- **Passive reception** — the UAV only listens to GSM broadcast channels; it does not transmit.
- **Constant-velocity motion model** — the EKF assumes smooth, slowly-changing velocity. Highly dynamic maneuvers (e.g., tight circles) require increased process noise.

## Repository Structure

```
uav-cellular-doa-sim/
├── uav_cellular_doa_sim/          # Python package
│   ├── __init__.py
│   ├── bearing_interface.py       # Generic bearing protocol (for real SDR integration)
│   ├── geometry.py                # Bearing computation, angle wrapping, triangulation
│   ├── trajectory.py              # UAV trajectories (figure-eight, racetrack, circle)
│   ├── measurements.py            # GSM cell model, environment, AoA simulator
│   ├── estimators.py              # Baseline triangulation + confidence-weighted EKF
│   └── plotting.py                # 4-panel result visualization
├── configs/                       # JSON scenario configurations
│   ├── default.json
│   ├── border.json
│   └── circular_maneuver.json
├── outputs/                       # Generated plots and results (gitignored PNGs)
├── tests/
│   └── test_geometry.py
├── demo.py                        # Standard demo — BTS sites around flight area
├── demo_border.py                 # Border scenario — all BTS on a line
├── demo_circular.py               # Circular maneuver for improved observability
├── run_monte_carlo.py             # Monte Carlo sweep over noise/dropout/geometry/maneuver
├── pyproject.toml
└── README.md
```

### Key Modules

| Module | Purpose |
|---|---|
| `bearing_interface.py` | `BearingMeasurement`, `BearingSnapshot`, `BearingSource` protocol — generic interface so estimators are decoupled from the GSM simulator and can consume real SDR data |
| `geometry.py` | `bearing()`, `wrap_angle()`, `angular_difference()`, `bearing_line_intersection()`, `triangulate_bearings()` |
| `trajectory.py` | `generate_figure_eight()`, `generate_racetrack()`, `generate_circle()` — return (positions, velocities, times) |
| `measurements.py` | `GsmCell`, `GsmAoAMeasurement`, `GsmEnvironment` data model; `build_gsm_environment()` factory; `simulate_gsm_aoa_measurements()` with noise, NLOS, outliers, dropout; `gsm_measurements_to_snapshots()` bridge to generic interface |
| `estimators.py` | `baseline_triangulation()` — per-timestep least-squares; `EKFBearingNav` — Extended Kalman Filter with constant-velocity prior, innovation gating, and **confidence-aware measurement weighting** |
| `plotting.py` | `plot_results()` — 4-panel figure (ground truth, baseline, EKF, error over time) |

### Bearing Interface (for real SDR integration)

The estimators consume dense arrays of bearings and confidences — they have no dependency on GSM-specific classes. To plug in a real SDR receiver:

1. Implement the `BearingSource` protocol (an iterator yielding `BearingSnapshot`s).
2. Convert snapshots to arrays via `snapshots_to_arrays()`.
3. Pass the arrays to `baseline_triangulation()` or `run_ekf()`.

No estimator code needs to change.

### Confidence-Weighted EKF

Each bearing measurement carries a confidence score (0-1) based on distance and LOS/NLOS status. The EKF scales the measurement noise inversely by confidence:

```
R_effective = R_base / confidence
```

Low-confidence measurements (far away, NLOS, weak signal) are automatically down-weighted, improving robustness without discarding data.

### GSM Data Model

Each simulated measurement (`GsmAoAMeasurement`) contains:

| Field | Description |
|---|---|
| `timestamp` | Simulation time (seconds) |
| `arfcn` | Absolute Radio Frequency Channel Number |
| `cell_id` | GSM Cell Identity (CI) |
| `measured_aoa` | Estimated bearing from receiver antenna (radians) |
| `true_aoa` | Ground-truth bearing (simulation only) |
| `confidence` | 0.0-1.0, based on distance and LOS/NLOS status |
| `is_los` | Line-of-sight flag (True/False/None) |

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/asafdayan/uav-cellular-doa-sim.git
cd uav-cellular-doa-sim

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the Demos

Three demo scenarios are included:

### Standard demo — BTS sites surrounding the flight area

```bash
python demo.py
```

5 BTS sites around the UAV's figure-eight trajectory. Best-case geometry.

### Border scenario — all BTS on a line

```bash
python demo_border.py
```

6 BTS along y=0 (country border). UAV flies a racetrack 500 m north. Challenging single-side geometry.

### Circular maneuver — deliberate orbit for observability

```bash
python demo_circular.py
```

UAV flies 3 circular laps around the centre of 4 BTS sites. The sustained circular orbit maximises bearing-angle diversity from each station, improving geometric conditioning. This scenario demonstrates how a deliberate maneuver choice can compensate for limited station geometry.

### Monte Carlo experiments

```bash
python run_monte_carlo.py
```

Sweeps over 5 axes (AoA noise, dropout probability, outlier probability, station geometry, maneuver type), runs multiple seeds per configuration, and reports RMSE statistics. Results are saved to `outputs/monte_carlo_results.json`.

## Expected Output

Each demo prints results to the terminal and saves a 4-panel PNG plot to `outputs/`.

Example output from `demo.py`:

```
=== Passive GSM DoA Navigation Results ===
Trajectory: figure-eight, 200 steps, dt=0.5s
Baseline triangulation:
  RMSE: ~200 m
EKF with motion prior:
  RMSE: ~35 m
```

The plot shows:
1. **Top-left** — True UAV path and BTS positions
2. **Top-right** — Baseline triangulation estimates vs ground truth
3. **Bottom-left** — EKF estimates vs ground truth
4. **Bottom-right** — Position error over time for both estimators

## Running Tests

```bash
pytest tests/ -v
```

19 tests covering bearing computation, angle wrapping, bearing-line intersection, and least-squares triangulation.

## Current Limitations

- **Synthetic bearings only** — no antenna array model or RF signal processing. AoA is computed geometrically and corrupted with additive noise. Real AoA estimation requires multi-element arrays and is significantly more complex.
- **2D only** — no altitude estimation or 3D bearing cones.
- **No terrain or propagation modeling** — LOS/NLOS is determined probabilistically, not by ray tracing or a terrain map.
- **Isotropic antenna** — sector orientation is stored but not used to filter visibility or weight measurements.
- **No frequency/timing effects** — ARFCN is used as an identifier only; no frequency-dependent propagation.
- **Single-epoch AoA** — each measurement is instantaneous; no integration over time or Doppler-based refinement.
- **Static BTS database** — no mechanism for discovering unknown cells or updating positions.
- **Constant-velocity EKF** — circular or highly dynamic maneuvers require increased process noise. A coordinated-turn model would be more appropriate for sustained turns.

## License

This project is provided as-is for research and educational purposes.

# UAV Cellular DoA Navigation Simulator

A 2D geometric simulator for passive **GSM/2G**-based Direction-of-Arrival (DoA) navigation of a UAV in GNSS-denied environments.

## Goal

Simulate a scenario where a UAV passively receives GSM broadcast channels (BCCH), decodes cell identity (ARFCN + CI), and estimates Angle-of-Arrival (AoA) for each received signal. The system resolves transmitter locations via a pre-loaded cell-ID-to-position lookup table, then fuses the bearing measurements to estimate the UAV's own position.

This enables autonomous navigation in environments where GPS/GNSS is jammed, spoofed, or unavailable.

## Assumptions

- **2D only** — all positions and trajectories are in a flat (x, y) plane; no altitude.
- **Known BTS positions** — the UAV carries a pre-loaded cell-ID-to-location database.
- **No GSM waveform simulation** — the focus is on the spatial estimation problem, not signal processing. AoA measurements are generated synthetically with configurable noise.
- **Passive reception** — the UAV only listens to GSM broadcast channels; it does not transmit.
- **Single antenna AoA** — each measurement is a scalar bearing angle. In practice this would require a small antenna array or sequential measurements during motion.
- **Constant-velocity motion model** — the EKF assumes smooth, slowly-changing velocity.

## Repository Structure

```
uav-doa/
├── uav_doa/
│   ├── __init__.py
│   ├── geometry.py       # Bearing computation, angle wrapping, triangulation
│   ├── trajectory.py     # UAV trajectory generators (figure-eight, racetrack)
│   ├── measurements.py   # GSM cell model, environment, AoA measurement simulator
│   ├── estimators.py     # Baseline triangulation + EKF estimator
│   └── plotting.py       # 4-panel result visualization
├── tests/
│   └── test_geometry.py  # Unit tests for geometry utilities
├── demo.py               # Standard demo — BTS sites around the flight area
├── demo_border.py        # Border scenario — all BTS on a line
├── pyproject.toml
└── README.md
```

### Key Modules

| Module | Purpose |
|---|---|
| `geometry.py` | `bearing()`, `wrap_angle()`, `angular_difference()`, `bearing_line_intersection()`, `triangulate_bearings()` |
| `trajectory.py` | `generate_figure_eight()`, `generate_racetrack()` — return (positions, velocities, times) |
| `measurements.py` | `GsmCell`, `GsmAoAMeasurement`, `GsmEnvironment` data model; `build_gsm_environment()` factory; `simulate_gsm_aoa_measurements()` with noise, NLOS, outliers, dropout |
| `estimators.py` | `baseline_triangulation()` — per-timestep least-squares; `EKFBearingNav` — Extended Kalman Filter with constant-velocity prior and innovation gating |
| `plotting.py` | `plot_results()` — 4-panel figure (ground truth, baseline, EKF, error over time) |

### GSM Data Model

Each simulated measurement (`GsmAoAMeasurement`) contains:

| Field | Description |
|---|---|
| `timestamp` | Simulation time (seconds) |
| `arfcn` | Absolute Radio Frequency Channel Number |
| `cell_id` | GSM Cell Identity (CI) |
| `measured_aoa` | Estimated bearing from receiver antenna (radians) |
| `true_aoa` | Ground-truth bearing (simulation only) |
| `confidence` | 0.0--1.0, based on distance and LOS/NLOS status |
| `is_los` | Line-of-sight flag (True/False/None) |

## Installation

Requires **Python 3.11+**.

```bash
# Clone the repository
git clone https://github.com/asafdayan/uav-cellular-doa-sim.git
cd uav-cellular-doa-sim

# Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the Demo

Two demo scripts are included:

### Standard demo — BTS sites surrounding the flight area

```bash
python demo.py
```

Creates 5 BTS sites around the UAV's figure-eight trajectory. This is the best-case geometry for triangulation.

### Border scenario — all BTS on a line

```bash
python demo_border.py
```

All 6 BTS sites are placed along y=0 (simulating a country border). The UAV flies a racetrack pattern 500 m north. This is a challenging geometry because all bearings come from one side.

## Expected Output

Both demos print results to the terminal and save a 4-panel PNG plot.

Example output from `demo.py`:

```
=== GSM Cell Environment ===
  ARFCN=50  CI=1000  BSIC=10  pos=(0, 0)
  ARFCN=51  CI=1001  BSIC=11  pos=(1000, 0)
  ARFCN=52  CI=1002  BSIC=12  pos=(1000, 1000)
  ARFCN=53  CI=1003  BSIC=13  pos=(0, 1000)
  ARFCN=54  CI=1004  BSIC=14  pos=(500, 1200)

=== Passive GSM DoA Navigation Results ===
Trajectory: figure-eight, 200 steps, dt=0.5s
Baseline triangulation:
  RMSE: ~200 m
EKF with motion prior:
  RMSE: ~30 m
```

The plot (`doa_navigation_demo.png`) shows:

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

- **2D only** — no altitude estimation or 3D bearing cones.
- **No terrain or propagation modeling** — line-of-sight is determined probabilistically, not by ray tracing or a terrain map.
- **Isotropic antenna** — sector orientation is stored but not used to filter visibility or weight measurements.
- **No frequency/timing effects** — ARFCN is used as an identifier only; no frequency-dependent propagation.
- **Single-epoch AoA** — each measurement is instantaneous; no integration over time or Doppler-based refinement.
- **Static BTS database** — no mechanism for discovering unknown cells or updating positions.
- **No multi-path modeling beyond additive noise** — NLOS is modeled as extra Gaussian noise, not as coherent reflections.

## License

This project is provided as-is for research and educational purposes.

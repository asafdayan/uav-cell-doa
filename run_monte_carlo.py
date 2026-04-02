#!/usr/bin/env python3
"""Monte Carlo experiment runner.

Sweeps over AoA noise, dropout, outlier probability, station geometry,
and maneuver type.  For each configuration runs multiple seeds and reports
RMSE statistics.  Results are saved to outputs/monte_carlo_results.json
and a summary table is printed.
"""

import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from uav_cellular_doa_sim.trajectory import (
    generate_figure_eight,
    generate_racetrack,
    generate_circle,
)
from uav_cellular_doa_sim.measurements import (
    build_gsm_environment,
    simulate_gsm_aoa_measurements,
)
from uav_cellular_doa_sim.estimators import baseline_triangulation, run_ekf


# ── Station geometries ──────────────────────────────────────────────────
GEOMETRIES: dict[str, NDArray] = {
    "surrounding": np.array([
        [0.0, 0.0],
        [1000.0, 0.0],
        [1000.0, 1000.0],
        [0.0, 1000.0],
        [500.0, 1200.0],
    ]),
    "collinear": np.array([
        [0.0, 0.0],
        [400.0, 0.0],
        [800.0, 0.0],
        [1200.0, 0.0],
        [1600.0, 0.0],
    ]),
    "clustered": np.array([
        [400.0, 400.0],
        [500.0, 400.0],
        [450.0, 500.0],
        [600.0, 600.0],
        [400.0, 600.0],
    ]),
}

# ── Trajectory builders ─────────────────────────────────────────────────
TRAJECTORIES: dict[str, callable] = {
    "figure_eight": lambda dt, n: generate_figure_eight(
        center=(500.0, 500.0), scale=300.0, n_steps=n, dt=dt,
    ),
    "racetrack": lambda dt, n: generate_racetrack(
        center=(500.0, 500.0), length=800.0, width=300.0, n_steps=n, dt=dt,
    ),
    "circle": lambda dt, n: generate_circle(
        center=(500.0, 500.0), radius=250.0, n_laps=3, n_steps=n, dt=dt,
    ),
}

# ── Default sweep axes ──────────────────────────────────────────────────
DEFAULT_SWEEP = {
    "noise_std": [0.02, 0.05, 0.10, 0.20],
    "dropout_prob": [0.0, 0.10, 0.25, 0.40],
    "outlier_prob": [0.0, 0.05, 0.15, 0.30],
    "geometry": list(GEOMETRIES.keys()),
    "trajectory": list(TRAJECTORIES.keys()),
}


def run_single(
    geometry_name: str,
    trajectory_name: str,
    noise_std: float,
    dropout_prob: float,
    outlier_prob: float,
    seed: int,
    dt: float = 0.5,
    n_steps: int = 200,
) -> dict:
    """Run a single simulation and return RMSE for both estimators."""
    rng = np.random.default_rng(seed)
    bts = GEOMETRIES[geometry_name]

    env = build_gsm_environment(
        site_positions=bts, sectors_per_site=1,
        arfcn_start=50, cell_id_start=1000, bsic_start=10,
    )

    positions, velocities, times = TRAJECTORIES[trajectory_name](dt, n_steps)

    _, measurements, valid_mask, confidences = simulate_gsm_aoa_measurements(
        uav_positions=positions,
        env=env,
        dt=dt,
        noise_std=noise_std,
        outlier_prob=outlier_prob,
        dropout_prob=dropout_prob,
        nlos_prob=0.15,
        rng=rng,
    )

    station_positions = env.positions_array()

    baseline_est = baseline_triangulation(station_positions, measurements, valid_mask)

    # Circular trajectories need higher process noise to accommodate centripetal acceleration
    pn_vel = 8.0 if trajectory_name == "circle" else 2.0
    pn_pos = 5.0 if trajectory_name == "circle" else 2.0

    ekf_est = run_ekf(
        station_positions=station_positions,
        measurements=measurements,
        valid_mask=valid_mask,
        initial_pos=positions[0],
        initial_vel=velocities[0],
        dt=dt,
        process_noise_pos=pn_pos,
        process_noise_vel=pn_vel,
        measurement_noise=max(noise_std, 0.01),
        confidences=confidences,
    )

    baseline_valid = ~np.isnan(baseline_est[:, 0])
    baseline_rmse = float(np.sqrt(np.nanmean(
        np.linalg.norm(baseline_est[baseline_valid] - positions[baseline_valid], axis=1) ** 2
    ))) if baseline_valid.any() else float("nan")

    ekf_rmse = float(np.sqrt(np.mean(
        np.linalg.norm(ekf_est - positions, axis=1) ** 2
    )))

    return {
        "baseline_rmse": round(baseline_rmse, 2),
        "ekf_rmse": round(ekf_rmse, 2),
        "baseline_valid_frac": round(float(baseline_valid.mean()), 3),
    }


def run_sweep(
    axis: str,
    values: list | None = None,
    n_seeds: int = 5,
    base_seed: int = 0,
) -> list[dict]:
    """Sweep one axis while holding others at their defaults."""
    defaults = {
        "noise_std": 0.05,
        "dropout_prob": 0.10,
        "outlier_prob": 0.05,
        "geometry": "surrounding",
        "trajectory": "figure_eight",
    }

    if values is None:
        values = DEFAULT_SWEEP[axis]

    results = []
    for val in values:
        params = dict(defaults)
        params[axis] = val

        geo = params.pop("geometry")
        traj = params.pop("trajectory")

        seed_results = []
        for s in range(n_seeds):
            r = run_single(
                geometry_name=geo,
                trajectory_name=traj,
                seed=base_seed + s,
                **params,
            )
            seed_results.append(r)

        baseline_rmses = [r["baseline_rmse"] for r in seed_results]
        ekf_rmses = [r["ekf_rmse"] for r in seed_results]

        results.append({
            "axis": axis,
            "value": val if isinstance(val, (str, int)) else round(val, 4),
            "baseline_rmse_mean": round(float(np.nanmean(baseline_rmses)), 1),
            "baseline_rmse_std": round(float(np.nanstd(baseline_rmses)), 1),
            "ekf_rmse_mean": round(float(np.mean(ekf_rmses)), 1),
            "ekf_rmse_std": round(float(np.std(ekf_rmses)), 1),
        })

    return results


def main():
    os.makedirs("outputs", exist_ok=True)

    all_results: dict[str, list[dict]] = {}

    for axis in DEFAULT_SWEEP:
        print(f"Sweeping {axis}...")
        all_results[axis] = run_sweep(axis)

    # Print summary
    print()
    print("=" * 72)
    print("MONTE CARLO RESULTS")
    print("=" * 72)

    for axis, results in all_results.items():
        print(f"\n--- {axis} ---")
        print(f"  {'Value':>14s}  {'Baseline RMSE':>16s}  {'EKF RMSE':>16s}")
        for r in results:
            val_str = f"{r['value']}"
            bl = f"{r['baseline_rmse_mean']:6.1f} +/- {r['baseline_rmse_std']:5.1f}"
            ek = f"{r['ekf_rmse_mean']:6.1f} +/- {r['ekf_rmse_std']:5.1f}"
            print(f"  {val_str:>14s}  {bl:>16s}  {ek:>16s}")

    # Save JSON
    out_path = Path("outputs/monte_carlo_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()

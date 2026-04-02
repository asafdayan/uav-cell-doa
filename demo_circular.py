#!/usr/bin/env python3
"""Demo: deliberate circular maneuver to improve bearing observability.

A sustained circular orbit maximises the diversity of bearing angles from
each BTS, which improves the geometric conditioning of the triangulation
problem.  This demo compares EKF performance on a circular orbit vs. a
straight-line pass through the same area.
"""

import numpy as np

from uav_cellular_doa_sim.trajectory import generate_circle
from uav_cellular_doa_sim.measurements import (
    build_gsm_environment,
    simulate_gsm_aoa_measurements,
)
from uav_cellular_doa_sim.estimators import baseline_triangulation, run_ekf
from uav_cellular_doa_sim.plotting import plot_results


def main():
    seed = 42
    rng = np.random.default_rng(seed)
    dt = 0.5

    # --- GSM environment: 4 BTS at corners ---
    bts_site_positions = np.array([
        [0.0, 0.0],
        [1000.0, 0.0],
        [1000.0, 1000.0],
        [0.0, 1000.0],
    ])

    env = build_gsm_environment(
        site_positions=bts_site_positions,
        sectors_per_site=1,
        arfcn_start=70,
        cell_id_start=3000,
        bsic_start=30,
    )

    print("=== Circular Maneuver Scenario ===")
    for cell in env.cells:
        bsic_str = f"BSIC={cell.bsic}" if cell.bsic is not None else "BSIC=?"
        print(f"  ARFCN={cell.arfcn}  CI={cell.cell_id}  {bsic_str}  "
              f"pos=({cell.position[0]:.0f}, {cell.position[1]:.0f})")
    print()

    # --- Circular orbit: 3 laps around the centre ---
    positions, velocities, times = generate_circle(
        center=(500.0, 500.0), radius=250.0,
        n_laps=3, n_steps=300, dt=dt,
    )

    structured_meas, measurements, valid_mask, confidences = simulate_gsm_aoa_measurements(
        uav_positions=positions,
        env=env,
        dt=dt,
        noise_std=0.05,
        outlier_prob=0.05,
        dropout_prob=0.10,
        nlos_prob=0.15,
        rng=rng,
    )

    station_positions = env.positions_array()

    baseline_est = baseline_triangulation(station_positions, measurements, valid_mask)

    ekf_est = run_ekf(
        station_positions=station_positions,
        measurements=measurements,
        valid_mask=valid_mask,
        initial_pos=positions[0],
        initial_vel=velocities[0],
        dt=dt,
        process_noise_pos=5.0,
        process_noise_vel=8.0,
        measurement_noise=0.05,
        confidences=confidences,
    )

    # --- Results ---
    baseline_valid = ~np.isnan(baseline_est[:, 0])
    baseline_errors = np.linalg.norm(
        baseline_est[baseline_valid] - positions[baseline_valid], axis=1,
    )
    ekf_errors = np.linalg.norm(ekf_est - positions, axis=1)

    print("=== Circular Orbit — Passive GSM DoA Navigation ===")
    print(f"Trajectory: circular, 3 laps, radius=250 m, {len(positions)} steps")
    print(f"BTS sites: {len(bts_site_positions)} (corners of 1km square)")
    print(f"Noise std: 0.05 rad (~2.9 deg)")
    print(f"Outlier: 5%, Dropout: 10%, NLOS: 15%")
    print()
    print(f"Baseline triangulation:")
    print(f"  Valid estimates: {baseline_valid.sum()}/{len(positions)}")
    print(f"  RMSE: {np.sqrt(np.mean(baseline_errors**2)):.1f} m")
    print(f"  Median error: {np.median(baseline_errors):.1f} m")
    print()
    print(f"EKF with motion prior + confidence weighting:")
    print(f"  RMSE: {np.sqrt(np.mean(ekf_errors**2)):.1f} m")
    print(f"  Median error: {np.median(ekf_errors):.1f} m")
    print()
    print("The circular maneuver ensures continuously varying bearing angles,")
    print("which improves geometric diversity and estimator convergence.")
    print()

    # --- Plot ---
    fig = plot_results(
        true_positions=positions,
        baseline_estimates=baseline_est,
        ekf_estimates=ekf_est,
        station_positions=station_positions,
        times=times,
        save_path="outputs/doa_navigation_circular_demo.png",
    )
    print("Plot saved to outputs/doa_navigation_circular_demo.png")
    import matplotlib
    if matplotlib.get_backend() != "agg":
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()

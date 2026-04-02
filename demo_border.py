#!/usr/bin/env python3
"""Demo: passive GSM/2G DoA navigation near a border line of BTS sites.

All BTS stations are placed along a straight line (simulating a country border),
and the UAV flies a racetrack pattern on one side of the border.
"""

import numpy as np

from uav_cellular_doa_sim.trajectory import generate_racetrack
from uav_cellular_doa_sim.measurements import (
    build_gsm_environment,
    simulate_gsm_aoa_measurements,
)
from uav_cellular_doa_sim.estimators import baseline_triangulation, run_ekf
from uav_cellular_doa_sim.plotting import plot_results


def main():
    # --- Configuration ---
    seed = 42
    rng = np.random.default_rng(seed)
    dt = 0.5  # seconds

    # --- GSM environment ---
    # BTS sites along a border line (y = 0), spaced 400 m apart
    border_y = 0.0
    bts_site_positions = np.array([
        [0.0,    border_y],
        [400.0,  border_y],
        [800.0,  border_y],
        [1200.0, border_y],
        [1600.0, border_y],
        [2000.0, border_y],
    ])

    env = build_gsm_environment(
        site_positions=bts_site_positions,
        sectors_per_site=1,
        arfcn_start=60,
        cell_id_start=2000,
        bsic_start=20,
    )

    print("=== Border BTS Line ===")
    for cell in env.cells:
        bsic_str = f"BSIC={cell.bsic}" if cell.bsic is not None else "BSIC=?"
        print(f"  ARFCN={cell.arfcn}  CI={cell.cell_id}  {bsic_str}  "
              f"pos=({cell.position[0]:.0f}, {cell.position[1]:.0f})")
    print()

    # --- Generate trajectory ---
    # UAV flies a racetrack pattern ~500 m north of the border
    positions, velocities, times = generate_racetrack(
        center=(1000.0, 500.0), length=1200.0, width=300.0,
        n_steps=300, dt=dt,
    )

    # --- Simulate passive GSM AoA measurements ---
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

    # --- Estimators ---
    station_positions = env.positions_array()

    baseline_est = baseline_triangulation(station_positions, measurements, valid_mask)

    ekf_est = run_ekf(
        station_positions=station_positions,
        measurements=measurements,
        valid_mask=valid_mask,
        initial_pos=positions[0],
        initial_vel=velocities[0],
        dt=dt,
        process_noise_pos=2.0,
        process_noise_vel=2.0,
        measurement_noise=0.05,
        confidences=confidences,
    )

    # --- Results ---
    baseline_valid = ~np.isnan(baseline_est[:, 0])
    baseline_errors = np.linalg.norm(
        baseline_est[baseline_valid] - positions[baseline_valid], axis=1,
    )
    ekf_errors = np.linalg.norm(ekf_est - positions, axis=1)

    print("=== Border Scenario — Passive GSM DoA Navigation ===")
    print(f"Trajectory: racetrack, {len(positions)} steps, dt={dt}s")
    print(f"BTS sites along border (y={border_y}): {len(bts_site_positions)}")
    print(f"UAV flying ~500 m north of border")
    print(f"Noise std: 0.05 rad (~2.9 deg)")
    print(f"Outlier: 5%, Dropout: 10%, NLOS: 15%")
    print()
    print(f"Baseline triangulation:")
    print(f"  Valid estimates: {baseline_valid.sum()}/{len(positions)}")
    print(f"  RMSE: {np.sqrt(np.mean(baseline_errors**2)):.1f} m")
    print(f"  Median error: {np.median(baseline_errors):.1f} m")
    print()
    print(f"EKF with motion prior:")
    print(f"  RMSE: {np.sqrt(np.mean(ekf_errors**2)):.1f} m")
    print(f"  Median error: {np.median(ekf_errors):.1f} m")
    print()

    # Print sample structured GSM measurements
    print("--- Sample GSM AoA measurements (t=10) ---")
    for m in structured_meas[10]:
        los_str = "LOS" if m.is_los else "NLOS"
        print(f"  ARFCN={m.arfcn} CI={m.cell_id} "
              f"aoa={m.measured_aoa:+.3f} true={m.true_aoa:+.3f} "
              f"conf={m.confidence:.2f} {los_str}")
    print()

    # --- Plot ---
    fig = plot_results(
        true_positions=positions,
        baseline_estimates=baseline_est,
        ekf_estimates=ekf_est,
        station_positions=station_positions,
        times=times,
        save_path="outputs/doa_navigation_border_demo.png",
    )
    print("Plot saved to outputs/doa_navigation_border_demo.png")
    import matplotlib
    if matplotlib.get_backend() != "agg":
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()

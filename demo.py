#!/usr/bin/env python3
"""Demo: passive GSM/2G DoA navigation for a UAV in GNSS-denied conditions."""

import numpy as np

from uav_cellular_doa_sim.trajectory import generate_figure_eight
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
    # BTS site positions (known from cell-ID → location lookup table)
    bts_site_positions = np.array([
        [0.0, 0.0],
        [1000.0, 0.0],
        [1000.0, 1000.0],
        [0.0, 1000.0],
        [500.0, 1200.0],
    ])

    # Build GSM environment: 1 sector per site for this demo
    # Each sector gets a unique ARFCN, cell_id, and BSIC
    env = build_gsm_environment(
        site_positions=bts_site_positions,
        sectors_per_site=1,
        arfcn_start=50,
        cell_id_start=1000,
        bsic_start=10,
    )

    print("=== GSM Cell Environment ===")
    for cell in env.cells:
        bsic_str = f"BSIC={cell.bsic}" if cell.bsic is not None else "BSIC=?"
        print(f"  ARFCN={cell.arfcn}  CI={cell.cell_id}  {bsic_str}  "
              f"pos=({cell.position[0]:.0f}, {cell.position[1]:.0f})")
    print()

    # Verify lookup works
    looked_up = env.lookup_by_cell_id(1002)
    assert looked_up is not None
    print(f"Lookup CI=1002 → ARFCN={looked_up.arfcn}, "
          f"pos=({looked_up.position[0]:.0f}, {looked_up.position[1]:.0f})")
    print()

    # --- Generate trajectory ---
    positions, velocities, times = generate_figure_eight(
        center=(500.0, 500.0), scale=300.0, n_steps=200, dt=dt,
    )

    # --- Simulate passive GSM AoA measurements ---
    structured_meas, measurements, valid_mask, confidences = simulate_gsm_aoa_measurements(
        uav_positions=positions,
        env=env,
        dt=dt,
        noise_std=0.05,       # ~3 degrees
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

    print("=== Passive GSM DoA Navigation Results ===")
    print(f"Trajectory: figure-eight, {len(positions)} steps, dt={dt}s")
    print(f"BTS sites: {len(bts_site_positions)}, GSM cells: {env.n_cells}")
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
        save_path="outputs/doa_navigation_demo.png",
    )
    print("Plot saved to outputs/doa_navigation_demo.png")
    import matplotlib
    if matplotlib.get_backend() != "agg":
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()

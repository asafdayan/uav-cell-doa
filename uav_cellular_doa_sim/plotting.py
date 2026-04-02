"""Plotting utilities for DoA navigation results."""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_results(
    true_positions: NDArray,
    baseline_estimates: NDArray,
    ekf_estimates: NDArray,
    station_positions: NDArray,
    times: NDArray,
    save_path: str | None = None,
) -> Figure:
    """Create a 2x2 figure with trajectory and error plots.

    Panels:
    1. Top-left: True path + base stations
    2. Top-right: Baseline triangulation vs true path
    3. Bottom-left: EKF estimate vs true path
    4. Bottom-right: Error over time (both estimators)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # --- Panel 1: Ground truth + stations ---
    ax = axes[0, 0]
    ax.plot(true_positions[:, 0], true_positions[:, 1], "k-", lw=2, label="True path")
    ax.plot(true_positions[0, 0], true_positions[0, 1], "go", ms=10, label="Start")
    ax.scatter(
        station_positions[:, 0], station_positions[:, 1],
        c="red", marker="^", s=120, zorder=5, label="GSM BTS",
    )
    for i, sp in enumerate(station_positions):
        ax.annotate(f"BTS{i}", sp, textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_title("Ground Truth & GSM BTS Sites")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Baseline triangulation ---
    ax = axes[0, 1]
    ax.plot(true_positions[:, 0], true_positions[:, 1], "k-", lw=2, alpha=0.5, label="True path")
    valid = ~np.isnan(baseline_estimates[:, 0])
    ax.scatter(
        baseline_estimates[valid, 0], baseline_estimates[valid, 1],
        c="blue", s=8, alpha=0.6, label="Baseline estimate",
    )
    ax.scatter(
        station_positions[:, 0], station_positions[:, 1],
        c="red", marker="^", s=80, zorder=5,
    )
    ax.set_title("Baseline Triangulation")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # --- Panel 3: EKF ---
    ax = axes[1, 0]
    ax.plot(true_positions[:, 0], true_positions[:, 1], "k-", lw=2, alpha=0.5, label="True path")
    ax.plot(ekf_estimates[:, 0], ekf_estimates[:, 1], "m-", lw=1.5, label="EKF estimate")
    ax.scatter(
        station_positions[:, 0], station_positions[:, 1],
        c="red", marker="^", s=80, zorder=5,
    )
    ax.set_title("EKF with Motion Prior")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # --- Panel 4: Error over time ---
    ax = axes[1, 1]

    baseline_error = np.full(len(times), np.nan)
    baseline_error[valid] = np.linalg.norm(
        baseline_estimates[valid] - true_positions[valid], axis=1,
    )
    ekf_error = np.linalg.norm(ekf_estimates - true_positions, axis=1)

    ax.plot(times, baseline_error, "b-", alpha=0.6, label="Baseline")
    ax.plot(times, ekf_error, "m-", lw=1.5, label="EKF")
    ax.set_title("Position Error Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Summary stats
    baseline_rmse = np.sqrt(np.nanmean(baseline_error**2))
    ekf_rmse = np.sqrt(np.mean(ekf_error**2))
    fig.suptitle(
        f"Passive GSM DoA Navigation  |  "
        f"Baseline RMSE: {baseline_rmse:.1f} m  |  EKF RMSE: {ekf_rmse:.1f} m",
        fontsize=13, fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig

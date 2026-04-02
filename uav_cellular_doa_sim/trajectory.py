"""UAV trajectory generation."""

import numpy as np
from numpy.typing import NDArray


def generate_figure_eight(
    center: tuple[float, float] = (500.0, 500.0),
    scale: float = 300.0,
    n_steps: int = 200,
    dt: float = 0.5,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a figure-eight trajectory.

    Returns
    -------
    positions : (n_steps, 2) array of (x, y) positions
    velocities : (n_steps, 2) array of (vx, vy) velocities
    times : (n_steps,) array of time stamps
    """
    times = np.arange(n_steps) * dt
    t_norm = times / times[-1] * 2 * np.pi

    x = center[0] + scale * np.sin(t_norm)
    y = center[1] + scale * np.sin(2 * t_norm) / 2

    # Finite-difference velocities
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)

    positions = np.column_stack([x, y])
    velocities = np.column_stack([vx, vy])
    return positions, velocities, times


def generate_racetrack(
    center: tuple[float, float] = (500.0, 500.0),
    length: float = 400.0,
    width: float = 200.0,
    n_steps: int = 200,
    dt: float = 0.5,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a racetrack (stadium) trajectory.

    Returns
    -------
    positions : (n_steps, 2)
    velocities : (n_steps, 2)
    times : (n_steps,)
    """
    times = np.arange(n_steps) * dt
    t_norm = times / times[-1] * 2 * np.pi

    half_l = length / 2
    r = width / 2

    # Parametric racetrack: two straights connected by semicircles
    perimeter = 2 * half_l + 2 * np.pi * r
    straight_frac = half_l / perimeter
    curve_frac = np.pi * r / perimeter

    positions = np.zeros((n_steps, 2))
    for i, s in enumerate(t_norm / (2 * np.pi)):
        s = s % 1.0
        if s < straight_frac:
            # Top straight, left to right
            frac = s / straight_frac
            positions[i] = [center[0] - half_l + frac * 2 * half_l, center[1] + r]
        elif s < straight_frac + curve_frac:
            # Right semicircle
            angle = (s - straight_frac) / curve_frac * np.pi
            positions[i] = [center[0] + half_l + r * np.sin(angle), center[1] + r * np.cos(angle)]
        elif s < 2 * straight_frac + curve_frac:
            # Bottom straight, right to left
            frac = (s - straight_frac - curve_frac) / straight_frac
            positions[i] = [center[0] + half_l - frac * 2 * half_l, center[1] - r]
        else:
            # Left semicircle
            angle = (s - 2 * straight_frac - curve_frac) / curve_frac * np.pi
            positions[i] = [center[0] - half_l - r * np.sin(angle), center[1] - r * np.cos(angle)]

    vx = np.gradient(positions[:, 0], dt)
    vy = np.gradient(positions[:, 1], dt)
    velocities = np.column_stack([vx, vy])
    return positions, velocities, times


def generate_circle(
    center: tuple[float, float] = (500.0, 500.0),
    radius: float = 250.0,
    n_laps: int = 3,
    n_steps: int = 300,
    dt: float = 0.5,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a deliberate circular orbit trajectory.

    A sustained circular maneuver maximises bearing-angle diversity from
    each station, improving observability for bearing-only localisation.

    Returns
    -------
    positions : (n_steps, 2)
    velocities : (n_steps, 2)
    times : (n_steps,)
    """
    times = np.arange(n_steps) * dt
    theta = times / times[-1] * 2 * np.pi * n_laps

    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)

    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)

    positions = np.column_stack([x, y])
    velocities = np.column_stack([vx, vy])
    return positions, velocities, times

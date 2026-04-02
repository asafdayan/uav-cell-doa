"""Geometry utilities for bearing computation and triangulation."""

import numpy as np
from numpy.typing import NDArray


def bearing(from_pt: NDArray, to_pt: NDArray) -> float:
    """Compute bearing angle (radians) from `from_pt` to `to_pt`.

    Returns angle in [-pi, pi] measured counter-clockwise from the +x axis.
    """
    delta = np.asarray(to_pt) - np.asarray(from_pt)
    return float(np.arctan2(delta[1], delta[0]))


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def angular_difference(a: float, b: float) -> float:
    """Signed angular difference (a - b), wrapped to [-pi, pi]."""
    return wrap_angle(a - b)


def bearing_line_intersection(
    p1: NDArray, theta1: float,
    p2: NDArray, theta2: float,
) -> NDArray | None:
    """Find the intersection of two bearing lines.

    Each line is defined by a point and a bearing angle.
    Returns None if lines are (nearly) parallel.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    d1 = np.array([np.cos(theta1), np.sin(theta1)])
    d2 = np.array([np.cos(theta2), np.sin(theta2)])

    # Solve: p1 + t1*d1 = p2 + t2*d2
    # [d1 | -d2] * [t1, t2]^T = p2 - p1
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 1e-10:
        return None

    dp = p2 - p1
    t1 = ((-d2[1]) * dp[0] - (-d2[0]) * dp[1]) / det
    return p1 + t1 * d1


def triangulate_bearings(
    stations: NDArray, bearings: NDArray,
) -> NDArray:
    """Estimate position from multiple bearing measurements using least-squares.

    Given N stations and their measured bearings to a target, find the
    position that minimizes the sum of squared angular residuals.
    Uses a linear least-squares formulation.

    Parameters
    ----------
    stations : (N, 2) array of station positions
    bearings : (N,) array of bearing angles (radians)

    Returns
    -------
    (2,) estimated position
    """
    stations = np.asarray(stations, dtype=float)
    bearings_arr = np.asarray(bearings, dtype=float)
    n = len(stations)

    if n < 2:
        raise ValueError("Need at least 2 bearing measurements")

    # Linear formulation: for each bearing theta_i from station (x_i, y_i),
    # the target lies on the line: sin(theta_i)*(x - x_i) - cos(theta_i)*(y - y_i) = 0
    # => sin(theta_i)*x - cos(theta_i)*y = sin(theta_i)*x_i - cos(theta_i)*y_i
    A = np.column_stack([np.sin(bearings_arr), -np.cos(bearings_arr)])
    b = np.sum(A * stations, axis=1)

    result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return result

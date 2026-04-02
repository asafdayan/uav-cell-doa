"""Tests for geometry utilities."""

import numpy as np
import pytest

from uav_cellular_doa_sim.geometry import (
    bearing,
    wrap_angle,
    angular_difference,
    bearing_line_intersection,
    triangulate_bearings,
)


class TestBearing:
    def test_east(self):
        assert bearing([0, 0], [1, 0]) == pytest.approx(0.0)

    def test_north(self):
        assert bearing([0, 0], [0, 1]) == pytest.approx(np.pi / 2)

    def test_west(self):
        assert bearing([0, 0], [-1, 0]) == pytest.approx(np.pi, abs=1e-10)

    def test_south(self):
        assert bearing([0, 0], [0, -1]) == pytest.approx(-np.pi / 2)

    def test_northeast(self):
        assert bearing([0, 0], [1, 1]) == pytest.approx(np.pi / 4)

    def test_with_offset(self):
        assert bearing([10, 20], [11, 20]) == pytest.approx(0.0)


class TestWrapAngle:
    def test_no_wrap_needed(self):
        assert wrap_angle(0.5) == pytest.approx(0.5)

    def test_wrap_positive(self):
        assert wrap_angle(2 * np.pi + 0.1) == pytest.approx(0.1, abs=1e-10)

    def test_wrap_negative(self):
        assert wrap_angle(-2 * np.pi - 0.1) == pytest.approx(-0.1, abs=1e-10)

    def test_pi(self):
        # pi should stay as pi (or -pi, both valid)
        result = wrap_angle(np.pi)
        assert abs(abs(result) - np.pi) < 1e-10


class TestAngularDifference:
    def test_zero(self):
        assert angular_difference(1.0, 1.0) == pytest.approx(0.0)

    def test_small(self):
        assert angular_difference(0.5, 0.3) == pytest.approx(0.2)

    def test_wrap_around(self):
        # 3.0 - (-3.0) = 6.0, wrapped should be close to 6 - 2pi
        result = angular_difference(3.0, -3.0)
        expected = 6.0 - 2 * np.pi
        assert result == pytest.approx(expected, abs=1e-10)


class TestBearingLineIntersection:
    def test_perpendicular(self):
        # Line from (0,0) going east, line from (5,5) going south
        result = bearing_line_intersection(
            np.array([0.0, 0.0]), 0.0,
            np.array([5.0, 5.0]), -np.pi / 2,
        )
        assert result is not None
        np.testing.assert_allclose(result, [5.0, 0.0], atol=1e-10)

    def test_45_degrees(self):
        # Line from (0,0) at 45 degrees, line from (10,0) at 135 degrees
        result = bearing_line_intersection(
            np.array([0.0, 0.0]), np.pi / 4,
            np.array([10.0, 0.0]), 3 * np.pi / 4,
        )
        assert result is not None
        np.testing.assert_allclose(result, [5.0, 5.0], atol=1e-10)

    def test_parallel_returns_none(self):
        result = bearing_line_intersection(
            np.array([0.0, 0.0]), 0.0,
            np.array([0.0, 5.0]), 0.0,
        )
        assert result is None


class TestTriangulateBearings:
    def test_perfect_bearings(self):
        """With perfect bearings, triangulation should recover exact position."""
        target = np.array([5.0, 7.0])
        stations = np.array([
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
        ])
        bearings = np.array([bearing(s, target) for s in stations])
        estimated = triangulate_bearings(stations, bearings)
        np.testing.assert_allclose(estimated, target, atol=1e-6)

    def test_noisy_bearings(self):
        """With small noise, triangulation should be approximately correct."""
        rng = np.random.default_rng(123)
        target = np.array([50.0, 70.0])
        stations = np.array([
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
        ])
        true_bearings = np.array([bearing(s, target) for s in stations])
        noisy_bearings = true_bearings + rng.normal(0, 0.01, size=4)
        estimated = triangulate_bearings(stations, noisy_bearings)
        np.testing.assert_allclose(estimated, target, atol=5.0)

    def test_too_few_bearings(self):
        with pytest.raises(ValueError, match="at least 2"):
            triangulate_bearings(np.array([[0.0, 0.0]]), np.array([0.5]))

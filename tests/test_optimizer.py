from math import degrees

import numpy as np
import pytest

from core.evaluator import EvaluationResult
from core.optimizer import (
    axial_convergence_deg,
    find_best_direction,
    make_tilt_grid,
    tilt_direction,
)

DIRECTION = np.array([0.0, 0.0, 1.0])
SIDE = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 1.0, 0.0])


def test_zero_tilt_keeps_direction():
    tilted = tilt_direction(DIRECTION, SIDE, UP, 0, 0)
    assert tilted == pytest.approx(DIRECTION)


def test_side_tilt_has_requested_angle():
    tilted = tilt_direction(DIRECTION, SIDE, UP, 5, 0)
    angle_deg = degrees(np.arccos(np.dot(tilted, DIRECTION)))
    assert angle_deg == pytest.approx(5.0)


def test_tilt_grid_covers_all_pairs():
    tilts = make_tilt_grid(1, 1)
    assert len(tilts) == 9
    assert (0, 0) in tilts


def make_result(bound_rad):
    status = "not_certified" if bound_rad is None else "certified"
    return EvaluationResult(
        status=status, bound_rad=bound_rad, limiting_depth_mm=0.0, min_margin_mm=0.0
    )


def test_best_direction_has_largest_bound():
    tilts = [(0, 0), (5, 0), (2, 0)]
    best_lps, _ = find_best_direction(
        DIRECTION, SIDE, UP, tilts, lambda direction: make_result(direction[0])
    )
    assert best_lps == pytest.approx(tilt_direction(DIRECTION, SIDE, UP, 5, 0))


def test_no_valid_direction_returns_none():
    best_lps, best_result = find_best_direction(
        DIRECTION, SIDE, UP, [(0, 0), (5, 0)], lambda direction: make_result(None)
    )
    assert best_lps is None
    assert best_result is None


def test_axial_convergence_deg():
    straight = np.array((0.0, -1.0, 0.0))
    diagonal = np.array((-1.0, -1.0, 0.0))

    assert np.isclose(axial_convergence_deg(straight), 0)
    assert np.isclose(axial_convergence_deg(diagonal), 45.0)


def test_find_best_direction_respects_convergence_limit():
    direction_lps = np.array((0.0, -1.0, 0.0))
    side_lps = np.array((-1.0, 0.0, 0.0))
    up_lps = np.array((0.0, 0.0, 1.0))
    tilts = [(0, 0), (10, 0), (20, 0)]

    def evaluate_direction(candidate_lps):
        # Fake evaluator: a larger convergence always gets a better score.
        return EvaluationResult(
            status="certified",
            bound_rad=0.1 + abs(candidate_lps[0]),
            limiting_depth_mm=0.0,
            min_margin_mm=1.0,
        )

    best_direction_lps, best_result = find_best_direction(
        direction_lps, side_lps, up_lps, tilts, evaluate_direction,
        max_convergence_deg=15,
    )

    assert np.isclose(axial_convergence_deg(best_direction_lps), 10)
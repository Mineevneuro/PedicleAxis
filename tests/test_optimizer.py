from math import degrees

import numpy as np
import pytest

from core.optimizer import make_tilt_grid, tilt_direction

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
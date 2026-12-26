from math import degrees, hypot
import numpy as np

import pytest

from core.evaluator import angular_robustness_bound
from core.evaluator import make_voxel_clearance_lower_bound
from core.volume import Volume
from core.evaluator import bone_along_axis
from core.evaluator import is_entry_zone_valid

def cylinder_clearance(point):
    x, y, _ = point
    return max(0.0, 5.0 - hypot(x, y))


def evaluate(**changes):
    params = dict(
        entry_lps=(0, 0, 0), direction_lps=(0, 0, 1),
        radius_mm=2.0, length_mm=20.0, s0_mm=10.0, max_step_mm=1.0,
        clearance_lower_bound=cylinder_clearance,
    )
    params.update(changes)
    return angular_robustness_bound(**params)


def test_nan_radius_is_rejected():
    with pytest.raises(ValueError):
        evaluate(radius_mm=float("nan"))


def test_non_unit_direction_is_rejected():
    with pytest.raises(ValueError):
        evaluate(direction_lps=(0, 0, 2))


def test_non_3_direction_is_rejected():
    with pytest.raises(ValueError):
        evaluate(direction_lps=(0, 1))


def test_length_mm_equals_is_rejected():
    with pytest.raises(ValueError):
        evaluate(length_mm=9.5)


def test_clearance_always_nan_is_rejected():
    with pytest.raises(ValueError):
        evaluate(clearance_lower_bound=lambda point: float("nan"))


def test_too_thick_screw_has_no_certificate():
    assert evaluate(radius_mm=6.0).status == "not_certified"


def make_cylinder_volume():
    spacing = 0.5
    xy = np.arange(49) * spacing - 12
    disk = xy[None, :] ** 2 + xy[:, None] ** 2 <= 8.0 ** 2
    mask = np.repeat(disk[None], 81, axis=0)
    return Volume(mask, (spacing,) * 3, (-12, -12, -10), np.eye(3))


def test_voxel_bound_is_conservative():
    voxel_clearance = make_voxel_clearance_lower_bound(make_cylinder_volume())
    voxel_rad = evaluate(clearance_lower_bound=voxel_clearance).bound_rad
    exact_rad = evaluate(clearance_lower_bound=lambda point: 8.0 - hypot(point[0], point[1])).bound_rad
    assert 0 < voxel_rad <= exact_rad


def test_zero_clearance_has_no_certificate():
    assert evaluate(clearance_lower_bound=lambda point: 0.0).status == "not_certified"


def test_known_cylinder():
    result = evaluate()
    assert result.status == "certified"
    assert degrees(result.bound_rad) == pytest.approx(6.991627, abs=1e-5)
    assert result.limiting_depth_mm == pytest.approx(20.0)
    assert result.min_margin_mm == pytest.approx(2.5)


def test_exact_fit_has_zero_margin():
    assert evaluate(radius_mm=4.5).status == "zero_margin"


def test_axis_through_center_stays_in_bone():
    inside = bone_along_axis(make_cylinder_volume(), (0, 0, 0), (0, 0, 1), [0, 10, 20])
    assert inside.tolist() == [True, True, True]


def test_sideways_axis_leaves_bone():
    inside = bone_along_axis(make_cylinder_volume(), (0, 0, 0), (1, 0, 0), [0, 5, 10])
    assert inside.tolist() == [True, True, False]


def test_entry_zone_rule():
    assert is_entry_zone_valid([False, True, True, True]) is True
    assert is_entry_zone_valid([False, True, False, True]) is False
    assert is_entry_zone_valid([True, True, True, True]) is True
    assert is_entry_zone_valid([False, False, False, False]) is False


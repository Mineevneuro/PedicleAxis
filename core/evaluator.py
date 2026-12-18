from math import ceil

import numpy as np


def angular_robustness_bound(
        *,
        entry_lps,
        direction_lps,
        radius_mm,
        length_mm,
        s0_mm,
        max_step_mm,
        clearance_lower_bound,
):
    interval_count = ceil((length_mm - s0_mm) / max_step_mm)
    depths_mm = np.linspace(s0_mm, length_mm, interval_count + 1)
    gaps_mm = np.diff(depths_mm)
    actual_step_mm = gaps_mm.max() if gaps_mm.size else 0.0
    print(actual_step_mm)

    entry = np.asarray(entry_lps, dtype=float)
    direction = np.asarray(direction_lps, dtype=float)

    # NOTE list comprehension
    points_lps = np.array([entry + depth * direction for depth in depths_mm])

    clearances = []

    for point in points_lps:
        clearance_mm = clearance_lower_bound(point)
        clearances.append(clearance_mm)
    clearances_mm = np.array(clearances)

    half_step_mm = actual_step_mm / 2
    margins_mm = clearances_mm - radius_mm - half_step_mm
    ratios = margins_mm / (2 * (depths_mm + half_step_mm))

    limiting_index = np.argmin(ratios)
    limiting_ratio = ratios[limiting_index]

    if limiting_ratio < 0:
        return None

    bound_rad = 2 * np.arcsin(min(1.0, limiting_ratio))
    return bound_rad, depths_mm[limiting_index]


# def voxel_center_clearance_lower_bound(edt_at_center_mm, spacing_xyz):
#     half_diagonal_mm = np.linalg.norm(spacing_xyz) / 2
#     return max(0.0, edt_at_center_mm - half_diagonal_mm)

def voxel_center_clearance_lower_bound(
    edt_at_center_mm, spacing_xyz, *, distance_to_center_mm=0.0
):
    half_diagonal_mm = np.linalg.norm(spacing_xyz) / 2
    return max(0.0, edt_at_center_mm - half_diagonal_mm - distance_to_center_mm)


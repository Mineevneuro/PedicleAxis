from math import ceil
from scipy.ndimage import distance_transform_edt
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvaluationResult:
    status: str
    bound_rad: float | None
    limiting_depth_mm: float
    min_margin_mm: float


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
    # Check the enter:
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("radius_mm must be a positive finite number")
    elif not np.isfinite(s0_mm) or s0_mm <= 0:
        raise ValueError("s0_mm must be a positive finite number")
    elif not np.isfinite(max_step_mm) or max_step_mm <= 0:
        raise ValueError("max_step_mm must be a positive finite number")
    elif not np.isfinite(length_mm) or length_mm <= s0_mm:
        raise ValueError("length_mm must be a finite number and greater than s0_mm")

    # Check the directions:
    direction = np.asarray(direction_lps, dtype=float)
    if not direction.shape == (3,):
        raise ValueError ("direction must have exactly 3 components")
    if not np.isclose(np.linalg.norm(direction), 1.0):
        raise ValueError("direction norm must be close to 1.0")
        
    interval_count = ceil((length_mm - s0_mm) / max_step_mm)
    depths_mm = np.linspace(s0_mm, length_mm, interval_count + 1)
    gaps_mm = np.diff(depths_mm)
    actual_step_mm = gaps_mm.max() if gaps_mm.size else 0.0

    entry = np.asarray(entry_lps, dtype=float)

    # NOTE list comprehension
    points_lps = np.array([entry + depth * direction for depth in depths_mm])

    clearances = []

    for point in points_lps:
        clearance_mm = clearance_lower_bound(point)
        clearances.append(clearance_mm)
    clearances_mm = np.array(clearances)
    if not np.all(np.isfinite(clearances_mm)):
        raise ValueError("all clearances_mm must be finite numbers")

    half_step_mm = actual_step_mm / 2
    margins_mm = clearances_mm - radius_mm - half_step_mm
    ratios = margins_mm / (2 * (depths_mm + half_step_mm))

    limiting_index = np.argmin(ratios)
    limiting_ratio = ratios[limiting_index]

    limiting_depth_mm = depths_mm[limiting_index]
    min_margin_mm = margins_mm.min()

    if limiting_ratio < 0:
        return EvaluationResult(
            status="not_certified",
            bound_rad=None,
            limiting_depth_mm=limiting_depth_mm,
            min_margin_mm=min_margin_mm,
        )

    elif limiting_ratio == 0:
        return EvaluationResult(
            status="zero_margin",
            bound_rad=0.0,
            limiting_depth_mm=limiting_depth_mm,
            min_margin_mm=min_margin_mm
        )
    else:
        return EvaluationResult(
            status="certified",
            bound_rad=2 * np.arcsin(min(1.0, limiting_ratio)),
            limiting_depth_mm=limiting_depth_mm,
            min_margin_mm=min_margin_mm    
        )



def voxel_center_clearance_lower_bound(
    edt_at_center_mm, spacing_xyz, *, distance_to_center_mm=0.0
):
    half_diagonal_mm = np.linalg.norm(spacing_xyz) / 2
    return max(0.0, edt_at_center_mm - half_diagonal_mm - distance_to_center_mm)


def make_voxel_clearance_lower_bound(volume):
    mask = volume.data
    padded_mask = np.pad(mask, pad_width=1, mode="constant", constant_values = False)
    padded_edt = distance_transform_edt(padded_mask, sampling=volume.spacing[::-1])
    edt = padded_edt[1:-1, 1:-1, 1:-1]


    def clearance_lower_bound(point_lps):
        continuous_zyx = volume.physical_to_zyx(point_lps)
        z, y, x = np.rint(continuous_zyx).astype(int)
        nz, ny, nx = edt.shape

        if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx):
            return 0.0

        edt_at_center_mm = edt[z, y, x]

        center_lps = volume.zyx_to_physical((z, y, x))
        distance_to_center_mm = np.linalg.norm(np.array(point_lps) - center_lps)

        return voxel_center_clearance_lower_bound(
            edt_at_center_mm, 
            volume.spacing, 
            distance_to_center_mm=distance_to_center_mm
            )

    return clearance_lower_bound


def bone_along_axis(volume, entry_lps, direction_lps, depths_mm):
    entry = np.asarray(entry_lps, dtype=float)
    direction = np.asarray(direction_lps, dtype=float)

    inside = []
    nz, ny, nx = volume.data.shape
    for depth in depths_mm:
        point_lps = entry + depth * direction
        continuous_zyx = volume.physical_to_zyx(point_lps)
        z, y, x = np.rint(continuous_zyx).astype(int)
        if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx):
            inside.append(False)
            continue
        inside.append(bool(volume.data[z, y, x]))
    return np.array(inside)


def is_entry_zone_valid(inside):
    # Check the axis from the entry point to depth s0. 
    #  The axis may start outside the bone, but must not leave it
    # after entering. In-out-in trajectories are not supported.

    inside = np.asarray(inside, dtype=bool)
    entered_bone = False
    
    for in_bone in inside:
        if in_bone == True:
            entered_bone = True
        elif entered_bone:
            return False
    return entered_bone
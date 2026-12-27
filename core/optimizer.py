"""Search for a more tolerant screw direction around the planned one."""

import numpy as np

from core.evaluator import angular_robustness_bound, make_voxel_clearance_lower_bound


def tilt_direction(direction_lps, side_lps, up_lps, side_deg, up_deg):
    """Tilt the screw direction sideways and up by the given angles."""
    side_shift = np.tan(np.radians(side_deg))
    up_shift = np.tan(np.radians(up_deg))

    tilted = direction_lps + side_shift * side_lps + up_shift * up_lps
    return (tilted / np.linalg.norm(tilted))


def make_tilt_grid(max_tilt_deg, step_deg):
    """List all (side, up) tilt pairs, in degrees."""
    angles_deg = np.arange(-max_tilt_deg, max_tilt_deg + step_deg / 2, step_deg)

    tilts = []
    for side_deg in angles_deg:
        for up_deg in angles_deg:
            tilts.append((side_deg, up_deg))
    return tilts


def find_best_direction(direction_lps, side_lps, up_lps, tilts, evaluate_direction, max_convergence_deg=None):
    """Return the tilted direction with the largest angular tolerance"""
    best_direction_lps = None
    best_result = None

    for side_deg, up_deg in tilts:
        candidate_lps = tilt_direction(direction_lps, side_lps, up_lps, side_deg, up_deg)
        if max_convergence_deg is not None:
            convergence_deg = axial_convergence_deg(candidate_lps)
            if convergence_deg > max_convergence_deg:
                continue
        result = evaluate_direction(candidate_lps)

        if result.bound_rad is None:
            continue

        if best_result is None or best_result.bound_rad < result.bound_rad:
            best_direction_lps = candidate_lps
            best_result = result

    return best_direction_lps, best_result


def axial_convergence_deg(direction_lps):
    """Return the angle from the sagittal plane, in the scanner axial plane."""
    x = direction_lps[0]
    y = direction_lps[1]
    convergence_deg = np.rad2deg(np.arctan2(abs(x), abs(y)))
    return convergence_deg


def optimize_screw_direction(
    vertebra, entry_lps, direction_lps, radius_mm, length_mm, s0_mm,
    max_tilt_deg, max_convergence_deg,
):
    """Find the most tolerant direction for a screw with a fixed entry point."""

    side_lps = np.cross(direction_lps, [0, 0, 1])
    side_lps = side_lps / np.linalg.norm(side_lps)
    up_lps = np.cross(side_lps, direction_lps)

    max_step_mm = vertebra.spacing.min() / 2
    clearance = make_voxel_clearance_lower_bound(vertebra)

    def evaluate_direction(candidate_lps):
        """Evaluate the same screw in another direction."""
        return angular_robustness_bound(
            entry_lps=entry_lps,
            direction_lps=candidate_lps,
            radius_mm=radius_mm,
            length_mm=length_mm,
            s0_mm=s0_mm,
            max_step_mm=max_step_mm,
            clearance_lower_bound=clearance,
        )

    tilts = make_tilt_grid(max_tilt_deg, 1)

    return find_best_direction(
        direction_lps, side_lps, up_lps, tilts, evaluate_direction,
        max_convergence_deg=max_convergence_deg,
)
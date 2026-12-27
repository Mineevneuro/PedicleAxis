"""Search for a more tolerant screw direction around the planned one."""

import numpy as np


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
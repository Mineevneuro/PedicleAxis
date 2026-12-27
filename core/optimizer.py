"""Search for a more tolerant screw direction around the planned one."""

import numpy as np


def tilt_direction(direction_lps, side_lps, up_lps, side_deg, up_deg):
    """Tilt the screw direction sideways and up by the given angles."""
    side_shift = np.tan(np.radians(side_deg))
    up_shift = np.tan(np.radians(up_deg))

    tilted = direction_lps + side_shift * side_lps + up_shift * up_lps
    return (tilted / np.linalg.norm(tilted))
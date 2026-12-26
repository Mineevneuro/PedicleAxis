"""Evaluate one manually planned L5 pedicle screw. Research use only."""

from math import degrees

import numpy as np

from core.evaluator import (
    angular_robustness_bound,
    bone_along_axis,
    is_entry_zone_valid,
    make_voxel_clearance_lower_bound,
)
from core.segmentation import extract_vertebra, read_mask

MASK_PATH = (
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )
L5_LABEL = 24

# Points placed manually in 3D Slicer, LPS, mm
entry_lps = np.array((40.616, 220.526, -192.906))
target_lps = np.array((12.171, 185.222, -201.906))

radius_mm = 2.5
length_mm = 40.0
s0_mm = 8.0

vertebra = extract_vertebra(read_mask(MASK_PATH), L5_LABEL)

# calculate the direction_lps
entry_to_target = target_lps - entry_lps
direction_lps = entry_to_target / np.linalg.norm(entry_to_target)

# check the entry_zone
entry_depths_mm = np.arange(0, s0_mm + 0.25, 0.25)
points_in_bone = bone_along_axis(vertebra, entry_lps, direction_lps, entry_depths_mm)
entry_zone_valid = is_entry_zone_valid(points_in_bone)
print("Entry zone valid:", entry_zone_valid)

# 3. calculating the final result
max_step_mm = vertebra.spacing.min() / 2
clearance = make_voxel_clearance_lower_bound(vertebra)

result = angular_robustness_bound(
    entry_lps=entry_lps,
    direction_lps=direction_lps,
    radius_mm=radius_mm,
    length_mm=length_mm,
    s0_mm=s0_mm,
    max_step_mm=max_step_mm,
    clearance_lower_bound=clearance,
)

print("Status:", result.status)
print("Limiting depth, mm:", result.limiting_depth_mm)
print("Minimum margin, mm:", result.min_margin_mm)

if result.bound_rad is not None:
    print("Angular tolerance, deg:", degrees(result.bound_rad))
else:
    print("Angular tolerance: not guaranteed for this mask")

"""Evaluate one manually planned L5 pedicle screw. Research use only."""

from math import degrees

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
from scipy.ndimage import map_coordinates

from core.evaluator import (
    angular_robustness_bound,
    bone_along_axis,
    is_entry_zone_valid,
    make_voxel_clearance_lower_bound,
)
from core.optimizer import find_best_direction, make_tilt_grid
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

# Move the whole screw up, keeping its direction
lift_mm = 0.0
side_lps = np.cross(direction_lps, [0, 0, 1])
side_lps = side_lps / np.linalg.norm(side_lps)
up_lps = np.cross(side_lps, direction_lps)
entry_lps = entry_lps + lift_mm * up_lps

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


# Search for a more tolerant direction from the same entry point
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

max_tilt_deg = 10
tilts = make_tilt_grid(max_tilt_deg, 1)
best_direction_lps, best_result = find_best_direction(
    direction_lps, side_lps, up_lps, tilts, evaluate_direction, max_convergence_deg=45.0,
)

if best_result is None:
    print("No certified direction found")
else:
    tilt_deg = degrees(np.arccos(np.dot(direction_lps, best_direction_lps)))
    print("Best angular tolerance, deg:", degrees(best_result.bound_rad))
    print("Tilt from the plan, deg:", tilt_deg)

# Slice along the screw
plot_depths_mm = np.arange(-10, 60, 0.5)
plot_offsets_mm = np.arange(-30, 30, 0.5)

rows = []
for offset_mm in plot_offsets_mm:
    shifted_entry_lps = entry_lps + offset_mm * side_lps
    rows.append(bone_along_axis(vertebra, shifted_entry_lps, direction_lps, plot_depths_mm))

plt.figure(figsize=(9, 7))
plt.imshow(np.array(rows), origin="lower", extent=(-10, 60, -30, 30), cmap="gray")
plt.fill_between([0, length_mm], -radius_mm, radius_mm, color="tab:orange", alpha=0.6, label="Screw")
plt.axvline(result.limiting_depth_mm, color="red", linestyle="--", label="weakest point")
plt.xlabel("Depth along the screw, mm")
plt.ylabel("Sideways, mm (up = towards midline)")
plt.title("L5, VerSe'19, sub-verse010")
plt.legend()
plt.savefig("docs/figures/l5_screw_demo.png", dpi=150)

# 3D view and the section across the screw
# CT section across the screw
CT_PATH = (
    "data/dataset-verse19validation/rawdata/"
    "sub-verse010/sub-verse010_ct.nii.gz"
)
ct = read_mask(CT_PATH)

section_offsets_mm = np.arange(-20, 20.25, 0.25)
side_grid_mm, up_grid_mm = np.meshgrid(section_offsets_mm, section_offsets_mm)


def section_across_screw(volume, depth_mm, order):
    """Sample a section perpendicular to the screw. order: 0 mask, 1 CT."""
    center_lps = entry_lps + depth_mm * direction_lps
    points_lps = (
        center_lps
        + side_grid_mm[..., None] * side_lps
        + up_grid_mm[..., None] * up_lps
    )
    points_xyz = (points_lps - volume.origin) @ volume.direction / volume.spacing
    points_zyx = np.moveaxis(points_xyz[..., ::-1], -1, 0)
    return map_coordinates(volume.data.astype(np.float32), points_zyx, order=order, cval=0)


figure, view = plt.subplots(figsize=(8, 8))
figure.subplots_adjust(bottom=0.18)
depth_slider = Slider(
    figure.add_axes([0.2, 0.05, 0.6, 0.04]), "Depth, mm", 0, length_mm,
    valinit=result.limiting_depth_mm, valstep=0.5,
)


def show_depth(depth_mm):
    """Draw CT, mask outline and screw at one depth."""
    view.clear()
    view.imshow(
        section_across_screw(ct, depth_mm, order=1),
        origin="lower", extent=(-20, 20, -20, 20), cmap="gray", vmin=-200, vmax=900,
    )
    view.contour(
        side_grid_mm, up_grid_mm, section_across_screw(vertebra, depth_mm, order=0),
        levels=[0.5], colors="cyan", linewidths=1,
    )
    view.add_patch(plt.Circle((0, 0), radius_mm, fill=False, color="tab:orange", linewidth=3))
    view.set(
        title=f"L5, depth {depth_mm:.1f} mm",
        xlabel="Sideways, mm (right = towards midline)", ylabel="Up, mm",
    )
    figure.canvas.draw_idle()


depth_slider.on_changed(show_depth)
show_depth(result.limiting_depth_mm)

plt.show()
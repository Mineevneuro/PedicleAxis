import numpy as np
import matplotlib.pyplot as plt

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
from core.anatomical_frame import AnatomicalFrame


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

vertebra = extract_vertebra(mask, 23)

analysis = VertebraAnalysis(vertebra)

analysis.compute_edt()
analysis.compute_skeleton()
analysis.build_graph()
analysis.extract_main_cycle()
analysis.extract_body_core()

frame = AnatomicalFrame.from_landmarks(
    analysis.cycle_physical,
    analysis.body_point
)

local_coordinates = frame.physical_to_local(
    analysis.cycle_physical
)

# Ring classification

cycle_x = local_coordinates[:, 0]
cycle_y = local_coordinates[:, 1]

cycle_angles = np.degrees(
    np.arctan2(cycle_x, -cycle_y)
)

anterior = np.abs(cycle_angles) <= 45
posterior = np.abs(cycle_angles) >= 135

left_lateral = (
    (cycle_angles > 45)
    & (cycle_angles < 135)
)

right_lateral = (
    (cycle_angles < -45)
    & (cycle_angles > -135)
)

# Visualisation

fig, ax = plt.subplots(figsize=(8, 8))

closed = np.vstack([
    local_coordinates,
    local_coordinates[0]
])

ax.plot(
    closed[:, 0],
    closed[:, 1],
    color="gray",
    alpha=0.4
)

for name, region, color in (
    ("Anterior", anterior, "orange"),
    ("Posterior", posterior, "green"),
    ("Left lateral", left_lateral, "blue"),
    ("Right lateral", right_lateral, "red")
):
    ax.scatter(
        cycle_x[region],
        cycle_y[region],
        c=color,
        s=30,
        label=name
    )

body_local = frame.physical_to_local(
    analysis.body_point
)

ax.scatter(
    body_local[0],
    body_local[1],
    c="black",
    marker="*",
    s=150,
    label="Body anchor"
)

ax.scatter(0, 0, c="black", marker="+", s=100)

ax.set_aspect("equal")
ax.invert_yaxis()

ax.set_xlabel("Local lateral X (mm)")
ax.set_ylabel("Local AP Y (mm)")
ax.set_title("L4 — Local Ring Classification")

ax.legend()
ax.grid(alpha=0.3)

plt.show()
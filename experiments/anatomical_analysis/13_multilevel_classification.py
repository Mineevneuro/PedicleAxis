import numpy as np
import matplotlib.pyplot as plt

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
from core.anatomical_frame import AnatomicalFrame


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

fig, axes = plt.subplots(
    1, 5,
    figsize=(18, 5),
    sharex=True,
    sharey=True
)

for label, ax in zip(range(20, 25), axes):

    vertebra = extract_vertebra(mask, label)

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

    for region, color in (
        (anterior, "orange"),
        (posterior, "green"),
        (left_lateral, "blue"),
        (right_lateral, "red")
    ):
        ax.scatter(
            cycle_x[region],
            cycle_y[region],
            c=color,
            s=15
        )

    body_local = frame.physical_to_local(
        analysis.body_point
    )

    ax.scatter(
        body_local[0],
        body_local[1],
        marker="*",
        c="black",
        s=100
    )

    ax.set_title(f"L{label - 19}")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    print(
        f"L{label - 19}:",
        "Skeleton:", len(analysis.coordinates),
        "Cycle:", len(analysis.main_cycle),
        "EDT max:", analysis.distance_map.max()
    )

axes[0].invert_yaxis()

plt.tight_layout()
plt.show()
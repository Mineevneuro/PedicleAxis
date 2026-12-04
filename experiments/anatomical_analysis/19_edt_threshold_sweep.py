import numpy as np
import matplotlib.pyplot as plt

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
from scipy.ndimage import label as cc_label


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

labels = range(20, 25)
thresholds = (1, 2, 3, 4, 5, 6, 7)

fig, axes = plt.subplots(
    len(labels),
    len(thresholds),
    figsize=(18, 9)
)

for i, label in enumerate(labels):

    vertebra = extract_vertebra(mask, label)

    analysis = VertebraAnalysis(vertebra)
    analysis.compute_edt()

    distance_map = analysis.distance_map

    body_index = np.unravel_index(
        np.argmax(distance_map),
        distance_map.shape
    )

    z = body_index[0]

    original_projection = vertebra.data[z]

    body_core = distance_map >= 7.0

    components, count = cc_label(
        body_core,
        structure=np.ones((3, 3, 3), dtype=bool)
    )

    print(f"\nL{label - 19}")
    print("Body core voxels:", np.count_nonzero(body_core))
    print("Connected components:", count)

    sizes = np.bincount(components.ravel())[1:]

    print("Component sizes:", sorted(sizes, reverse=True))

    for j, threshold in enumerate(thresholds):

        core_mask = distance_map >= threshold

        projection = core_mask[z]

        ax = axes[i, j]

        ax.imshow(
            original_projection,
            cmap="gray",
            alpha=0.2
        )

        ax.contour(
            projection.astype(float),
            levels=[0.5],
            colors=["dodgerblue"]
        )

        ax.set_title(
            f"L{label - 19} | EDT ≥ {threshold}"
        )

        ax.axis("off")

plt.tight_layout()
plt.show()
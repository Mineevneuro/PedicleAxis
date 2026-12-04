import numpy as np
import matplotlib.pyplot as plt

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

fig = plt.figure(figsize=(15, 5))

for i, label in enumerate((21, 22, 24), start=1):

    vertebra = extract_vertebra(mask, label)

    analysis = VertebraAnalysis(vertebra)

    analysis.compute_edt()
    analysis.compute_skeleton()
    analysis.build_graph()

    G = analysis.graph

    coordinates = np.array(list(G.nodes))

    degrees = np.array([
        G.degree(node)
        for node in G.nodes
    ])

    ax = fig.add_subplot(1, 3, i, projection="3d")

    scatter = ax.scatter(
        coordinates[:, 2],
        coordinates[:, 1],
        coordinates[:, 0],
        c=degrees,
        cmap="turbo",
        s=12,
        vmin=1,
        vmax=26,
        depthshade=False
    )

    ax.set_title(f"L{label - 19}")
    ax.set_box_aspect(vertebra.data.shape[::-1])
    ax.view_init(elev=90, azim=-90)

fig.colorbar(
    scatter,
    ax=fig.axes,
    label="Node degree",
    shrink=0.6
)

plt.show()
import numpy as np

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

fig = plt.figure(figsize=(18, 6))

for i, label in enumerate(range(20, 25), start=1):

    vertebra = extract_vertebra(mask, label)

    analysis = VertebraAnalysis(vertebra)
    analysis.compute_edt()

    body_core = analysis.distance_map >= 7.0

    core_indices = np.argwhere(body_core)

    core_points = np.array([
        vertebra.zyx_to_physical(index)
        for index in core_indices
    ])

    centroid = core_points.mean(axis=0)

    centered_points = core_points - centroid

    U, S, Vt = np.linalg.svd(
        centered_points,
        full_matrices=False
    )

    left = Vt[0].copy()
    superior = Vt[2].copy()

    if left[0] < 0:
        left = -left

    if superior[2] < 0:
        superior = -superior

    posterior = np.cross(superior, left)

    basis = np.column_stack((
        left,
        posterior,
        superior
    ))
    
    vertices, faces, _, _ = marching_cubes(
    vertebra.data.astype(np.float32),
    level=0.5,
    step_size=2
)

    vertices_physical = np.array([
        vertebra.zyx_to_physical(vertex)
        for vertex in vertices
    ])

    ax = fig.add_subplot(1, 5, i, projection="3d")

    ax.plot_trisurf(
        vertices_physical[:, 0],
        vertices_physical[:, 1],
        vertices_physical[:, 2],
        triangles=faces,
        color="lightgray",
        alpha=0.15,
        linewidth=0
    )

    ax.scatter(
        core_points[:, 0],
        core_points[:, 1],
        core_points[:, 2],
        c="dodgerblue",
        s=1,
        alpha=0.1
    )

    ax.scatter(*centroid, c="black", s=30)

    for vector, color, name in (
        (left, "red", "L"),
        (posterior, "green", "P"),
        (superior, "blue", "S")
    ):
        ax.quiver(
            *centroid,
            *vector,
            length=30,
            color=color,
            linewidth=2
        )

        endpoint = centroid + vector * 33

        ax.text(
            *endpoint,
            name,
            color=color
        )

    ax.set_box_aspect(
        np.ptp(vertices_physical, axis=0)
    )

    ax.set_title(f"L{label - 19}")
    ax.view_init(elev=30, azim=-60)
    ax.set_axis_off()

    print(f"\n--- L{label - 19} ---")
    print("Centroid:", centroid)
    print("Singular values:", S)
    print("Principal axes:")
    print(Vt)
    print("Variance ratio:", S ** 2 / np.sum(S ** 2))
    print("Left:", left)
    print("Posterior:", posterior)
    print("Superior:", superior)

    print("Determinant:", np.linalg.det(basis))

    print(
        "Orthonormal:",
        np.allclose(
            basis.T @ basis,
            np.eye(3)
        )
    )

plt.tight_layout()
plt.show()
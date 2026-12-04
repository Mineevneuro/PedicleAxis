import numpy as np

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis


mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

for label in range(20, 25):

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
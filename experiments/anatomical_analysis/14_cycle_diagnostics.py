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
    analysis.compute_skeleton()
    analysis.build_graph()
    analysis.extract_main_cycle()

    relative_coordinates = (
        analysis.cycle_physical
        - analysis.cycle_physical.mean(axis=0)
    )

    U, S, Vt = np.linalg.svd(
        relative_coordinates,
        full_matrices=False
    )

    plane_distances = relative_coordinates @ Vt[2]

    planarity = S[2] ** 2 / np.sum(S ** 2)

    print(f"\n--- L{label - 19} ---")
    print("Skeleton nodes:", len(analysis.coordinates))
    print("Graph edges:", analysis.graph.number_of_edges())
    print("Independent cycles:", len(analysis.cycles))
    print("Main cycle nodes:", len(analysis.main_cycle))

    print("Singular values:", S)
    print("Out-of-plane variance:", planarity * 100, "%")

    print("Mean plane deviation:",
          np.mean(np.abs(plane_distances)))

    print("Max plane deviation:",
          np.max(np.abs(plane_distances)))
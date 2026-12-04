import numpy as np
import networkx as nx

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

    print(f"\n--- L{label - 19} ---")

    for connectivity, max_offset in (
        (6, 1),
        (18, 2),
        (26, 3)
    ):
        G = analysis.graph.copy()

        edges_to_remove = []

        for u, v in G.edges():

            offset = np.abs(
                np.array(u) - np.array(v)
            )

            if offset.sum() > max_offset:
                edges_to_remove.append((u, v))

        G.remove_edges_from(edges_to_remove)

        components = nx.number_connected_components(G)

        cycles = nx.cycle_basis(G)

        longest_cycle = max(
            (len(cycle) for cycle in cycles),
            default=0
        )

        print(f"\nConnectivity: {connectivity}")
        print("Nodes:", G.number_of_nodes())
        print("Edges:", G.number_of_edges())
        print("Components:", components)
        print("Independent cycles:", len(cycles))
        print("Longest cycle:", longest_cycle)
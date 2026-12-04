import numpy as np
import networkx as nx

from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from itertools import product

from .volume import Volume

# Class for vertebra analysis

class VertebraAnalysis:
    def __init__(self, volume: Volume):
        self.volume = volume

        self.distance_map = None
        self.skeleton = None
        self.coordinates = None
        self.graph = None
        self.cycles = None
        self.main_cycle = None
        self.cycle_physical = None
        self.body_point = None
        self.body_core = None
        self.body_index = None

# method for EDT

    def compute_edt(self):
        self.distance_map = distance_transform_edt(
            self.volume.data,
            sampling=self.volume.spacing[::-1]
        )

        return self.distance_map

# method for skeleton

    def compute_skeleton(self):
        self.skeleton = skeletonize(
            self.volume.data,
            method="lee"
        )

        self.coordinates = np.argwhere(self.skeleton)

        return self.skeleton

# method for graph computation

    def build_graph(self):
        if self.skeleton is None or self.distance_map is None:
            raise RuntimeError(
                "Compute EDT and skeleton before building graph"
            )

        G = nx.Graph()

        for z, y, x in self.coordinates:
            G.add_node(
                (z, y, x),
                edt=float(self.distance_map[z, y, x])
            )

        offsets = [
            offset
            for offset in product((-1, 0, 1), repeat=3)
            if offset != (0, 0, 0)
        ]

        for z, y, x in G.nodes:
            for dz, dy, dx in offsets:
                neighbor = (z + dz, y + dy, x + dx)

                if neighbor in G:
                    G.add_edge((z, y, x), neighbor)

        self.graph = G

        return self.graph

    # Extracting the main cycle of the vertebrta

    def extract_main_cycle(self):
        if self.graph is None:
            raise RuntimeError("Build graph first")

        self.cycles = nx.cycle_basis(self.graph)

        if not self.cycles:
            raise ValueError("No cycles found in skeleton graph")

        self.main_cycle = max(self.cycles, key=len)

        self.cycle_physical = np.array([
            self.volume.index_to_physical((x, y, z))
            for z, y, x in self.main_cycle
        ])

        return self.main_cycle

    def extract_body_core(self, threshold=7.0):
        if self.distance_map is None:
            raise RuntimeError("Compute EDT first")

        self.body_core = self.distance_map >= threshold

        self.body_index = np.unravel_index(
            np.argmax(self.distance_map),
            self.distance_map.shape
        )

        self.body_point = self.volume.zyx_to_physical(
            self.body_index
        )
        return self.body_core

from PySide6 import QtCore, QtGui, QtWidgets

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

import SimpleITK as sitk
import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import marching_cubes
from scipy.ndimage import distance_transform_edt
import networkx as nx
from itertools import product


# ==========================================
# Volume model
# ==========================================

class Volume:
    def __init__(self, data, spacing, origin, direction):
        self.data = data
        self.spacing = np.array(spacing)
        self.origin = np.array(origin)
        self.direction = np.array(direction).reshape(3, 3)

    def index_to_physical(self, index):
        index = np.array(index)
        return self.origin + self.direction @ (
            index * self.spacing
        )

    def physical_to_index(self, point):
        point = np.array(point)
        inverse_direction = np.linalg.inv(self.direction)

        return (
            inverse_direction @ (point - self.origin)
        ) / self.spacing


# ==========================================
# Data loading and vertebra extraction
# ==========================================

def read_mask(path):
    image = sitk.ReadImage(path)
    image = sitk.DICOMOrient(image, "LPS")

    return Volume(
        sitk.GetArrayFromImage(image),
        image.GetSpacing(),
        image.GetOrigin(),
        image.GetDirection()
    )


def extract_vertebra(volume, label, padding=5):
    binary_mask = volume.data == label

    if not np.any(binary_mask):
        raise ValueError(
            f"Label {label} not found in segmentation"
        )

    z, y, x = np.nonzero(binary_mask)

    z_start = max(0, z.min() - padding)
    z_stop = min(
        binary_mask.shape[0], z.max() + padding + 1
    )

    y_start = max(0, y.min() - padding)
    y_stop = min(
        binary_mask.shape[1], y.max() + padding + 1
    )

    x_start = max(0, x.min() - padding)
    x_stop = min(
        binary_mask.shape[2], x.max() + padding + 1
    )

    binary_roi = binary_mask[
        z_start:z_stop,
        y_start:y_stop,
        x_start:x_stop
    ]

    roi_origin = volume.index_to_physical(
        (x_start, y_start, z_start)
    )

    return Volume(
        binary_roi,
        volume.spacing,
        roi_origin,
        volume.direction
    )


# ==========================================
# Load L4
# ==========================================

mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

vertebra = extract_vertebra(mask, 23)

z_size, y_size, x_size = vertebra.data.shape


# ==========================================
# EDT and skeletonization
# ==========================================

skeleton = skeletonize(
    vertebra.data,
    method="lee"
)

distance_map = distance_transform_edt(
    vertebra.data,
    sampling=vertebra.spacing[::-1]
)

coordinates = np.argwhere(skeleton)


# ==========================================
# Skeleton graph
# ==========================================

G = nx.Graph()

for z, y, x in coordinates:
    G.add_node(
        (z, y, x),
        edt=float(distance_map[z, y, x])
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


# ==========================================
# Main cycle extraction
# ==========================================

cycles = nx.cycle_basis(G)

if not cycles:
    raise ValueError("No cycles found in skeleton graph")

main_cycle = max(cycles, key=len)
main_cycle_coordinates = np.array(main_cycle)

closed_cycle = np.vstack([
    main_cycle_coordinates,
    main_cycle_coordinates[0]
])


# ==========================================
# Statistics
# ==========================================

print("\n--- Main Cycle Analysis ---")
print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())
print("Components:", nx.number_connected_components(G))
print("Independent cycles:", len(cycles))
print("Main cycle nodes:", len(main_cycle))
print("Backend:", plt.get_backend())


# ==========================================
# Surface mesh
# ==========================================

vertices, faces, normals, values = marching_cubes(
    vertebra.data.astype(np.float32),
    level=0.5,
    step_size=2
)


# ==========================================
# Visualization
# ==========================================

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection="3d")

# Vertebra surface
ax.plot_trisurf(
    vertices[:, 2],
    vertices[:, 1],
    vertices[:, 0],
    triangles=faces,
    color="lightgray",
    alpha=0.12,
    linewidth=0
)

# Full skeleton
ax.scatter(
    coordinates[:, 2],
    coordinates[:, 1],
    coordinates[:, 0],
    s=3,
    c="gray",
    alpha=0.3
)

# Main cycle
ax.plot(
    closed_cycle[:, 2],
    closed_cycle[:, 1],
    closed_cycle[:, 0],
    color="green",
    linewidth=3
)

ax.set_xlim(0, x_size)
ax.set_ylim(0, y_size)
ax.set_zlim(0, z_size)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_box_aspect((x_size, y_size, z_size))
ax.set_title("L4 — Main Skeleton Cycle")

ax.view_init(elev=90, azim=-90)
ax.set_proj_type("ortho")
ax.mouse_init()

plt.show(block=True)

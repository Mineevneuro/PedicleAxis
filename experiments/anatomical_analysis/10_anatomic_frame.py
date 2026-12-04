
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
# cycle edt
# ==========================================


cycle_edt = np.array([
    G.nodes[node]["edt"]
    for node in main_cycle
])


start_index = np.argmax(cycle_edt)

cycle_edt = np.roll(cycle_edt, -start_index)

main_cycle_coordinates = np.roll(
    main_cycle_coordinates,
    -start_index,
    axis=0
)


closed_cycle = np.vstack([
    main_cycle_coordinates,
    main_cycle_coordinates[0]
])

steps = np.diff(closed_cycle, axis=0)

step_lengths = np.linalg.norm(
    steps * vertebra.spacing[::-1],
    axis=1
)

arc_length = np.concatenate([
    [0.0],
    np.cumsum(step_lengths)
])

closed_edt = np.append(cycle_edt, cycle_edt[0])


cycle_physical = np.array([
    vertebra.index_to_physical((x, y, z))
    for z, y, x in main_cycle_coordinates
])

cycle_center = cycle_physical.mean(axis=0)

relative_coordinates = cycle_physical - cycle_center

cycle_x = relative_coordinates[:, 0]
cycle_y = relative_coordinates[:, 1]

cycle_angles = np.degrees(
    np.arctan2(cycle_x, -cycle_y)
)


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



U, S, Vt = np.linalg.svd(
    relative_coordinates,
    full_matrices=False
)

print("Singular values:", S)
print("Principal axes:\n", Vt)

plane_normal = Vt[2]

print("Plane normal:", plane_normal)

plane_distances = relative_coordinates @ plane_normal

print("Mean plane deviation:",
      np.mean(np.abs(plane_distances)))

print("Max plane deviation:",
      np.max(np.abs(plane_distances)))



superior_axis = Vt[2].copy()

if superior_axis[2] < 0:
    superior_axis = -superior_axis


body_index = np.unravel_index(
    np.argmax(distance_map),
    distance_map.shape
)

body_point = vertebra.index_to_physical(
    body_index[::-1]
)

body_index = np.unravel_index(
    np.argmax(distance_map),
    distance_map.shape
)

body_point = vertebra.index_to_physical(
    body_index[::-1]
)


anterior_axis = (
    body_vector
    - np.dot(body_vector, superior_axis) * superior_axis
)

anterior_norm = np.linalg.norm(anterior_axis)

if anterior_norm < 1e-6:
    raise ValueError("Cannot determine anterior direction")

anterior_axis /= anterior_norm


left_axis = np.cross(
    superior_axis,
    anterior_axis
)

left_axis /= np.linalg.norm(left_axis)



cycle_x = relative_coordinates @ left_axis

cycle_y = relative_coordinates @ (-anterior_axis)

cycle_z = relative_coordinates @ superior_axis


basis = np.column_stack([
    left_axis,
    -anterior_axis,
    superior_axis
])

print("Anatomical basis:\n", basis)

print("Orthogonality:\n", basis.T @ basis)

print("Determinant:", np.linalg.det(basis))

print("Orthonormal:",
      np.allclose(basis.T @ basis, np.eye(3)))


print("Left axis:", left_axis)
print("Anterior axis:", anterior_axis)
print("Superior axis:", superior_axis)

# visualisation

fig, ax = plt.subplots(figsize=(8, 8))

ax.plot(cycle_x, cycle_y, color="gray", alpha=0.4)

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

ax.scatter(0, 0, c="black", marker="+", s=100)

ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_xlabel("Lateral X (mm)")
ax.set_ylabel("AP Y (mm)")
ax.set_title("L4 — Angular Ring Classification")
ax.legend()
ax.grid(alpha=0.3)

plt.show()


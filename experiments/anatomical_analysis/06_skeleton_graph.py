import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.measure import marching_cubes
from scipy.ndimage import distance_transform_edt
import networkx as nx
from itertools import product


class Volume:
    def __init__(self, data, spacing, origin, direction):
        self.data = data
        self.spacing = np.array(spacing)
        self.origin = np.array(origin)
        self.direction = np.array(direction).reshape(3, 3)

    def index_to_physical(self, index):
        index = np.array(index)
        point = self.origin + self.direction @ (index * self.spacing)
        return point
        # physical point = origin + D @ (index * spacing)



    def physical_to_index(self, point):
        point = np.array(point)
        inverse_direction = np.linalg.inv(self.direction)
        index = (inverse_direction @ (point - self.origin)) / self.spacing

        return index


def read_mask(path):
    image = sitk.ReadImage(path)
    image = sitk.DICOMOrient(image, "LPS")
    
    array = sitk.GetArrayFromImage(image)
    
    volume = Volume(
        array, 
        image.GetSpacing(), 
        image.GetOrigin(), 
        image.GetDirection()
        )
    return volume

def extract_vertebra(volume, label, padding=5):
    binary_mask = volume.data == label
    if not np.any(binary_mask):
        raise ValueError(f"Label {label} not found in segmentation")
    
    z, y, x = np.nonzero(binary_mask)

    z_min = z.min()
    z_max = z.max()
    y_min = y.min()
    y_max = y.max()
    x_min = x.min()
    x_max = x.max()

    z_start = max(0, z_min - padding)
    z_stop = min(binary_mask.shape[0], z_max + padding + 1)
    y_start = max(0, y_min - padding)
    y_stop = min(binary_mask.shape[1], y_max + padding + 1)
    x_start = max(0, x_min - padding)
    x_stop = min(binary_mask.shape[2], x_max + padding + 1)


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



mask = read_mask(
    "data/dataset-verse19validation/derivatives/sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )

vertebra = extract_vertebra(mask, 23)



z_size, y_size, x_size = vertebra.data.shape

skeleton = skeletonize(
    vertebra.data,
    method="lee"
)

distance_map = distance_transform_edt(
    vertebra.data,
    sampling=vertebra.spacing[::-1]
)

skeleton_distances = distance_map[skeleton]

G = nx.Graph()
coordinates = np.argwhere(skeleton)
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

print(coordinates.shape)
print(coordinates[:5])

vertices, faces, normals, values = marching_cubes(
    vertebra.data.astype(np.float32),
    level=0.5,
    step_size=2
)

z, y, x = np.nonzero(skeleton)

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

# Skeleton
scatter = ax.scatter(
    x, y, z,
    s=8,
    c=skeleton_distances,
    cmap="turbo",
    vmin=0,
    vmax=distance_map.max(),
    depthshade=False
)

fig.colorbar(
    scatter,
    ax=ax,
    label="Distance to background (mm)",
    shrink=0.6
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_xlim(0, x_size)
ax.set_ylim(0, y_size)
ax.set_zlim(0, z_size)

ax.set_box_aspect((x_size, y_size, z_size))
ax.set_title("L4 — Surface and Skeleton")

# plt.show()

print("Original voxels:", np.count_nonzero(vertebra.data))
print("Skeleton voxels:", np.count_nonzero(skeleton))
print("Skeleton shape:", skeleton.shape)
body_core = distance_map >= 7.0

print("Skeleton voxels:", np.count_nonzero(skeleton))
print("Skeleton min EDT:", skeleton_distances.min())
print("Skeleton max EDT:", skeleton_distances.max())
print("Skeleton inside body core:",
      np.count_nonzero(skeleton & body_core))

print("Vertices:", len(vertices))
print("Triangles:", len(faces))
print("Backend:", plt.get_backend())

print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())
print("First nodes:", list(G.nodes(data=True))[:5])

print("\n--- Graph Analysis ---")

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

components = nx.number_connected_components(G)

endpoints = [
    node for node, degree in G.degree()
    if degree == 1
]

branch_points = [
    node for node, degree in G.degree()
    if degree > 2
]

cycle_rank = (
    G.number_of_edges()
    - G.number_of_nodes()
    + components
)

print("Connected components:", components)
print("Endpoints:", len(endpoints))
print("Branch points:", len(branch_points))
print("Independent cycles:", cycle_rank)

cycles = nx.cycle_basis(G)

cycle_lengths = [len(cycle) for cycle in cycles]

print("\n--- Cycle Analysis ---")
print("Number of cycles:", len(cycles))
print("Shortest cycle:", min(cycle_lengths))
print("Longest cycle:", max(cycle_lengths))
print("Cycle lengths:", sorted(cycle_lengths))

fig, ax = plt.subplots(figsize=(10, 4))

ax.hist(
    cycle_lengths,
    bins=range(3, max(cycle_lengths) + 2),
    edgecolor="black"
)

ax.set_xlabel("Cycle length (nodes)")
ax.set_ylabel("Count")
ax.set_title("L4 — Cycle length distribution")

plt.tight_layout()
plt.show()

main_cycle = max(cycles, key=len)

main_cycle_coordinates = np.array(main_cycle)

print("Main cycle nodes:", len(main_cycle))
print("Main cycle shape:", main_cycle_coordinates.shape)


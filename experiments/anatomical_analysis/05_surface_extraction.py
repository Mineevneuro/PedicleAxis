import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.measure import marching_cubes
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import binary_erosion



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

eroded_mask = binary_erosion(vertebra.data)

surface_mask = vertebra.data & ~eroded_mask

z_size, y_size, x_size = vertebra.data.shape

z, y, x = np.nonzero(surface_mask)

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    x, y, z,
    s=2,
    c="gray",
    alpha=0.3,
    depthshade=False
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_box_aspect((
    vertebra.data.shape[2],
    vertebra.data.shape[1],
    vertebra.data.shape[0]
))

ax.set_title("L4 — Surface Voxels")

plt.show()

print("Total voxels:", np.count_nonzero(vertebra.data))
print("Interior voxels:", np.count_nonzero(eroded_mask))
print("Surface voxels:", np.count_nonzero(surface_mask))
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt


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

distance_map = distance_transform_edt(
    vertebra.data,
    sampling=vertebra.spacing[::-1]
)

body_core = distance_map >= 7.0
print("Body core voxels: ", np.count_nonzero(body_core))

z_size, y_size, x_size = vertebra.data.shape

max_index = np.unravel_index(
    np.argmax(distance_map),
    distance_map.shape
)

print("Maximum EDT index (ZYX):", max_index)

z_center, y_center, x_center = max_index
# z_center = z_size // 2
# y_center = y_size // 2
# x_center = x_size // 2

axial_edt = body_core[z_center, :, :]
sagittal_edt = body_core[:, :, x_center]
coronal_edt = body_core[:, y_center, :]

fig, axes = plt.subplots(1, 3, figsize=(12,4))

for name, plane, ax in zip(
    ("Axial", "Sagittal", "Coronal"),
    (axial_edt, sagittal_edt, coronal_edt),
    axes
):
    im = ax.imshow(
        plane,
        cmap="inferno",
        vmin=0,
        vmax=1,
        origin="upper" if name == "Axial" else "lower",
        interpolation="nearest"
    )
    ax.set_title(name)
    fig.colorbar(im, ax=ax, label="mm")

plt.tight_layout()
plt.show()

print("EDT shape:", distance_map.shape)
print("EDT dtype:", distance_map.dtype)
print("EDT min:", distance_map.min())
print("EDT max:", distance_map.max())


# axial = vertebra.data[z_center, :, :]
# sagittal = vertebra.data[:, :, x_center]
# coronal = vertebra.data[:, y_center, :]

# print(axial.shape, axial.ndim)
# print(sagittal.shape, sagittal.ndim)
# print(coronal.shape, coronal.ndim)

# fig, axes = plt.subplots(1, 3, figsize=(12, 4))
# for name, plane, ax in zip(
#     ("Axial", "Sagittal", "Coronal"), 
#     (axial, sagittal, coronal),
#     axes
#     ):
#     ax.imshow(
#         plane, cmap="gray",
#         origin="upper" if name == "Axial" else "lower",
#         interpolation="nearest"
#     )
#     ax.set_title(name)

# plt.tight_layout()
# plt.show()
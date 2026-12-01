import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt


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

    roi_origin = mask.index_to_physical(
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




# roi_volume = Volume(l4_roi, mask.spacing, roi_origin, mask.direction)

# print(roi_volume.data.shape)
# print(roi_volume.origin)
# print(roi_volume.spacing)
# print(roi_volume.direction)

# print(l4_roi.shape)
# print(np.unique(l4_roi))
# print(np.count_nonzero(l4_roi))
# print("ROI start:", z_start, y_start, x_start)
# print("ROI stop:", z_stop, y_stop, x_stop)

# point = image.TransformIndexToPhysicalPoint(
#    (int(x_start), int(y_start), int(z_start))
# )

# print("Original origin: ", image.GetOrigin())
# print("ROI original: ", point)

# print(mask.data.shape)
# print(mask.data.dtype)
# print(mask.spacing)
# print(mask.origin)
# print(mask.direction)


# test_volume = Volume(
#     np.zeros((10, 10, 10)),
#     (0.5, 0.5, 2.0),
#     (10.0, 20.0, 30.0),
#     (
#         0, -1, 0,
#         1,  0, 0,
#         0,  0, 1
#     )
# )

# index = (4, 6, 8)

# point = test_volume.index_to_physical(index)
# restored_index = test_volume.physical_to_index(point)

# print(point)
# print(restored_index)

# for label in range(20, 25):
#     vertebra = extract_vertebra(mask, label)

#     print("Label:", label)
#     print("Shape:", vertebra.data.shape)
#     print("Origin:", vertebra.origin)
#     print("Voxels:", np.count_nonzero(vertebra.data))
#     print()
vertebra = extract_vertebra(mask, 23)

original_point = mask.index_to_physical((59, 41, 50))
roi_point = vertebra.index_to_physical((10, 10, 10))

print(original_point)
print(roi_point)

print(np.allclose(original_point, roi_point))
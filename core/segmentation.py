import SimpleITK as sitk
import numpy as np
from .volume import Volume


# Read mask function

def read_mask(path):
    image = sitk.ReadImage(path)
    image = sitk.DICOMOrient(image, "LPS")

    return Volume(
        sitk.GetArrayFromImage(image),
        image.GetSpacing(),
        image.GetOrigin(),
        image.GetDirection()
    )


# Extractiion vertebra from the volume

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

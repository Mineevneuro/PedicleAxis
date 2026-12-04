import numpy as np


# Define Volume class

class Volume:
    def __init__(self, data, spacing, origin, direction):
        self.data = data
        self.spacing = np.array(spacing)
        self.origin = np.array(origin)
        self.direction = np.array(direction).reshape(3, 3)


    # Translate from voxels to mm


    def index_to_physical(self, index):
        index = np.array(index)

        return self.origin + self.direction @ (
            index * self.spacing
        )


    # Translate from mm to voxels


    def physical_to_index(self, point):
        point = np.array(point)
        inverse_direction = np.linalg.inv(self.direction)

        return (
            inverse_direction @ (point - self.origin)
        ) / self.spacing


    def zyx_to_physical(self, index_zyx):
        z, y, x = index_zyx

        return self.index_to_physical((x, y, z))


    def physical_to_zyx(self, point):
        x, y, z = self.physical_to_index(point)

        return np.array([z, y, x])


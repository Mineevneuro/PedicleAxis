import numpy as np


class AnatomicalFrame:
    def __init__(
        self,
        origin,
        left_axis,
        anterior_axis,
        superior_axis
    ):
        self.origin = np.asarray(origin, dtype=float)

        self.left_axis = np.asarray(left_axis, dtype=float)
        self.anterior_axis = np.asarray(anterior_axis, dtype=float)
        self.superior_axis = np.asarray(superior_axis, dtype=float)

        self.basis = np.column_stack([
            self.left_axis,
            -self.anterior_axis,
            self.superior_axis
        ])

        if not np.allclose(
            self.basis.T @ self.basis,
            np.eye(3)
        ):
            raise ValueError("Basis is not orthonormal")

        if not np.isclose(np.linalg.det(self.basis), 1.0):
            raise ValueError("Basis is not right-handed")


    # transform mm to local system

    def physical_to_local(self, points):
        points = np.asarray(points, dtype=float)

        return (points - self.origin) @ self.basis


    # transform from the local system to mm

    def local_to_physical(self, points):
        points = np.asarray(points, dtype=float)

        return points @ self.basis.T + self.origin


    @classmethod
    def from_landmarks(cls, cycle_physical, body_point):
        cycle_physical = np.asarray(cycle_physical, dtype=float)
        body_point = np.asarray(body_point, dtype=float)

        # Ring Center
        origin = cycle_physical.mean(axis=0)
        relative_coordinates = cycle_physical - origin

        #Best-fit plane
        U, S, Vt = np.linalg.svd(
            relative_coordinates,
            full_matrices=False
        )

        superior_axis = Vt[2].copy()
        if superior_axis[2] < 0:
            superior_axis = -superior_axis

        # Anterior direction
        body_vector = body_point - origin

        anterior_axis = (
            body_vector
            - np.dot(body_vector, superior_axis) * superior_axis
        )

        anterior_norm = np.linalg.norm(anterior_axis)

        if anterior_norm < 1e-6:
            raise ValueError("Cannot determine anterior direction")

        anterior_axis /= anterior_norm

        # Left direction
        left_axis = np.cross(
            superior_axis,
            anterior_axis
        )

        left_axis /= np.linalg.norm(left_axis)

        return cls(
            origin=origin,
            left_axis=left_axis,
            anterior_axis=anterior_axis,
            superior_axis=superior_axis
        )


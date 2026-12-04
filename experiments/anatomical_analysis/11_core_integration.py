import numpy as np
import networkx as nx

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
from core.anatomical_frame import AnatomicalFrame
from core.anatomical_frame import AnatomicalFrame




mask = read_mask(
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
)

vertebra = extract_vertebra(mask, 23)

analysis = VertebraAnalysis(vertebra)

analysis.compute_edt()
analysis.compute_skeleton()
analysis.build_graph()
analysis.extract_main_cycle()
analysis.extract_body_core()

frame = AnatomicalFrame(
    origin=[10, 20, 30],
    left_axis=[1, 0, 0],
    anterior_axis=[0, -1, 0],
    superior_axis=[0, 0, 1]
)

physical_point = np.array([15, 25, 35])

local_point = frame.physical_to_local(physical_point)

restored_point = frame.local_to_physical(local_point)

# print("ROI shape:", analysis.volume.data.shape)
# print("Original voxels:", np.count_nonzero(analysis.volume.data))
# print("EDT max:", analysis.distance_map.max())
# print("Skeleton voxels:", np.count_nonzero(analysis.skeleton))
# print("Coordinates shape:", analysis.coordinates.shape)
# print("\n--- Graph Analysis ---")
# print("Graph nodes:", analysis.graph.number_of_nodes())
# print("Graph edges:", analysis.graph.number_of_edges())
# print("Components:", nx.number_connected_components(analysis.graph))
# print("Independent cycles:", len(analysis.cycles))
# print("Main cycle nodes:", len(analysis.main_cycle))
# print("Physical cycle shape:", analysis.cycle_physical.shape)
# print("\n--- Body Analysis ---")

# print("Body core voxels:",
#       np.count_nonzero(analysis.body_core))

# print("Body index:", analysis.body_index)

# print("Body point LPS:", analysis.body_point)

# print("Body anchor EDT:",
#       analysis.distance_map[analysis.body_index])

# print("Skeleton inside body core:",
#       np.count_nonzero(
#           analysis.skeleton & analysis.body_core
#       ))

# print("\n--- Anatomical Frame Test ---")
# print("Physical point:", physical_point)
# print("Local point:", local_point)
# print("Restored point:", restored_point)

# print("Round-trip OK:",
#       np.allclose(physical_point, restored_point))

# print("Determinant:", np.linalg.det(frame.basis))


frame = AnatomicalFrame.from_landmarks(
    analysis.cycle_physical,
    analysis.body_point
)

local_coordinates = frame.physical_to_local(
    analysis.cycle_physical
)

restored_coordinates = frame.local_to_physical(
    local_coordinates
)

print("\n--- Anatomical Frame ---")

print("Frame origin:", frame.origin)
print("Left axis:", frame.left_axis)
print("Anterior axis:", frame.anterior_axis)
print("Superior axis:", frame.superior_axis)

print("Basis:\n", frame.basis)

print("Determinant:", np.linalg.det(frame.basis))

print("Orthonormal:", np.allclose(
    frame.basis.T @ frame.basis,
    np.eye(3)
))

print("Round-trip OK:", np.allclose(
    analysis.cycle_physical,
    restored_coordinates
))

print("Local coordinates shape:",
      local_coordinates.shape)

print("Mean plane deviation:",
      np.mean(np.abs(local_coordinates[:, 2])))

print("Max plane deviation:",
      np.max(np.abs(local_coordinates[:, 2])))

body_core_coordinates = np.argwhere(
    analysis.body_core
)

body_centroid_index = body_core_coordinates.mean(axis=0)

body_centroid = analysis.volume.index_to_physical(
    body_centroid_index[::-1]
)

print("\n--- Body Landmark Comparison ---")

print("EDT anchor:", analysis.body_point)
print("Body centroid index ZYX:", body_centroid_index)
print("Body centroid LPS:", body_centroid)

print("Distance between landmarks:",
      np.linalg.norm(body_centroid - analysis.body_point))

centroid_frame = AnatomicalFrame.from_landmarks(
    analysis.cycle_physical,
    body_centroid
)

print("EDT anterior axis:", frame.anterior_axis)
print("Centroid anterior axis:", centroid_frame.anterior_axis)

dot = np.dot(
    frame.anterior_axis,
    centroid_frame.anterior_axis
)

angle = np.degrees(
    np.arccos(np.clip(dot, -1.0, 1.0))
)

print("Angular difference:", angle)

print("\n--- Coordinate Debug ---")

print("Spacing:", analysis.volume.spacing)
print("Origin:", analysis.volume.origin)
print("Direction:\n", analysis.volume.direction)

print("Stored body point:", analysis.body_point)

print("Recomputed body point:",
      analysis.volume.index_to_physical(
          analysis.body_index[::-1]
      ))

assert np.allclose(
    analysis.volume.physical_to_zyx(analysis.body_point),
    analysis.body_index,
    rtol=0,
    atol=1e-6
), "Body anchor coordinate mismatch"

print("Body anchor coordinate test: PASSED")
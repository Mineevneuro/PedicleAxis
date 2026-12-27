import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

from core.evaluator import (
    angular_robustness_bound,
    bone_along_axis,
    is_entry_zone_valid,
    make_voxel_clearance_lower_bound,
)
from core.segmentation import extract_vertebra, read_mask

# define the screw
entry_lps = np.array((40.616, 220.526, -192.906))
target_lps = np.array((12.171, 185.222, -201.906))
radius_mm = 2.5
length_mm = 40.0

entry_to_target = target_lps - entry_lps
direction_lps = entry_to_target / np.linalg.norm(entry_to_target)

tip_lps = entry_lps + length_mm * direction_lps

# add vtk
line = vtk.vtkLineSource()
line.SetPoint1(*entry_lps)
line.SetPoint2(*tip_lps)

tube = vtk.vtkTubeFilter()
tube.SetInputConnection(line.GetOutputPort())
tube.SetRadius(radius_mm)
tube.SetNumberOfSides(30)
tube.CappingOn()

screw_mapper = vtk.vtkPolyDataMapper()
screw_mapper.SetInputConnection(tube.GetOutputPort())

screw_actor = vtk.vtkActor()
screw_actor.SetMapper(screw_mapper)
screw_actor.GetProperty().SetColor(1, 0.5, 0)

# vertebra
MASK_PATH = (
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )
L5_LABEL = 24

vertebra = extract_vertebra(read_mask(MASK_PATH), L5_LABEL)
size_z, size_y, size_x = vertebra.data.shape

image = vtk.vtkImageData()
image.SetDimensions(size_x, size_y, size_z)
image.SetSpacing(*vertebra.spacing)
image.SetOrigin(*vertebra.origin)

voxels = vertebra.data.astype(np.uint8).ravel()
image.GetPointData().SetScalars(numpy_to_vtk(voxels, deep=True))

# surface
surface = vtk.vtkFlyingEdges3D()
surface.SetInputData(image)
surface.SetValue(0, 0.5)

bone_mapper = vtk.vtkPolyDataMapper()
bone_mapper.SetInputConnection(surface.GetOutputPort())
bone_mapper.ScalarVisibilityOff()

bone_actor = vtk.vtkActor()
bone_actor.SetMapper(bone_mapper)
bone_actor.GetProperty().SetColor(0.9, 0.88, 0.8)
bone_actor.GetProperty().SetOpacity(0.3)

# window and renderer
renderer = vtk.vtkRenderer()
renderer.AddActor(screw_actor)
renderer.AddActor(bone_actor)

window = vtk.vtkRenderWindow()
window.SetSize(800, 600)
window.AddRenderer(renderer)

interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)
interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

window.Render()
interactor.Start()
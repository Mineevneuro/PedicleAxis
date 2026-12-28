"""3D view of a planned L5 screw and the CT section across it. Research use only."""
import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

from core.optimizer import optimize_screw_direction
from core.segmentation import extract_vertebra, read_mask


# transform image to vtk
def make_vtk_image(volume):
    size_z, size_y, size_x = volume.data.shape

    image = vtk.vtkImageData()
    image.SetDimensions(size_x, size_y, size_z)
    image.SetSpacing(*volume.spacing)
    image.SetOrigin(*volume.origin)

    voxels = volume.data.astype(np.float32).ravel()
    image.GetPointData().SetScalars(numpy_to_vtk(voxels, deep=True))
    return image


def make_screw_actor(entry_lps, direction_lps, radius_mm, length_mm, color):
    """Create a 3D cylinder for  one screw"""
    tip_lps = entry_lps + length_mm * direction_lps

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
    screw_actor.GetProperty().SetColor(*color)

    return screw_actor


def make_outline_actor(radius_mm, color):
    """Create a circle showing the screw on the CT section."""
    screw_outline = vtk.vtkRegularPolygonSource()
    screw_outline.SetNumberOfSides(60)
    screw_outline.SetRadius(radius_mm)
    screw_outline.SetCenter(0, 0, 0.1)
    screw_outline.GeneratePolygonOff()

    screw_outline_mapper = vtk.vtkPolyDataMapper()
    screw_outline_mapper.SetInputConnection(screw_outline.GetOutputPort())
    screw_outline_mapper.ScalarVisibilityOff()

    screw_outline_actor = vtk.vtkActor()
    screw_outline_actor.SetMapper(screw_outline_mapper)
    screw_outline_actor.GetProperty().SetColor(*color)
    screw_outline_actor.GetProperty().SetLineWidth(4)
    
    return screw_outline_actor


# path and L5 label
MASK_PATH = (
    "data/dataset-verse19validation/derivatives/"
    "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )
L5_LABEL = 24
CT_PATH = (
    "data/dataset-verse19validation/rawdata/"
    "sub-verse010/sub-verse010_ct.nii.gz"
)

# --- Screw plan
vertebra = extract_vertebra(read_mask(MASK_PATH), L5_LABEL)

entry_lps = np.array((40.616, 220.526, -192.906))
target_lps = np.array((12.171, 185.222, -201.906))

radius_mm = 2.5
length_mm = 40.0
s0_mm = 8.0

entry_to_target = target_lps - entry_lps
direction_lps = entry_to_target / np.linalg.norm(entry_to_target)

side_lps = np.cross(direction_lps, [0, 0, 1])
side_lps = side_lps / np.linalg.norm(side_lps)

up_lps = np.cross(side_lps, direction_lps)
up_lps = up_lps / np.linalg.norm(up_lps)

# Move the whole screw up, keeping its direction
lift_mm = 0.0
entry_lps = entry_lps + lift_mm * up_lps

depth_mm = 9.0
center_lps = entry_lps + depth_mm * direction_lps

# --- Screw (3D)
screw_actor = make_screw_actor(entry_lps, direction_lps, radius_mm, length_mm, (1, 0.5, 0))

best_direction_lps, best_result = optimize_screw_direction(
    vertebra, entry_lps, direction_lps, radius_mm, length_mm, s0_mm,
    max_tilt_deg=10, max_convergence_deg=45,
)

# --- Bone (3D)
image = make_vtk_image(vertebra)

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

# --- CT section
ct_image = make_vtk_image(read_mask(CT_PATH))

# Section axes in LPS: right, up, towards the viewer, centre
frame = vtk.vtkMatrix4x4()
for row in range(3):
    frame.SetElement(row, 0, side_lps[row])
    frame.SetElement(row, 1, up_lps[row])
    frame.SetElement(row, 2, -direction_lps[row])
    frame.SetElement(row, 3, center_lps[row])

reslice = vtk.vtkImageReslice()
reslice.SetInputData(ct_image)
reslice.SetResliceAxes(frame)
reslice.SetOutputDimensionality(2)
reslice.SetInterpolationModeToLinear()
reslice.SetOutputSpacing(0.25, 0.25, 1)
reslice.SetOutputOrigin(-20, -20, 0)
reslice.SetOutputExtent(0, 160, 0, 160, 0, 0)

section_mapper = vtk.vtkImageSliceMapper()
section_mapper.SetInputConnection(reslice.GetOutputPort())

section = vtk.vtkImageSlice()
section.SetMapper(section_mapper)
section.GetProperty().SetColorWindow(1100)
section.GetProperty().SetColorLevel(350)

# --- Screw outline on the section
screw_outline_actor = make_outline_actor(radius_mm, (1, 0.5, 0))

# --- Scenes: left 3D, right section
renderer_3d = vtk.vtkRenderer()
renderer_3d.SetViewport(0, 0.15, 0.5, 1)
renderer_3d.AddActor(screw_actor)
renderer_3d.AddActor(bone_actor)

section_renderer = vtk.vtkRenderer()
section_renderer.SetViewport(0.5, 0.15, 1, 1)
section_renderer.SetBackground(0.15, 0.15, 0.2)
section_renderer.AddViewProp(section)
section_renderer.AddActor(screw_outline_actor)
section_renderer.GetActiveCamera().ParallelProjectionOn()
section_renderer.ResetCamera()
section_renderer.GetActiveCamera().SetParallelScale(20)

# --- optimized screw
if best_result is None:
    print("No certified direction found")
else:
    best_screw_actor = make_screw_actor(entry_lps, best_direction_lps, radius_mm, length_mm, (0.2,  0.8, 0.3))
    renderer_3d.AddActor(best_screw_actor)
    # Shift of the optimized screw per 1mm of depth
    forward = np.dot(best_direction_lps, direction_lps)
    side_per_mm = np.dot(best_direction_lps, side_lps) / forward
    up_per_mm = np.dot(best_direction_lps, up_lps) / forward

    best_outline_actor = make_outline_actor(radius_mm, (0.2, 0.8, 0.3))
    best_outline_actor.SetPosition(side_per_mm * depth_mm, up_per_mm * depth_mm, 0)
    section_renderer.AddActor(best_outline_actor)

slider_renderer = vtk.vtkRenderer()
slider_renderer.SetViewport(0, 0, 1, 0.15)

# --- Window
window = vtk.vtkRenderWindow()
window.SetSize(2200, 1100)
window.AddRenderer(renderer_3d)
window.AddRenderer(section_renderer)
window.AddRenderer(slider_renderer)

interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)
interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

# --- Depth slider
slider_shape = vtk.vtkSliderRepresentation2D()
slider_shape.SetMinimumValue(0)
slider_shape.SetMaximumValue(length_mm)
slider_shape.SetValue(depth_mm)
slider_shape.SetTitleText("Depth, mm")

# Left and right ends, as fractions of the window
slider_shape.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
slider_shape.GetPoint1Coordinate().SetValue(0.2, 0.07)
slider_shape.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
slider_shape.GetPoint2Coordinate().SetValue(0.8, 0.07)

# Sizes
slider_shape.SetSliderLength(0.015)
slider_shape.SetSliderWidth(0.3)
slider_shape.SetTubeWidth(0.06)
slider_shape.SetEndCapWidth(0.3)
slider_shape.SetLabelHeight(0.2)
slider_shape.SetTitleHeight(0.2)

slider = vtk.vtkSliderWidget()
slider.SetInteractor(interactor)
slider.SetRepresentation(slider_shape)
slider.SetCurrentRenderer(slider_renderer)
slider.EnabledOn()

def show_depth(widget, event):
    """Move the CT section to the depth chosen on the slider."""

    new_depth_mm = slider_shape.GetValue()
    new_center_lps = entry_lps + new_depth_mm * direction_lps
    for row in range(3):
        frame.SetElement(row, 3, new_center_lps[row])

    if best_result is not None:
        best_outline_actor.SetPosition(side_per_mm * new_depth_mm, up_per_mm * new_depth_mm, 0)
    window.Render()

slider.AddObserver("InteractionEvent", show_depth)

window.Render()
interactor.Start()
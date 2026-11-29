import matplotlib.pyplot as plt
import numpy as np
from PySide6 import QtCore, QtWidgets
import SimpleITK as sitk
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

image = sitk.ReadImage("data/sub-verse010_ct.nii.gz")

image = sitk.DICOMOrient(image, "LPS")

array = sitk.GetArrayFromImage(image)

volume = vtk.vtkImageData()
volume.SetDimensions(image.GetSize())
volume.SetSpacing(image.GetSpacing())
volume.SetOrigin(image.GetOrigin())
volume.SetDirectionMatrix(image.GetDirection())

vtk_array = numpy_to_vtk(array.ravel(order="C"), deep=True)

volume.GetPointData().SetScalars(vtk_array)

viewer = vtk.vtkImageViewer2()
viewer.SetInputData(volume)

viewer.SetSliceOrientationToXY()
viewer.SetColorWindow(2000)
viewer.SetColorLevel(500)

viewer.SetSlice(volume.GetDimensions()[2] // 2)
viewer.SetSize(800, 800)

interactor = vtk.vtkRenderWindowInteractor()
viewer.SetupInteractor(interactor)
interactor.Initialize()

viewer.SetSlice(viewer.GetSlice() + 10)
viewer.Render()

camera = viewer.GetRenderer().GetActiveCamera()

position = camera.GetPosition()
focal = camera.GetFocalPoint()

camera.SetPosition(
    position[0],
    position[1],
    2 * focal[2] - position[2]
)

camera.SetViewUp(0, -1, 0)

viewer.GetRenderer().ResetCameraClippingRange()
viewer.Render()

style = viewer.GetInteractorStyle()

def scroll_forward(obj, event):
    current_slice = viewer.GetSlice()

    if current_slice < viewer.GetSliceMax():
        viewer.SetSlice(current_slice + 1)
        viewer.Render()

style.AddObserver(
    "MouseWheelForwardEvent",
    scroll_forward
)

def scroll_backward(obj, event):
    current_slice = viewer.GetSlice()

    if current_slice > viewer.GetSliceMin():
        viewer.SetSlice(current_slice - 1)
        viewer.Render()

style.AddObserver(
    "MouseWheelBackwardEvent",
    scroll_backward
)
interactor.Start()

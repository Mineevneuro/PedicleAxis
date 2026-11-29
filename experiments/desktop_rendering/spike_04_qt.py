
import sys
import SimpleITK as sitk
import vtk
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk



class MyWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()

        # Qt interface
        self.setWindowTitle("PedicleAxis")
        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.main_layout.addWidget(self.vtk_widget)

        self.render_window = self.vtk_widget.GetRenderWindow()
        self.viewer = vtk.vtkImageViewer2()
        self.viewer.SetRenderWindow(self.render_window)
        self.interactor = self.render_window.GetInteractor()
        self.viewer.SetupInteractor(self.interactor)

        style = self.viewer.GetInteractorStyle()

        style.AddObserver(
            "MouseWheelForwardEvent",
            self.scroll_forward
        )

        style.AddObserver(
            "MouseWheelBackwardEvent",
            self.scroll_backward
        )


    def load_ct(self, path):
        image = sitk.ReadImage(path)
        image = sitk.DICOMOrient(image, "LPS")
        array = sitk.GetArrayFromImage(image)
        volume = vtk.vtkImageData()
        volume.SetDimensions(image.GetSize())
        volume.SetSpacing(image.GetSpacing())
        volume.SetOrigin(image.GetOrigin())
        volume.SetDirectionMatrix(image.GetDirection())
        vtk_array = numpy_to_vtk(array.ravel(order="C"), deep=True)
        volume.GetPointData().SetScalars(vtk_array)
        self.viewer.SetInputData(volume)
        self.viewer.SetSliceOrientationToXY()
        self.viewer.SetColorWindow(2000)
        self.viewer.SetColorLevel(500)
        self.viewer.SetSlice(volume.GetDimensions()[2] // 2)


    def setup_camera(self):
        camera = self.viewer.GetRenderer().GetActiveCamera()

        position = camera.GetPosition()
        focal = camera.GetFocalPoint()

        camera.SetPosition(
            position[0],
            position[1],
            2 * focal[2] - position[2]
        )

        camera.SetViewUp(0, -1, 0)

        self.viewer.GetRenderer().ResetCameraClippingRange()
        self.viewer.Render()


    def scroll_forward(self, obj, event):
        current_slice = self.viewer.GetSlice()

        if current_slice < self.viewer.GetSliceMax():
            self.viewer.SetSlice(current_slice + 1)
            self.viewer.Render()


    def scroll_backward(self, obj, event):
        current_slice = self.viewer.GetSlice()

        if current_slice > self.viewer.GetSliceMin():
            self.viewer.SetSlice(current_slice - 1)
            self.viewer.Render()


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    widget = MyWidget()
    widget.load_ct("data/sub-verse010_ct.nii.gz")
    widget.resize(1200, 800)
    widget.show()

    widget.vtk_widget.Initialize()
    widget.viewer.Render()
    widget.setup_camera()


    sys.exit(app.exec())

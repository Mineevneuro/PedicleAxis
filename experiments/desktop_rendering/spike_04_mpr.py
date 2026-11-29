
import sys
import SimpleITK as sitk
import vtk
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk



class CTViewport(QtWidgets.QWidget):
    def __init__(self, orientation):
        super().__init__()

        self.orientation = orientation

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


    def set_volume(self, volume):
        self.viewer.SetInputData(volume)
        self.setup_orientation()
        self.viewer.SetColorWindow(2000)
        self.viewer.SetColorLevel(500)
        min_slice = self.viewer.GetSliceMin()
        max_slice = self.viewer.GetSliceMax()
        self.viewer.SetSlice((max_slice + min_slice) // 2)


    def setup_camera(self):
        camera = self.viewer.GetRenderer().GetActiveCamera()

        x, y, z = camera.GetFocalPoint()
        distance = camera.GetDistance()

        if self.orientation == "axial":
            camera.SetPosition(x, y, z - distance)
            camera.SetViewUp(0, -1, 0)

        elif self.orientation == "sagittal":
            camera.SetPosition(x + distance, y, z)
            camera.SetViewUp(0, 0, 1)

        elif self.orientation == "coronal":
            camera.SetPosition(x, y - distance, z)
            camera.SetViewUp(0, 0, 1)

        else:
            raise ValueError(
                f"Unknown orientation {self.orientation}"
            )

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


    def setup_orientation(self):
        if self.orientation == "axial":
            self.viewer.SetSliceOrientationToXY()
        elif self.orientation == "sagittal":
            self.viewer.SetSliceOrientationToYZ()
        elif self.orientation == "coronal":
            self.viewer.SetSliceOrientationToXZ()
        else:
            raise ValueError(
                f"Unknown orientation: {self.orientation}"
            )


class MainWindow(QtWidgets.QWidget):
    def __init__(self, volume):
        super().__init__()

        self.setWindowTitle("PedicleAxis")
        self.layout = QtWidgets.QGridLayout(self)
        
        self.axial = CTViewport("axial")
        self.axial.set_volume(volume)
        self.layout.addWidget(self.axial, 0, 0)

        self.sagittal = CTViewport("sagittal")
        self.sagittal.set_volume(volume)
        self.layout.addWidget(self.sagittal, 0,1)        

        self.coronal = CTViewport("coronal")
        self.coronal.set_volume(volume)
        self.layout.addWidget(self.coronal, 1,0)   

    def initialize_viewports(self):
        for viewport in (self.axial, self.sagittal, self.coronal):
            viewport.vtk_widget.Initialize()
            viewport.viewer.Render()
            viewport.setup_camera()


def load_ct(path):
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
    return volume


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    volume = load_ct("data/sub-verse010_ct.nii.gz")
    
    window = MainWindow(volume)
    window.resize(1200, 800)
    window.show()
    window.initialize_viewports()


    sys.exit(app.exec())

import time
import sys
import SimpleITK as sitk
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk
from PySide6 import QtCore, QtWidgets


class Worker(QtCore.QObject):
    finished = QtCore.Signal()
    result = QtCore.Signal(object)
    error = QtCore.Signal(str)


    @QtCore.Slot()
    def run(self):
        
        try:
            result = load_ct("data/sub-verse010_ct.nii.gz")
            self.result.emit(result)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        # Qt interface
        self.setWindowTitle("Spike 05 - Threading")
        self.main_layout = QtWidgets.QVBoxLayout(self)

        # start computation button
        self.start_button = QtWidgets.QPushButton("Start computation")
        self.main_layout.addWidget(self.start_button)
        self.start_button.clicked.connect(self.run_computation)

        # test gui button
        self.test_button = QtWidgets.QPushButton("GUI is responsive")
        self.main_layout.addWidget(self.test_button)
        self.test_button.clicked.connect(self.test_responsiveness)

        # widget for text and picture
        self.label = QtWidgets.QLabel("Ready")
        self.main_layout.addWidget(self.label)

        # windows "is busy" when working
        self.is_busy = False



    def run_computation(self):
        self.is_busy = True
        self.label.setText("Computing...")
        self.start_button.setEnabled(False)
        
        self.thread = QtCore.QThread()
        self.worker = Worker()
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)
        self.thread.finished.connect(self.computation_finished)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.worker.error.connect(self.handle_error)
        self.worker.result.connect(self.handle_result)
        
        self.thread.start()


    def test_responsiveness(self):
        print("GUI is responsive")


    @QtCore.Slot(object)
    def handle_result(self, result):
        print(result.GetDimensions())
        print(result.GetSpacing())
        print(result.GetScalarRange())
        self.label.setText("Success")
        

    @QtCore.Slot()
    def computation_finished(self):
        self.start_button.setEnabled(True)
        self.is_busy = False

    
    @QtCore.Slot()
    def handle_error(self, message):
        print(message)
        self.label.setText(f"Error: {message}")

    # Deny closing the window when "is_busy"
    def closeEvent(self, event):
        if self.is_busy == True:
            event.ignore()
        else:
            event.accept()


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

    widget = MainWindow()
    widget.resize(1200, 800)
    widget.show()


    sys.exit(app.exec())

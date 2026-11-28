
import sys
import vtk
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class MyWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()

        # Qt interface
        self.setWindowTitle("PedicleAxis")
        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.main_layout.addWidget(self.vtk_widget)

        # Render window
        self.render_window = self.vtk_widget.GetRenderWindow()

        # Geometry
        cube = vtk.vtkCubeSource()
        cube.SetXLength(10.0)
        cube.SetYLength(10.0)
        cube.SetZLength(10.0)

        # Mapper
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(cube.GetOutputPort())

        # Actor
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.0, 1.0, 0.0)

        # Renderer
        self.renderer = vtk.vtkRenderer()
        self.renderer.AddActor(actor)
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        self.render_window.AddRenderer(self.renderer)
        self.renderer.ResetCamera()


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    widget = MyWidget()
    widget.resize(1200, 800)
    widget.show()

    widget.vtk_widget.Initialize()
    widget.render_window.Render()

    sys.exit(app.exec())

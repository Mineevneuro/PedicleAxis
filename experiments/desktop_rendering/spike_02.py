import vtk

cube = vtk.vtkCubeSource()
cube.SetXLength(10.0)
cube.SetYLength(10.0)
cube.SetZLength(10.0)

mapper = vtk.vtkPolyDataMapper()

mapper.SetInputConnection(cube.GetOutputPort())

actor = vtk.vtkActor()

actor.SetMapper(mapper)
actor.GetProperty().SetColor(0.0, 1.0, 0.0)

renderer = vtk.vtkRenderer()

renderer.AddActor(actor)
renderer.SetBackground(0.1, 0.1, 0.1)
renderer.ResetCamera()

window = vtk.vtkRenderWindow()

window.AddRenderer(renderer)
window.SetSize(1200, 800)

interactor = vtk.vtkRenderWindowInteractor()

interactor.SetRenderWindow(window)
interactor.Initialize()
window.Render()

window.SetWindowName("PedicleAxis - VTK Spike")

interactor.Start()

print(window.GetClassName())
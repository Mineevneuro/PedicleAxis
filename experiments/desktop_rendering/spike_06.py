import sys
import time
import psutil
import SimpleITK as sitk
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

process = psutil.Process()
memory = process.memory_info().rss


process = psutil.Process()
start = time.perf_counter()

def measure_memory(stage):
    memory = process.memory_info().rss
    elapsed = time.perf_counter() - start
    print(
        f"{stage}: "
        f"{memory / 1024**2:.2f} MiB | "
        f"{elapsed:.4f} s"
    )
    


def load_ct(path):
    measure_memory("baseline")
    image = sitk.ReadImage(path)
    measure_memory("readImage")
    image = sitk.DICOMOrient(image, "LPS")
    measure_memory("DICOMOrient")
    array = sitk.GetArrayFromImage(image)
    measure_memory("GetArrayFormImage")
    volume = vtk.vtkImageData()
    measure_memory("vtkImagedata")
    volume.SetDimensions(image.GetSize())
    measure_memory("GetSize")
    volume.SetSpacing(image.GetSpacing())
    measure_memory("GetSPacing")
    volume.SetOrigin(image.GetOrigin())
    measure_memory("GetOrigin")
    volume.SetDirectionMatrix(image.GetDirection())
    measure_memory("GetDirection")
    vtk_array = numpy_to_vtk(array.ravel(order="C"), deep=True)
    measure_memory("numpy_to_vtk")
    volume.GetPointData().SetScalars(vtk_array)
    measure_memory("SetScalars")
   
    return volume
    
volume = load_ct("data/benchmark/series_6.nii.gz")
measure_memory("after return")

print("Dimensions:", volume.GetDimensions())
print("Scalar type:", volume.GetScalarTypeAsString())
print("Bytes per voxel:", volume.GetScalarSize())
print("Voxel count:", volume.GetNumberOfPoints())

print("Scalar range:", volume.GetScalarRange())

measure_memory("After scalar range")

time.sleep(5)

measure_memory("After 5 seconds")
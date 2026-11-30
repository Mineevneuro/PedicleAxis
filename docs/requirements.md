PedicleAxis (Semi-automated CT-based lumbar pedicle screw trajectory planning tool)


Requirements v0.1


1. Problem and Target Users
Problem:
- Spine surgeons often mentally assess pedicle screw trajectories with CT scans. 
- Necessity for preselection of screw size before the operation.
- Necessity to visually assess trajectories for different surgical approaches for better planning.

Target users:
- Spine surgeons.
- Context of use is preoperative planning.

2. Scope
- The lumbar spine, L1–L5.
- Planning for each pedicle separately.
- Two surgical approaches: midline approach and Wiltse approach.
- Degenerative diseases of the spine: disc herniation, spinal canal stenosis, spondylolisthesis.
- Pre-segmented vertebral masks from the VerSe dataset.
- Trajectory planning based on existing segmentation masks.

- Research prototype, not for clinical use.

3. Inputs and Outputs
Inputs							Outputs
CT volume / NIfTI	calculated trajectory
Vertebral segmentation masks - NIfTI  Calculated screw diameter
Selected vertebral level calculated screw length
Selected pedicle side	Minimum geometric clearance
Surgical approach	Trajectory visualization
Geometric safety margin  Planning status

4. Functional Requirements

MUST:
- Load the CT scans.
- Load pre-segmented vertebral masks.
- Validate spatial consistency between CT volumes and segmentation masks.
- Identify individual vertebrae using segmentation labels.
- Extract the selected vertebra from the segmentation mask.
- Indentify the anatomical region of the selected pedicle.
- Visualise CT scans in multiplanar views.
- Allow selection of the vertebral level, side and surgical approach.
- Calculate a geometrically admissible trajectory using defined optimization criteria.
- Calculate the length and diameter of the screw.
- Display the trajectory on the CT scans.
- Display the error message if the algorithm cannot find the valid trajectory.
- The application shall remain responsive during image loading, mask processing, and trajectory computation.
- Long-running computational and I/O operations shall not block the main GUI thread.
- The application shall provide visible feedback during long-running operations.

SHOULD:
- Support DICOM series import.
- Show 3D visualisation with adjustable transparency.
- Allow the user to manually correct the trajectory.
- Suggest the alternative sizes of the screws.
Users should be able to cancel long-running operations where technically feasible.
Previously loaded images should remain accessible during background processing.

COULD:
- Export the results.
- Perform structured local logging.
- The application may support progressive image loading and priority-based data retrieval.


4.1. Trajectory Optimization
- Maximization of the minimum distance between trajectory axis and pedicle margins.
- Taking into account geometric limitations of the chosen surgical approach.
- Calculating the diameter of screws taking into account the safety margin to the cortical wall.
- Calculate the maximum geometrically admissible screw length, accounting for the specified safety margin.


5. Non-functional Requirements
Requirements	Description
Offline operation	autonomous work without internet connection
Reproducibility	The same input data and parameters produce the same result.
Privacy	 Patient data are not transmitted to other services.
Portability	 Primary development and testing platform: macOS ARM64. Cross-platform support is a future objective.


6. Non-goals
Out of scope of this project:
- cervical and thoracic spine, sacrum.
- Tumors, fractures, severe spinal deformities.
- MRI and multimodal image registration.
- Automatic vertebral segmentation from raw CT data.
- Automatic vertebral level identification from unlabeled CT data.
- Intraoperative navigation.
- Surgical guide generation and manufacturing 
- Clinical validation.

7. Success Criteria
- CT volumes and corresponding segmentation masks are successfully loaded.
- Individual lumbar vertebrae can be selected and visualized.
- The algorithm generates a trajectory for the selected pedicle.
- Screw length and diameter are calculated in physical units.
- The trajectory satisfies the defined geometric constraints.
- The algorithm reports when no valid trajectory is found.
- Results can be compared with manually planned trajectories.
- The application remains responsive during computational operations.
- The application operates without an internet connection.


8. Open Questions
Question				Status
Target OS	macOS ARM64 for MVP
Technology stack  	Python, PySide6, VTK, SimpleITK, NumPy
Vertebral segmentation  Pre-segmented VerSe masks.
Pedicle identification method	TBD
Local vertebral coordinate system	TBD
Trajectory optimization method	TBD
Geometry of surgical access window	TBD
Geometric safety margin	TBD
Acceptable grade of spondylolisthesis	TBD
Validation methodology	TBD
Geometry of the surgical access window 	TBD
Safety margin to the cortical bone	TBD
Acceptable grade of spondylolisthesis	TBD
Availability of old manual trajectories for comparison	TBD

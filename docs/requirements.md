PedicleAxis (Semi-automated CT-based lumbar pedicle screw trajectory planning tool)


Requirements v0.2 · MVP scope accepted on 7 December 2026

For the CS50x v0.1 release, [the approved Release Scope](releases/v0.1-scope.md) takes precedence over these general requirements.

MVP target is 24 December 2026. CS50 submission is 31 December 2026.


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
- Degenerative diseases of the spine: disc herniation, spinal canal stenosis, spondylolisthesis.
- Pre-segmented vertebral masks from the VerSe dataset.
- Trajectory planning based on existing segmentation masks.

- Research prototype, not for clinical use.

3. Inputs and Outputs
| Inputs | Outputs |
|---|---|
| CT volume and vertebral mask (NIfTI), level and side | Selected trajectory or explicit planning status |
| User-specified radius and length in mm, fixed per search | Conservative intraosseous angular bound, evaluated interval, limiting depth and minimum clearance |
| Entry and pedicle constraints, with manual E/P/B as a fallback | Separate entry-zone status, MPR overlay and 3D mesh visualization |

4. Functional Requirements

MUST:
- Load the CT scans.
- Load pre-segmented vertebral masks.
- Validate spatial consistency between CT volumes and segmentation masks.
- Identify individual vertebrae using segmentation labels.
- Extract the selected vertebra from the segmentation mask.
- Support manual E/P/B when anatomical landmarks are unavailable or need correction.
- Visualise CT scans in multiplanar views.
- Allow selection of the vertebral level and pedicle side.
- Calculate a geometrically admissible trajectory using defined optimization criteria.
- Accept radius and length from the user and keep them fixed within the search.
- Display the trajectory on the CT scans and on a mesh derived from the selected voxel mask.
- Display the error message if the algorithm cannot find the valid trajectory.
- The application shall remain responsive during image loading, mask processing, and trajectory computation.
- Long-running computational and I/O operations shall not block the main GUI thread.
- The application shall provide visible feedback during long-running operations.

SHOULD:
- Support DICOM series import.
- Allow adjustment of 3D mesh transparency.
- Allow the user to manually correct the trajectory.
Users should be able to cancel long-running operations where technically feasible.
Previously loaded images should remain accessible during background processing.

COULD:
- Export the results.
- Perform structured local logging.
- The application may support progressive image loading and priority-based data retrieval.


4.1. Trajectory Optimization
- Rank eligible candidates by the conservative angular robustness bound. Report minimum clearance as an additional metric and label the distance model used.
- Use the voxel mask as the canonical geometry. The derived mesh shares its LPS coordinates in millimeters and is required for visualization. Mesh-based evaluation is optional.
- Report entry-zone status and the intraosseous certificate separately. Report insufficient evidence for a certificate separately from a demonstrated cortical breach.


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
- Formal models and constraints for Midline and Wiltse approaches are deferred until after MVP.

7. Success Criteria
- CT volumes and corresponding segmentation masks are successfully loaded.
- Individual lumbar vertebrae can be selected and visualized.
- The algorithm generates a trajectory for the selected pedicle.
- The displayed trajectory uses the requested radius and length in physical units.
- The trajectory satisfies the implemented geometric constraints. Results state the certified interval and entry-zone status separately.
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
Geometry of surgical access window	Post-MVP
Geometric safety margin	TBD
Acceptable grade of spondylolisthesis	TBD
Validation methodology	TBD
Safety margin to the cortical bone	TBD
Acceptable grade of spondylolisthesis	TBD
Availability of old manual trajectories for comparison	TBD

PedicleAxis (Semi-automated CT-based lumbar pedicle screw trajectory planning tool)


Requirements v0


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
- Research prototype, not for clinical use.

3. Inputs and Outputs
Inputs							Outputs
CT — DICOM / NIfTI	calculated trajectory
reference vertebral level 	Labeled vertebrae
Selected vertebra	calculated diameter of the screw
The left or right pedicle	Calculated length of the screw
Surgical approach	Minimal cortical clearance

4. Functional Requirements

MUST:
• Load the CT scans.
• Visualise CT scans in multiplanar views.
• Segment and separate the vertebrae.
• Require the surgeon to manually choose reference vertebral level.
• Label vertebrae levels based on the reference vertebral level.
• Selection of the vertebra, side and surgical approach,
• Calculate an optimal trajectory.
• Calculate the length and diameter of the screw.
• Display the trajectory on the CT scans.
• Display the error message if the algorithm doesn't find the valid trajectory.

SHOULD:
• Show 3D visualisation with adjustable transparency.
• Allow the user to manually correct the trajectory.
• Suggest the alternative sizes of the screws.

COULD:
• Export the results.
• Perform structured local logging.


4.1. Trajectory Optimization
- Maximization of the minimum distance between trajectory axis and pedicle margins.
- Taking into account geometric limitations of the chosen surgical approach.
- Calculating the diameter of screws taking into account the safety margin to the cortical wall.
- Maximum length — from the entry point to the internal cortical bone of the anterior wall of vertebral body


5. Non-functional Requirements
Requirements	Description
Offline operation	autonomous work without internet connection
Reproducibility	The same input data and parameters produce the same result.
Privacy	 Patient data are not transmitted to other services.
Portability	 Target platforms are not determined yet. 


6. Non-goals
Out of scope of this project:
- cervical and thoracic spine, sacrum.
- Tumors, fractures, severe spinal deformities.
- MRI and multimodal image registration.
- Intraoperative navigation.
- Generation of the surgical guides.
- Clinical validation.

7. Success Criteria
- CT is successfully loaded and displayed.
- Vertebrae are separated and labeled with user assistance.
- Trajectory is calculated for the selected pedicles.
- Length and diameter of the screws are calculated.
- Trajectory satisfies the given geometric limitations.
- The results can be visually compared with the manual markings.
- The app works without the internet.


8. Open Questions
Question				Status
Target OS	TBD
Geometry of the surgical access window 	TBD
Safety margin to the cortical bone	TBD
separation method of adjacent vertebrae	TBD
Acceptable grade of spondylolisthesis	TBD
Availability of old manual trajectories for comparison	TBD
Technology stack selection  	TBD
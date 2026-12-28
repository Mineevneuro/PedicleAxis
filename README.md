# PedicleAxis

![CT section across an L5 pedicle screw](docs/figures/l5_ct_section.jpg)

CT-based evaluation and local optimization of lumbar pedicle screw trajectories.
Research prototype and CS50x final project.

**Research use only. Not intended for clinical use.**

## What it does

You choose an entry point, a direction and a screw size. PedicleAxis measures
the distance from the screw axis to the bone surface and estimates how much
angular error the trajectory can tolerate. It also shows the weakest point
along the screw.

It can then search for a more tolerant direction from the same entry point. You set
the maximum convergence angle, because the bone model knows nothing about muscle
or surgical access.

## Status

Working:
- evaluation of a single trajectory on a segmented vertebra
- entry zone check
- search for a more tolerant direction with a convergence limit
- 3D view of both screws and the CT section across the planned one
- automated tests for the core calculation

Not implemented yet:
- check that the CT and the mask match
- desktop application

## Example

L5, VerSe'19, sub-verse010, 5.0 x 40 mm screw, planned by hand in 3D Slicer:

```
Entry zone valid: True
Status: not_certified
Limiting depth, mm: 9.0
Minimum margin, mm: -0.63
Angular tolerance: not guaranteed for this mask
```

`not_certified` does not mean that the screw breaches the bone. It means that
safety cannot be guaranteed from a mask with 1 mm voxels.

Search from the same entry point, up to 10° of tilt in each direction and 45° of convergence:

```
Best angular tolerance, deg: 2.00
Tilt from the plan, deg: 6.70
```

## How it works

1. Compute the distance to the background for every voxel of the mask.
2. Sample points along the screw axis.
3. Subtract the screw radius and the voxel and sampling errors.
4. Convert the remaining margin into an angle and report the smallest one.
5. Repeat for a grid of tilted directions and keep the most tolerant one.

The geometry is not new. The derivation is in
[Mathematical Foundations](docs/mathematical_foundations.md) (working draft, in Russian).

## Run

```bash
git clone https://github.com/Mineevneuro/PedicleAxis.git
cd PedicleAxis
pip install -r requirements.txt
python -m pytest tests
```

For the L5 example, download the
[VerSe'19 validation set](https://github.com/anjany/verse), unpack it into
`data/`, then run:

```bash
python -m experiments.l5_screw_demo
python -m experiments.l5_vtk_view
```

## Limitations

- The result depends on the quality of the segmentation mask.
- Only angular error is covered. An error in the entry point is not.
- The entry zone check follows the screw axis only, not the full screw width.
- Convergence is measured relative to the scanner axes, not the vertebra.
- In-out-in trajectories are not supported.
- Tested on synthetic shapes and one vertebra. No clinical validation.

## Use of AI

I used AI for explanations, code review, some of the tests, most of the
plotting code, and documentation drafts. I wrote the core calculation with AI review.

## Data

CT data: [VerSe'19](https://github.com/anjany/verse), Sekuboyina et al., 2021,
CC BY-SA 4.0. Figures based on this data are shared under the same license.

© 2026 Vladimir Mineev. All rights reserved for the source code.

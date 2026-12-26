# PedicleAxis

![CT section across an L5 pedicle screw](docs/figures/l5_ct_section.jpg)

CT-based evaluation of lumbar pedicle screw trajectories.
Research prototype and CS50x final project.

**Research use only. Not intended for clinical use.**

## What it does

You choose an entry point, a direction and a screw size. PedicleAxis measures
the distance from the screw axis to the bone surface and estimates how much
angular error the trajectory can tolerate. It also shows the weakest point
along the screw.

## Status

Working:
- evaluation of a single trajectory on a segmented vertebra
- entry zone check
- CT section view along the screw
- automated tests for the core calculation

Not implemented yet:
- search for a better direction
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

## How it works

1. Compute the distance to the background for every voxel of the mask.
2. Sample points along the screw axis.
3. Subtract the screw radius and the voxel and sampling errors.
4. Convert the remaining margin into an angle and report the smallest one.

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
```

## Limitations

- The result depends on the quality of the segmentation mask.
- Only angular error is covered. An error in the entry point is not.
- In-out-in trajectories are not supported.
- Tested on synthetic shapes and one vertebra. No clinical validation.

## Use of AI

I used AI for explanations, code review, some of the tests, most of the
plotting code and documentation drafts. I wrote the core calculation with AI review.

## Data

CT data: [VerSe'19](https://github.com/anjany/verse), Sekuboyina et al., 2021,
CC BY-SA 4.0. Figures based on this data are shared under the same license.

© 2026 Vladimir Mineev. All rights reserved for the source code.

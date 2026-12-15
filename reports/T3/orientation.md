# T3 paper orientation

`detect_orientation(cell_images, words, neighbors, reader.read)` evaluates
four counterclockwise corrections on rectified crops. It rotates the
layout and the pixels within each cell, then reads every corrected glyph.
It maps the candidates back to their input indexes before running the
eight-direction exact search. A quarter turn maps each
straight-line direction to another allowed direction, so the search can
use the original neighbor map and return paths in the input coordinates.

Each different word found contributes one point. If one correction has
the largest positive count, that correction wins. A tie or four zero
counts produce an unresolved result and retain all four trials for review.
This keeps repeated matches for one word from increasing its influence.
The winning correction is reported in counterclockwise degrees. For
example, a grid received at 90° counterclockwise needs a 270° correction.

## Development evaluation

| Sheet | Simulated input rotations | Correct decisions | Exact words at the winning orientation per rotation |
| --- | ---: | ---: | ---: |
| Nature | 4 | 4 | 9 |
| Card Games | 4 | 4 | 9 |
| Computer Vision | 4 | 4 | 8 |

Across the 12 cases, all 104 present-word paths matched the reference
coordinates and the 16 absent-word queries remained absent. These are
exact quarter turns of the three prepared development grids, using the
Otsu and Chamfer reader. Board Games and Music are reserved for later
evaluation.

[Notebook](../../notebooks/T3/02_Word_Search_and_Orientation.ipynb) · [Evaluation CSV](orientation_evaluation.csv) · [Nature example](orientation_example.png)

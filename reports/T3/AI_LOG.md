# T3 AI log

## Fixture preparation

- Used an AI coding assistant to draft the fixture-preparation and loading code,
  transcribe the labels by visual inspection, and write fixture tests.
- Kept the original photos and used hand-annotated corners, OpenCV perspective
  rectification, and grid slicing to obtain the crops.
- Checked the crop boundaries visually and checked the transcribed grids against
  the words printed on the sheets. Kept the missing printed word `ROBOT` in the
  Computer Vision word list as an additional negative example.
- Used geometric processing to preserve the original printed glyphs in the crops.

## Letter-template bank and baseline

- Used an AI coding assistant to draft the font renderer, shared glyph
  normalization, OpenCV matching baseline, notebook cells, and tests.
- Rendered the uppercase alphabet with four font files using Pillow and OpenCV.
  Camera crops were used for scoring on the three development fixtures.
- Inspected the template contact sheet and recorded top-1 and top-3 counts for
  the comparison. Card Games showed 15 instances of `R` ranked as `P`.

## Reader error analysis and method comparison

- Used an AI coding assistant to inspect the failed crops and isolate the cause
  of the most frequent errors, implement matching alternatives and a second
  shape feature, and produce the development comparison.
- Kept a comparison with the original reader and reviewed representative crop
  pairs and the two confusion matrices. Selected Otsu with symmetric Chamfer for
  the next development step based on the 446 development cells.
- Kept Board Games and Music reserved for the final held-out evaluation.

## Exact word search

- Used an AI coding assistant to draft the straight-line search, word-list
  loader, second notebook and tests for the T3 fixture contract.
- Implemented the search with the existing eight direction offsets and the
  supplied neighbor map. Kept each distinct path, and collapsed reverse
  views of the same palindromic segment.
- Checked all eight moves, shared cells, repeated appearances, blank cells,
  false positives from turns, and development fixture results. The reference
  grids and the Chamfer reader gave the same word paths on all three sheets.

## Paper orientation

- Used an AI coding assistant to draft the four-way rotation and evaluation
  for rectified crops, and to add the notebook demonstration and tests.
- Ranked hypotheses by the number of distinct exact words. Tested a tied
  score and zero matches as unresolved cases.
- Checked all four simulated orientations on the three development sheets.
  Verified the path coordinates against rotated annotations, and exercised
  rectangular grids, color crops, and missing neighbor links in unit tests.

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

## Tolerant word search

- Used an AI coding assistant to add the exact-first recovery, competing-path
  handling and tests, and to compare confidence thresholds.
- Ran the comparison on the three upright development sheets at the
  original resolution and two simulated lower resolutions. Checked each
  additional negative against the annotated grid before evaluation.
- Selected the policy that recovered 11 missed present-word queries with
  zero false acceptances among 102 absent queries in this experiment.

## T3 integration and held-out evaluation

- Used an AI coding assistant to assemble the T3 entry point, add
  integration tests, and record the held-out results.
- Kept the Otsu/Chamfer reader and previously chosen tolerance thresholds
  fixed for Board Games and Music. Scored exact and uncertain word paths
  against the annotations over four quarter turns and two simulated
  lower sample sizes per sheet.

## Supplied T2 export

- Used an AI coding assistant to read the executed notebook and the T01 export,
  implement the T2 crop adapter, and verify its results against reference paths.
- Stored the supplied notebook in a lossless archive and checked the restored
  bytes against the original. The adapter works from saved geometry and the
  corresponding source frame or unannotated warped image.

## Submission review

- Used an AI coding assistant to simplify notebook cells and improve the
  readability of the orientation and tolerant-search code.
- Rechecked the ready-made crops and T2 input in fresh IPython sessions
  and compared the reported results with the earlier evaluations.

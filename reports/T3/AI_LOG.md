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

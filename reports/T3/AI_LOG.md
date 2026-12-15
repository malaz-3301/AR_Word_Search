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

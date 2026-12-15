# T3 test fixtures

`raw/` contains the five supplied photos in their original orientation and encoding.
`sheets.json` records the source filename, dimensions, the rotation applied to make the
photo upright, and the four hand-annotated grid corners (top-left, top-right,
bottom-right, bottom-left in the upright image). The corners mark the region
covered by the cells. For Nature, this region sits inside the printed border.

| Puzzle | Rows × columns | Split |
| --- | --- | --- |
| Computer Vision | 10 × 10 | Development |
| Nature | 11 × 11 | Development |
| Card Games | 15 × 15 | Development |
| Board Games | 10 × 10 | Holdout |
| Music | 15 × 15 | Holdout |

Each folder in `fixtures/` contains:

- `cells.npz` with an array named `cell_images` of shape `(rows, cols, 48, 48)`,
  storing grayscale `uint8` samples after perspective correction and slicing.
  The tiles preserve the paper background and any grid lines in the crop.
- `neighbors.json` with `rows`, `cols`, and the eight-connected neighbor map.
  A key such as `"2,3"` means zero-based row 2, column 3.
- `words.txt` with nine words from the sheet and one deliberately absent word
  (`ZEBRA`). The source also lists `ROBOT` on Computer Vision, but it does not
  appear in that photographed grid. Expected absences are recorded in `sheets.json`.
- `ground_truth.txt` with the manually transcribed letter grid for evaluation.

Load a fixture with `src.T3.fixtures.load_fixture`. It returns rows, columns,
the image array, a neighbor dictionary keyed by `(row, col)` tuples, and the
word-list path. Labels are in a separate file for scoring. Tune on the
development puzzles, then evaluate on the two holdout puzzles.

Regenerate the crops and maps from the repository root with Python, NumPy and
OpenCV installed:

```bash
python -m src.T3.prepare_fixtures
```

For a different cell resolution, use a separate output directory:

```bash
python -m src.T3.prepare_fixtures --cell-size 32 --output-dir /tmp/t3-cells-32
```

## Letter templates

`templates/letter_templates.npz` contains 26 glyphs from each of Liberation Sans
Bold, Lato Regular, DejaVu Sans Mono, and Noto Serif Regular. The array
`images[font, letter, y, x]` stores light-on-dark `uint8` glyphs at 32 × 32.
`letters` and `font_names` label the two axes. Rendering uses Pillow at a larger
size, followed by Otsu thresholding and aspect-ratio-preserving normalization.
The same centering and resizing routine normalizes camera glyphs.

The original font files and their notices are in `fonts/`. With Pillow, NumPy
and OpenCV installed, regenerate the bank and its PNG preview from the repository root.

```bash
python -m src.T3.templates
```

The letter-recognition notebook generates the same four-font bank and demonstrates
the connected-components and normalized-correlation baseline on the development
fixtures. Matching takes the maximum score over the four templates for each
letter before returning three distinct letters.

## Run T3 as a unit

```python
from pathlib import Path

from src.T3.fixtures import load_fixture
from src.T3.pipeline import solve_grid

directory = Path("data/T3/fixtures/board_games")
fixture = load_fixture(directory)
result = solve_grid(fixture.rows, fixture.cols, fixture.cell_images,
                    fixture.words_path, fixture.neighbors)

if result.words is not None:
    for word in result.words:
        for match in word.matches:
            print(word.word, word.status, match.cells)
```

The same function accepts the path to `neighbors.json` in the last
argument. The format and held-out results are documented in
[the T3 integration report](../../reports/T3/pipeline.md).

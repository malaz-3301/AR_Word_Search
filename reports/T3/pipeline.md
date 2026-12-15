# T3 integration and held-out evaluation

`src.T3.pipeline.solve_grid(rows, cols, cell_images, words_path, neighbors)`
accepts T2 crops as a rectangular `uint8` array with shape
`(rows, cols, height, width)` for grayscale or a trailing channel axis
for BGR or BGRA. Pass a zero-based `(row, col)` neighbor mapping or the
path to a JSON file in the fixture format. The word file uses one word
per line.

The pipeline uses Otsu and Chamfer to read the four possible orientations.
It chooses the direction by distinct exact matches, then runs the calibrated
tolerant search on the winning candidates. When exact counts leave the
orientation unresolved, `solution.words` is `None` and
`solution.orientation.trials` contains the evidence for review.

For a resolved input, `solution.correction_degrees_ccw` reports the
correction angle and `solution.words` provides `exact`, `uncertain`
or `not_found` per word. Each match has `start`, `direction` and
`cells` in the original input coordinates for the renderer. An uncertain
match also provides the changed cell and both candidate scores.

## Held-out results

The Otsu/Chamfer bank and tolerance thresholds were fixed before this
evaluation. The clean condition runs each of the two sheets at all four
quarter turns. The downsampled conditions use a 90° rotated input and
rescale the degraded crops back to the reader's input size.

| Sampling condition | Correct orientations | Present-word queries | Correct exact | Correct recoveries | Missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 48 × 48 | 8/8 | 72 | 72 | 0 | 0 |
| Simulated 18 × 18 | 2/2 | 18 | 15 | 1 | 2 |
| Simulated 14 × 14 | 2/2 | 18 | 10 | 5 | 3 |

On the original crops, counting each sheet once, top-1 letter accuracy
was 99/100 on Board Games and 225/225 on Music. All 325 reference letters
appeared within the first three candidates. The 12 runs left the absent
`ZEBRA` query unmatched. This measures repeated queries for one absent
word; the development report covers a wider set of absent words.

At 18 × 18 sampling, the two missed words were `CHECKERS` on Board
Games and `MICROPHONE` on Music. At 14 × 14 sampling, the missed words
were `CHECKERS` and `PANDEMIC` on Board Games and `DRUMS` on Music.
The evaluation covers post-warp crops. Camera-wide behavior and video
throughput are evaluated with the integrated application.

```bash
python -m src.T3.evaluate_pipeline
python -m unittest discover -s tests/T3 -v
```

[Evaluation CSV](pipeline_holdout_evaluation.csv) · [Notebook](../../notebooks/T3/02_Word_Search_and_Orientation.ipynb)

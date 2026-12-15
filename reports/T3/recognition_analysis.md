# T3 reader experiments

The comparison uses 446 development crops from Nature, Card Games, and
Computer Vision, with the same four-font bank and glyph normalization in every
run. The two holdout sheets, Board Games and Music, are reserved for later.

| Threshold | Template score | Top-1 | Top-3 | Unread |
| --- | --- | ---: | ---: | ---: |
| Otsu | Normalized correlation (NCC) | 425 | 446 | 0 |
| Adaptive Gaussian | NCC | 419 | 442 | 0 |
| CLAHE + Otsu | NCC | 418 | 445 | 1 |
| Otsu | IoU | 422 | 444 | 0 |
| Otsu | NCC + lower strokes | 440 | 446 | 0 |
| Otsu | Symmetric Chamfer | 444 | 446 | 0 |
| Adaptive Gaussian | Symmetric Chamfer | 437 | 445 | 0 |
| CLAHE + Otsu | Symmetric Chamfer | 440 | 444 | 1 |

Otsu with symmetric Chamfer is the leading configuration for the next
development step. Chamfer uses the average distance from the input ink to
the template ink and the reverse direction, so a small displacement can
incur a smaller penalty than an exact pixel mismatch. The same template
bank is used for all methods.

The secondary feature is the fraction of scan lines in the lower third of
the glyph that cross two or more separate ink strokes. It is measured on
the tight glyph bounds. This captures the two legs of the printed `R`
and the single lower stem of `P`. Giving it a 10% weight in NCC moves
top-1 accuracy from 425 to 440 correct cells and clears all 16
`R → P` confusions in the development set.

## Review of real errors

The positions below are one-based. The crops and the two candidate lists
can be inspected in the [error review](recognition_error_review.png).

| Sheet and cell | NCC prediction | Chamfer prediction | Visible evidence |
| --- | --- | --- | --- |
| Card Games, row 1, col 13 | P | R | The lower right leg survives isolation and is almost vertical. |
| Card Games, row 1, col 5 | F | E | The bottom bar is visible and thinner than the top bar. |
| Nature, row 6, col 9 | C | G | A short interior bar extends inward from the right. |
| Card Games, row 7, col 15 | D | O | The left contour rounds inward at top and bottom; the loop is nearly oval. |
| Card Games, row 12, col 10 | F | R | The compact upper loop and short lower right leg are both visible. |
| Nature, row 7, col 7 | P | R | The diagonal leg survives isolation; the original top two scores differ by about 0.001. |

Chamfer corrects the 21 baseline errors and introduces two different errors
on Nature: `K → X` at row 7, column 7 and `R → N` at row 7, column 9.
Both correct letters remain within the first three candidates. The
[confusion matrices](recognition_confusion.png) include every letter and
an empty-prediction column. [The comparison CSV](recognition_comparison.csv)
includes per-sheet counts and local median processing time per cell, excluding
template preparation. Scores from NCC and Chamfer use different scales.

Run the comparison again from the repository root with Matplotlib installed.

```bash
python -m src.T3.evaluate_recognition
```

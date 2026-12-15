# T3 exact word search

The search indexes the starting cells by letter. For each requested word it
visits the corresponding starting cells and advances along each of the eight
fixed direction offsets. It checks each step in the supplied neighbor map
and stops a candidate path at the first mismatch. This follows the
straight-line grid traversal described in the linked reference.
[Algorithm reference](https://www.geeksforgeeks.org/dsa/search-a-word-in-a-2d-grid-of-characters/)

## Input and output

- `load_words(path)` reads one word per line, normalizes ASCII letter case,
  ignores empty lines and repeated entries, and preserves input order.
- `search_exact(grid, words, neighbors)` accepts a rectangular grid of
  letters, with `None` or empty strings for unread cells. The neighbor map
  uses zero-based `(row, col)` coordinates.
- Each word has a result with `found` and `matches`. Each match includes
  `start`, `direction` as `(dr, dc)`, and the ordered `cells`.
  A one-letter match has direction `(0, 0)`.
- Distinct matching paths are retained even when they start at the same
  cell or intersect. Two readings of the same palindromic segment share a
  single result. An absent word has zero matches.

## Verification

| Development sheet | Words present | Words absent | Paths from the letter reader matched the reference |
| --- | ---: | ---: | ---: |
| Nature | 9 | 1 | 9/9 |
| Card Games | 9 | 1 | 9/9 |
| Computer Vision | 8 | 2 | 8/8 |
| Total | 26 | 4 | 26/26 |

This compares the annotated grids with grids produced by Otsu and Chamfer
on the prepared upright cell crops. The timing measures the exact search
stage with the letters, neighbors and words already in memory. The held-out
evaluation will use Board Games and Music.
[Notebook](../../notebooks/T3/02_Word_Search_and_Orientation.ipynb) · [Measurements](exact_search_evaluation.csv)

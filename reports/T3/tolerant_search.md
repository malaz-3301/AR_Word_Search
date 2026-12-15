# T3 tolerant word search

`search_tolerant(winner.candidates, words, neighbors)` keeps exact matches
and rechecks only missing words. It uses the same eight straight directions
and neighbor edges as the exact search. An `uncertain` result
(`وجدت مع شك`) contains one ordered path, its changed cells, and the scores
of both the primary and replacement letters.

The selected thresholds apply to the Chamfer scores. A primary score at
or below 0.76 is eligible. The required letter must be ranked second or
third, score at least 0.58, and trail the primary by at most 0.04.
The path must retain a strict majority of literal letters and use one or
two replacements. The majority rule rejects two replacements in a
four-letter query. Search abstains when multiple physical paths are
plausible, when two inconsistent tentative spellings claim the same
segment, or when an exact word already claims the full segment.

## Development comparison

The three upright development sheets were read at the original 48 × 48
crop size and after downsampling each crop to 18 × 18 or 14 × 14 and resizing
it back. The evaluation included 78 present-word queries and 102 absent-word
queries over the nine sheet and resolution combinations. It used the original
word lists plus ten verified absent words per sheet, including close
alternatives such as `VISIONS` and `BARD`.

| Policy | Primary maximum | Alternative minimum | Maximum gap | Correct recoveries | Absent queries accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tight | 0.72 | 0.65 | 0.035 | 6 | 0 |
| Selected | 0.76 | 0.58 | 0.04 | 11 | 0 |
| Wider gap | 0.78 | 0.58 | 0.10 | 11 | 2 |
| Wide | 0.84 | 0.55 | 0.13 | 12 | 5 |

With the selected policy, the correct count rose from 62/78 exact results
to 73/78 including recoveries. Two recoveries used both allowed changes.
For example, the 18 × 18 Nature crops produced `PLOWSR`. The two
evidence-backed alternatives restored `FLOWER` on its reference path.
Board Games and Music remain reserved for the held-out evaluation.

Run the comparison again from the repository root.

```bash
python -m src.T3.evaluate_tolerant_search
```

[Notebook](../../notebooks/T3/02_Word_Search_and_Orientation.ipynb) · [Evaluation CSV](tolerant_search_evaluation.csv) · [FLOWER example](tolerant_search_example.png)

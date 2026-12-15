"""Evaluate the frozen T3 pipeline on the two held-out sheets."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .evaluate_tolerant_search import sample_crops
from .fixtures import build_neighbor_map, load_fixture
from .orientation import rotate_cell_grid
from .pipeline import GridSolution, solve_grid
from .word_search import WordResult, load_words, search_exact


CASES = ((48, 0), (48, 1), (48, 2), (48, 3), (18, 1), (14, 1))


def _measure(solution: GridSolution, letters: np.ndarray, reference: tuple[WordResult, ...]) -> dict:
    counts = dict(cells=letters.size, top1=0, top3=0, exact=0, recovered=0,
                  missed=0, wrong_path_queries=0, absent=0, false_accepts=0, unresolved_queries=0)
    if solution.orientation.winner:
        candidates = solution.orientation.winner.candidates
        flattened = (top for row in candidates for top in row)
        for expected, ranks in zip(letters.flat, flattened, strict=True):
            counts["top1"] += bool(ranks) and ranks[0].letter == expected
            counts["top3"] += any(candidate.letter == expected for candidate in ranks)
    counts["absent"] = sum(not word.found for word in reference)
    if solution.words is None:
        counts["unresolved_queries"] = len(reference)
        return counts
    for actual, expected in zip(solution.words, reference, strict=True):
        if not expected.found:
            counts["false_accepts"] += actual.found
        elif not actual.found:
            counts["missed"] += 1
        else:
            expected_paths = {min(path.cells, path.cells[::-1]) for path in expected.matches}
            actual_paths = {min(path.cells, path.cells[::-1]) for path in actual.matches}
            if not actual_paths <= expected_paths:
                counts["wrong_path_queries"] += 1
            else:
                counts["exact" if actual.status == "exact" else "recovered"] += 1
    return counts


def evaluate_holdout(data: Path):
    """Yield the measurements and renderable input for each held-out case."""
    annotations = json.loads((data / "sheets.json").read_text(encoding="utf-8"))
    for sheet, metadata in annotations.items():
        if metadata["split"] != "holdout":
            continue
        folder = data / "fixtures" / sheet
        fixture = load_fixture(folder)
        ground = np.array([list(row) for row in (folder / "ground_truth.txt").read_text(encoding="utf-8").splitlines()])
        words = load_words(fixture.words_path)
        for sampled_size, turns in CASES:
            crops = rotate_cell_grid(sample_crops(fixture.cell_images, sampled_size), turns)
            rows, cols = crops.shape[:2]
            neighbors = build_neighbor_map(rows, cols) if turns else fixture.neighbors
            started = perf_counter_ns()
            solution = solve_grid(rows, cols, crops, fixture.words_path, neighbors)
            elapsed_ms = (perf_counter_ns() - started) / 1_000_000
            labels = np.rot90(ground, turns)
            reference = search_exact(labels, words, neighbors)
            correction = (-turns % 4) * 90
            metrics = {
                "sheet": sheet,
                "sampled_size": sampled_size,
                "input_rotation_ccw": turns * 90,
                "expected_correction_ccw": correction,
                "chosen_correction_ccw": solution.correction_degrees_ccw,
                "orientation_correct": solution.correction_degrees_ccw == correction,
                **_measure(solution, labels, reference),
                "solve_ms": round(elapsed_ms, 2),
            }
            yield metrics, crops, solution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/T3"))
    parser.add_argument("--output", type=Path, default=Path("reports/T3/pipeline_holdout_evaluation.csv"))
    args = parser.parse_args()
    rows = [metrics for metrics, _, _ in evaluate_holdout(args.data_dir)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

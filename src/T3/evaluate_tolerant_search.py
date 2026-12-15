"""Reproduce the tolerant-search calibration on upright development crops."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .fixtures import NeighborMap, load_fixture
from .orientation import CandidateGrid
from .recognition import LetterReader
from .templates import BANK_FILENAME, load_template_bank
from .tolerant_search import SearchResult, TolerancePolicy, search_tolerant
from .word_search import WordResult, load_words, search_exact


HARD_NEGATIVES = {
    "nature": "FLAVOR HARDEN BIND BARD RIDER DIVER SCREAM DAIRY GARDENS LAVENDERS".split(),
    "card_games": "POKED POWER PIKER RING KIND KINGS DUMMY HEARTY FRIDGE BRIDLE".split(),
    "computer_vision": "CAMERAS CAMEL PANEL FALTER MATRON CORNET EDGY LEDGE KENNEL VISIONS".split(),
}
POLICIES = {
    "tight": TolerancePolicy(max_primary_score=0.72, min_alternative_score=0.65, max_score_gap=0.035),
    "selected": TolerancePolicy(),
    "wider_gap": TolerancePolicy(max_primary_score=0.78, min_alternative_score=0.58, max_score_gap=0.10),
    "wide": TolerancePolicy(max_primary_score=0.84, min_alternative_score=0.55, max_score_gap=0.13),
}


@dataclass(frozen=True)
class Trial:
    sheet: str
    sampled_size: int
    cell_images: np.ndarray
    candidates: CandidateGrid
    neighbors: NeighborMap
    reference: tuple[WordResult, ...]


def _sample_crops(crops: np.ndarray, sampled_size: int) -> np.ndarray:
    rows, cols, height, width = crops.shape
    if height == width == sampled_size:
        return crops
    return np.stack([
        cv2.resize(
            cv2.resize(cell, (sampled_size, sampled_size), interpolation=cv2.INTER_AREA),
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )
        for cell in crops.reshape(-1, height, width)
    ]).reshape(rows, cols, height, width)


def load_trials(data: Path) -> list[Trial]:
    reader = LetterReader(load_template_bank(data / "templates" / BANK_FILENAME), method="chamfer")
    annotations = json.loads((data / "sheets.json").read_text(encoding="utf-8"))
    trials = []
    for sheet, metadata in annotations.items():
        if metadata["split"] != "development":
            continue
        folder = data / "fixtures" / sheet
        fixture = load_fixture(folder)
        grid = (folder / "ground_truth.txt").read_text(encoding="utf-8").splitlines()
        words = (*load_words(fixture.words_path), *HARD_NEGATIVES[sheet])
        reference = search_exact(grid, words, fixture.neighbors)
        if any(item.found for item in reference if item.word in HARD_NEGATIVES[sheet]):
            raise ValueError(f"{sheet}: a hard negative is present in the reference grid")
        for sampled_size in (48, 18, 14):
            crops = _sample_crops(fixture.cell_images, sampled_size)
            candidates = tuple(tuple(reader.read(crop) for crop in row) for row in crops)
            trials.append(Trial(sheet, sampled_size, crops, candidates, fixture.neighbors, reference))
    return trials


def evaluate_trial(trial: Trial, policy: TolerancePolicy) -> tuple[dict, tuple[SearchResult, ...]]:
    words = [item.word for item in trial.reference]
    results = search_tolerant(trial.candidates, words, trial.neighbors, policy=policy)
    counts = dict(
        present=0, absent=0, exact_correct=0, exact_wrong_paths=0, absent_exact=0,
        recovered=0, recovered_with_two=0, uncertain_wrong_paths=0, absent_uncertain=0,
    )
    for actual, expected in zip(results, trial.reference, strict=True):
        counts["present" if expected.found else "absent"] += 1
        if not actual.found:
            continue
        if not expected.found:
            counts[f"absent_{actual.status}"] += 1
            continue
        reference_paths = {min(m.cells, m.cells[::-1]) for m in expected.matches}
        actual_paths = {min(m.cells, m.cells[::-1]) for m in actual.matches}
        if not actual_paths <= reference_paths:
            counts[f"{actual.status}_wrong_paths"] += 1
        elif actual.status == "exact":
            counts["exact_correct"] += 1
        else:
            counts["recovered"] += 1
            counts["recovered_with_two"] += len(actual.substitutions) == 2
    return counts, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/T3"))
    parser.add_argument("--output", type=Path, default=Path("reports/T3/tolerant_search_evaluation.csv"))
    args = parser.parse_args()
    trials = load_trials(args.data_dir)
    rows = []
    for name, policy in POLICIES.items():
        for trial in trials:
            counts, _ = evaluate_trial(trial, policy)
            rows.append(dict(policy=name, sheet=trial.sheet, sampled_size=trial.sampled_size, **counts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in POLICIES:
        scores = [row for row in rows if row["policy"] == name]
        totals = {key: sum(row[key] for row in scores) for key in counts}
        print(name, totals)


if __name__ == "__main__":
    main()

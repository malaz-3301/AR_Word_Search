"""Determine the upright quarter-turn correction for a rectified cell grid."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .recognition import Candidate
from .word_search import Neighbors, WordResult, search_exact


CellCandidates = tuple[Candidate, ...]
CandidateGrid = tuple[tuple[CellCandidates, ...], ...]


@dataclass(frozen=True)
class OrientationTrial:
    correction_degrees_ccw: int
    candidates: CandidateGrid
    words: tuple[WordResult, ...]

    @property
    def exact_word_count(self) -> int:
        return sum(result.found for result in self.words)


@dataclass(frozen=True)
class OrientationResult:
    trials: tuple[OrientationTrial, ...]
    winner: OrientationTrial | None


def rotate_cell_grid(cells: np.ndarray, turns_ccw: int) -> np.ndarray:
    """Rotate the grid layout and the pixels of each cell by quarter turns."""
    rotated = np.rot90(cells, turns_ccw, axes=(0, 1))
    return np.rot90(rotated, turns_ccw, axes=(2, 3))


def _grayscale_grid(cells: np.ndarray) -> np.ndarray:
    if cells.ndim not in (4, 5) or cells.dtype != np.uint8 or not cells.size:
        raise ValueError("Expected a non-empty uint8 grid of grayscale, BGR or BGRA cells")
    if cells.ndim == 4:
        return cells

    rows, cols, height, width, channels = cells.shape
    color_codes = {3: cv2.COLOR_BGR2GRAY, 4: cv2.COLOR_BGRA2GRAY}
    if channels not in color_codes:
        raise ValueError("Expected BGR or BGRA channels in the cell grid")
    strip = np.ascontiguousarray(cells).reshape(rows * cols * height, width, channels)
    grayscale = cv2.cvtColor(strip, color_codes[channels])
    return grayscale.reshape(rows, cols, height, width)


def detect_orientation(
    cell_images: np.ndarray,
    words: Iterable[str],
    neighbors: Neighbors,
    read_cell: Callable[[np.ndarray], CellCandidates],
) -> OrientationResult:
    """Rank the four corrections by distinct exact words.

    Trial candidates and word paths use the received grid's coordinates.
    A tied positive count or zero exact words leaves the winner unresolved.
    """
    cells = _grayscale_grid(cell_images)
    rows, cols = cells.shape[:2]
    input_indices = np.arange(rows * cols).reshape(rows, cols)
    queries = (words,) if isinstance(words, str) else tuple(words)
    trials = []
    for turns in range(4):
        rotated = rotate_cell_grid(cells, turns)
        rotated_indices = np.rot90(input_indices, turns).ravel()
        rotated_cells = rotated.reshape(-1, *rotated.shape[2:])
        ranks_in_input_order: list[CellCandidates] = [()] * (rows * cols)
        for index, cell in zip(rotated_indices, rotated_cells, strict=True):
            ranks_in_input_order[index] = read_cell(np.ascontiguousarray(cell))

        # Restore the input order before searching. Rotating a grid keeps
        # all eight straight-line directions, so the input graph is valid.
        candidates = tuple(
            tuple(ranks_in_input_order[start:start + cols])
            for start in range(0, rows * cols, cols)
        )
        letters = tuple(tuple(top[0].letter if top else None for top in row) for row in candidates)
        found = search_exact(letters, queries, neighbors)
        trials.append(OrientationTrial(turns * 90, candidates, found))

    best_count = max(trial.exact_word_count for trial in trials)
    best = [trial for trial in trials if trial.exact_word_count == best_count]
    winner = best[0] if best_count and len(best) == 1 else None
    return OrientationResult(tuple(trials), winner)

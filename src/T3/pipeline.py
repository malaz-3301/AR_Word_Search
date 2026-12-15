"""T3 entry point for rectified crops and the neighbor map supplied by T2."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fixtures import load_neighbor_map
from .orientation import CellCandidates, OrientationResult, detect_orientation
from .recognition import LetterReader
from .templates import BANK_FILENAME, load_template_bank
from .tolerant_search import SearchResult, search_tolerant
from .word_search import Neighbors, load_words


@dataclass(frozen=True)
class GridSolution:
    orientation: OrientationResult
    words: tuple[SearchResult, ...] | None

    @property
    def correction_degrees_ccw(self) -> int | None:
        winner = self.orientation.winner
        return winner.correction_degrees_ccw if winner else None


@lru_cache(maxsize=1)
def _default_reader() -> LetterReader:
    bank_path = Path(__file__).resolve().parents[2] / "data" / "T3" / "templates" / BANK_FILENAME
    return LetterReader(load_template_bank(bank_path), method="chamfer")


def solve_grid(
    rows: int,
    cols: int,
    cell_images: np.ndarray,
    words_path: str | Path,
    neighbors: Neighbors | str | Path,
    *,
    read_cell: Callable[[np.ndarray], CellCandidates] | None = None,
) -> GridSolution:
    """Solve T3 with the fixed Otsu/Chamfer and tolerant-search settings.

    Word paths use zero-based input-grid coordinates. If orientation cannot
    be resolved from exact words, the result contains the four trials and
    no final word decisions.
    """
    images = np.asarray(cell_images)
    if images.shape[:2] != (rows, cols) or rows <= 0 or cols <= 0:
        raise ValueError(f"Cell images do not match the stated grid size {rows} × {cols}")
    if isinstance(neighbors, (str, Path)):
        map_rows, map_cols, neighbors = load_neighbor_map(neighbors)
        if (map_rows, map_cols) != (rows, cols):
            raise ValueError("The neighbor file dimensions do not match the cell grid")
    words = load_words(words_path)
    reader = read_cell if read_cell is not None else _default_reader().read
    orientation = detect_orientation(images, words, neighbors, reader)
    winner = orientation.winner
    result = search_tolerant(winner.candidates, words, neighbors) if winner else None
    return GridSolution(orientation, result)

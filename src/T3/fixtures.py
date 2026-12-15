"""Load stand-alone inputs for T3 experiments."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


Cell = tuple[int, int]
NeighborMap = dict[Cell, tuple[Cell, ...]]
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


@dataclass(frozen=True)
class Fixture:
    rows: int
    cols: int
    cell_images: np.ndarray
    neighbors: NeighborMap
    words_path: Path


def build_neighbor_map(rows: int, cols: int) -> NeighborMap:
    """Return all valid neighbors for each zero-based (row, column)."""
    neighbors = {}
    for row in range(rows):
        for col in range(cols):
            neighbors[row, col] = tuple(
                (row + dr, col + dc)
                for dr, dc in DIRECTIONS
                if 0 <= row + dr < rows and 0 <= col + dc < cols
            )
    return neighbors


def load_neighbor_map(path: str | Path) -> tuple[int, int, NeighborMap]:
    """Load the zero-based JSON neighbor map and its grid dimensions."""
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, cols = metadata["rows"], metadata["cols"]
    neighbors = {
        tuple(map(int, key.split(","))): tuple(tuple(cell) for cell in adjacent)
        for key, adjacent in metadata["neighbors"].items()
    }
    return rows, cols, neighbors


def load_fixture(directory: str | Path) -> Fixture:
    directory = Path(directory)
    rows, cols, neighbors = load_neighbor_map(directory / "neighbors.json")
    with np.load(directory / "cells.npz", allow_pickle=False) as archive:
        cells = archive["cell_images"]
    if cells.ndim != 4 or cells.shape[:2] != (rows, cols) or cells.dtype != np.uint8:
        raise ValueError(f"{directory}: expected a uint8 array shaped (rows, cols, height, width)")

    if neighbors != build_neighbor_map(rows, cols):
        raise ValueError(f"{directory}: neighbors do not match the grid")

    words_path = directory / "words.txt"
    if not words_path.is_file():
        raise FileNotFoundError(words_path)
    return Fixture(rows, cols, cells, neighbors, words_path)

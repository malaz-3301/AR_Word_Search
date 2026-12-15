"""Exact straight-line word search over a grid and its neighbor map."""

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .fixtures import DIRECTIONS, Cell


LetterGrid = Sequence[Sequence[str | None]]
Neighbors = Mapping[Cell, Sequence[Cell]]
LetterOptions = Sequence[Sequence[Collection[str]]]


@dataclass(frozen=True)
class WordMatch:
    start: Cell
    direction: tuple[int, int]
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class WordResult:
    word: str
    matches: tuple[WordMatch, ...]

    @property
    def found(self) -> bool:
        return bool(self.matches)


def _normalize_words(words: Iterable[str]) -> tuple[str, ...]:
    if isinstance(words, str):
        words = (words,)
    unique = {}
    for raw in words:
        word = raw.strip()
        if not word:
            continue
        if not word.isascii() or not word.isalpha():
            raise ValueError(f"Expected an English word using A–Z, got {raw!r}")
        unique[word.upper()] = None
    return tuple(unique)


def load_words(path: str | Path) -> tuple[str, ...]:
    """Read one word per line, preserving the first occurrence of each word."""
    return _normalize_words(Path(path).read_text(encoding="utf-8-sig").splitlines())


def _normalize_grid(grid: LetterGrid) -> tuple[tuple[str, ...], ...]:
    cols = len(grid[0]) if len(grid) else 0
    rows = []
    for row in grid:
        if len(row) != cols:
            raise ValueError("The letter grid must be rectangular")
        letters = []
        for cell in row:
            letter = None if cell is None else cell.strip()
            if letter and (len(letter) != 1 or not letter.isascii() or not letter.isalpha()):
                raise ValueError(f"Expected one English letter or an unread cell, got {cell!r}")
            letters.append(letter.upper() if letter else "")
        rows.append(tuple(letters))
    return tuple(rows)


def _match_path(
    grid: LetterOptions,
    word: str,
    start: Cell,
    step: tuple[int, int],
    neighbors: Neighbors,
) -> tuple[Cell, ...]:
    row, col = start
    dr, dc = step
    last_row = row + dr * (len(word) - 1)
    last_col = col + dc * (len(word) - 1)
    if not (0 <= last_row < len(grid) and 0 <= last_col < len(grid[0])):
        return ()

    path = [start]
    for expected in word[1:]:
        row += dr
        col += dc
        target = (row, col)
        if expected not in grid[row][col] or target not in neighbors.get(path[-1], ()):
            return ()
        path.append(target)
    return tuple(path)


def _distinct_matches(
    grid: LetterOptions, word: str, starts: Iterable[Cell], neighbors: Neighbors,
) -> Iterator[WordMatch]:
    seen = set()
    steps = DIRECTIONS if len(word) > 1 else ((0, 0),)
    for start in starts:
        for step in steps:
            path = _match_path(grid, word, start, step, neighbors)
            if not path:
                continue
            segment = min(path, path[::-1])
            if segment not in seen:
                seen.add(segment)
                yield WordMatch(start, step, path)


def search_exact(grid: LetterGrid, words: Iterable[str], neighbors: Neighbors) -> tuple[WordResult, ...]:
    """Return all distinct matches for each word, including empty results.

    Coordinates are zero-based (row, column). Directions are fixed (dr, dc)
    steps. A one-letter match has direction (0, 0). An unread cell is None
    or an empty string. Reverse views of the same path count once per word.
    """
    letters = _normalize_grid(grid)
    starts = defaultdict(list)
    for row, line in enumerate(letters):
        for col, letter in enumerate(line):
            if letter:
                starts[letter].append((row, col))

    return tuple(
        WordResult(word, tuple(_distinct_matches(letters, word, starts.get(word[0], ()), neighbors)))
        for word in _normalize_words(words)
    )

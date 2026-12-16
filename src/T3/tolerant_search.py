"""Recover a word from low-confidence alternatives after exact search."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .fixtures import Cell
from .recognition import Candidate
from .word_search import Neighbors, WordMatch, _distinct_matches, search_exact


CandidateRows = Sequence[Sequence[Sequence[Candidate]]]


@dataclass(frozen=True)
class TolerancePolicy:
    """Thresholds for the Otsu and Chamfer candidate scores."""

    max_primary_score: float = 0.76
    min_alternative_score: float = 0.58
    max_score_gap: float = 0.04
    max_substitutions: int = 2

    def __post_init__(self) -> None:
        if self.max_substitutions not in (1, 2):
            raise ValueError("Tolerant search allows one or two substitutions")


@dataclass(frozen=True)
class Substitution:
    cell: Cell
    primary: Candidate
    replacement: Candidate


CellOptions = dict[str, Substitution | None]


@dataclass(frozen=True)
class SearchResult:
    word: str
    status: Literal["exact", "uncertain", "not_found"]
    matches: tuple[WordMatch, ...] = ()
    substitutions: tuple[Substitution, ...] = ()

    @property
    def found(self) -> bool:
        return bool(self.matches)


def _segment(match: WordMatch) -> tuple[Cell, ...]:
    return min(match.cells, match.cells[::-1])


def _cell_options(cell: Cell, ranked: Sequence[Candidate], policy: TolerancePolicy) -> CellOptions:
    if not ranked:
        return {}
    primary = ranked[0]
    choices: CellOptions = {primary.letter: None}
    if primary.score > policy.max_primary_score:
        return choices

    for alternative in ranked[1:3]:
        gap = primary.score - alternative.score
        if alternative.letter == primary.letter or alternative.score < policy.min_alternative_score:
            continue
        if 0 <= gap <= policy.max_score_gap:
            choices[alternative.letter] = Substitution(cell, primary, alternative)
    return choices


def _make_options(
    candidates: CandidateRows, policy: TolerancePolicy,
) -> tuple[list[list[CellOptions]], dict[str, list[Cell]]]:
    starts = defaultdict(list)
    grid = []
    for row, line in enumerate(candidates):
        options_row = []
        for col, ranked in enumerate(line):
            choices = _cell_options((row, col), ranked, policy)
            for letter in choices:
                starts[letter].append((row, col))
            options_row.append(choices)
        grid.append(options_row)
    return grid, starts


def _recover_word(
    word: str,
    matches: Iterable[WordMatch],
    grid: Sequence[Sequence[CellOptions]],
    claimed: set[tuple[Cell, ...]],
    policy: TolerancePolicy,
) -> SearchResult:
    recovery = None
    for match in matches:
        if _segment(match) in claimed:
            continue
        changes = []
        for (row, col), letter in zip(match.cells, word, strict=True):
            substitution = grid[row][col][letter]
            if substitution is not None:
                changes.append(substitution)

        # A majority of letters must still match in the primary reading.
        has_exact_majority = 2 * len(changes) < len(word)
        if not has_exact_majority or not 1 <= len(changes) <= policy.max_substitutions:
            continue
        if recovery is not None:
            return SearchResult(word, "not_found")
        recovery = SearchResult(word, "uncertain", (match,), tuple(changes))
    return recovery if recovery is not None else SearchResult(word, "not_found")


def search_tolerant(
    candidates: CandidateRows,
    words: Iterable[str],
    neighbors: Neighbors,
    *,
    policy: TolerancePolicy = TolerancePolicy(),
) -> tuple[SearchResult, ...]:
    """Keep exact results, then try one unambiguous recovery per absent word.

    Most letters must still match literally. A recovery keeps the supplied
    coordinates and includes the primary and replacement scores for review.
    """
    primary = [
        [ranked[0].letter if ranked else None for ranked in row]
        for row in candidates
    ]
    exact = search_exact(primary, words, neighbors)
    claimed = {_segment(match) for result in exact for match in result.matches}
    grid, starts = _make_options(candidates, policy)
    results = []
    tentative_spellings: dict[tuple[Cell, ...], set[str]] = defaultdict(set)
    for result in exact:
        if result.found:
            results.append(SearchResult(result.word, "exact", result.matches))
            continue

        paths = _distinct_matches(grid, result.word, starts.get(result.word[0], ()), neighbors)
        candidate = _recover_word(result.word, paths, grid, claimed, policy)
        results.append(candidate)
        if candidate.found:
            match = candidate.matches[0]
            segment = _segment(match)
            spelling = candidate.word if match.cells == segment else candidate.word[::-1]
            tentative_spellings[segment].add(spelling)

    for index, result in enumerate(results):
        if result.status == "uncertain" and len(tentative_spellings[_segment(result.matches[0])]) > 1:
            results[index] = SearchResult(result.word, "not_found")
    return tuple(results)

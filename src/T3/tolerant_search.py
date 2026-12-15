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


def _make_options(
    candidates: CandidateRows, policy: TolerancePolicy,
) -> tuple[list[list[CellOptions]], dict[str, list[Cell]]]:
    starts = defaultdict(list)
    grid = []
    for row, line in enumerate(candidates):
        options_row = []
        for col, ranked in enumerate(line):
            choices = {}
            if ranked:
                primary = ranked[0]
                choices[primary.letter] = None
                if primary.score <= policy.max_primary_score:
                    for alternative in ranked[1:3]:
                        gap = primary.score - alternative.score
                        if alternative.letter != primary.letter and (
                            alternative.score >= policy.min_alternative_score and 0 <= gap <= policy.max_score_gap
                        ):
                            choices[alternative.letter] = Substitution((row, col), primary, alternative)
                for letter in choices:
                    starts[letter].append((row, col))
            options_row.append(choices)
        grid.append(options_row)
    return grid, starts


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
    primary = tuple(tuple(ranked[0].letter if ranked else None for ranked in row) for row in candidates)
    exact = search_exact(primary, words, neighbors)
    claimed = {_segment(match) for result in exact for match in result.matches}
    grid, starts = _make_options(candidates, policy)
    results = []
    tentative_spellings: dict[tuple[Cell, ...], set[str]] = defaultdict(set)
    for result in exact:
        if result.found:
            results.append(SearchResult(result.word, "exact", result.matches))
            continue

        proposals = []
        for match in _distinct_matches(grid, result.word, starts.get(result.word[0], ()), neighbors):
            if _segment(match) in claimed:
                continue
            changed = tuple(
                substitution
                for (r, c), letter in zip(match.cells, result.word, strict=True)
                if (substitution := grid[r][c][letter]) is not None
            )
            has_exact_majority = 2 * len(changed) < len(result.word)
            if has_exact_majority and 1 <= len(changed) <= policy.max_substitutions:
                proposals.append(SearchResult(result.word, "uncertain", (match,), changed))
                if len(proposals) == 2:
                    break
        if len(proposals) == 1:
            proposal = proposals[0]
            results.append(proposal)
            path = proposal.matches[0].cells
            segment = _segment(proposal.matches[0])
            spelling = proposal.word if path == segment else proposal.word[::-1]
            tentative_spellings[segment].add(spelling)
        else:
            results.append(SearchResult(result.word, "not_found"))

    return tuple(
        SearchResult(result.word, "not_found")
        if result.status == "uncertain" and len(tentative_spellings[_segment(result.matches[0])]) > 1
        else result
        for result in results
    )

import unittest

from src.T3.fixtures import build_neighbor_map
from src.T3.recognition import Candidate
from src.T3.tolerant_search import TolerancePolicy, search_tolerant


def ranked(*letters_and_scores):
    return tuple(Candidate(letter, score) for letter, score in letters_and_scores)


def stable(letter):
    return ranked((letter, 0.94))


class TolerantSearchTests(unittest.TestCase):
    def test_recovers_one_letter_from_the_third_candidate(self):
        grid = ((stable("D"), stable("O"), ranked(("O", 0.72), ("Q", 0.71), ("G", 0.70))),)
        neighbors = build_neighbor_map(1, 3)
        result, = search_tolerant(grid, ["dog"], neighbors)
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.matches[0].cells, ((0, 0), (0, 1), (0, 2)))
        self.assertEqual(result.substitutions[0].cell, (0, 2))
        self.assertEqual(result.substitutions[0].primary.letter, "O")
        self.assertEqual(result.substitutions[0].replacement.letter, "G")

    def test_two_substitutions_starting_with_a_non_primary_letter(self):
        grid = ((
            ranked(("P", 0.683), ("F", 0.664)), stable("L"), stable("O"),
            stable("W"), ranked(("S", 0.648), ("E", 0.647)), stable("R"),
        ),)
        neighbors = build_neighbor_map(1, 6)
        result, = search_tolerant(grid, ["FLOWER"], neighbors)
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.matches[0].start, (0, 0))
        self.assertEqual([item.cell for item in result.substitutions], [(0, 0), (0, 4)])
        blocked, = search_tolerant(grid, "FLOWER", neighbors, policy=TolerancePolicy(max_substitutions=1))
        self.assertFalse(blocked.found)

    def test_rejects_high_confidence_large_gap_low_alternative_and_unread(self):
        invalid = (
            ranked(("O", 0.90), ("G", 0.88)),
            ranked(("O", 0.73), ("G", 0.66)),
            ranked(("O", 0.60), ("G", 0.57)),
            ranked(("O", 0.72), ("Q", 0.71), ("D", 0.70), ("G", 0.69)),
            (),
        )
        for last in invalid:
            with self.subTest(last=last):
                result, = search_tolerant(((stable("D"), stable("O"), last),), "DOG", build_neighbor_map(1, 3))
                self.assertEqual(result.status, "not_found")

    def test_rejects_three_substitutions_and_requires_literal_majority(self):
        weak = ranked(("X", 0.70), ("A", 0.68))
        for length, weak_count in ((7, 3), (4, 2)):
            with self.subTest(length=length, weak_count=weak_count):
                row = (weak,) * weak_count + (stable("A"),) * (length - weak_count)
                result, = search_tolerant((row,), "A" * length, build_neighbor_map(1, length))
                self.assertFalse(result.found)

    def test_keeps_exact_results_and_does_not_relabel_their_segment(self):
        grid = ((stable("D"), stable("O"), ranked(("G", 0.72), ("T", 0.71))),)
        dog, dot = search_tolerant(grid, ["DOG", "DOT"], build_neighbor_map(1, 3))
        self.assertEqual(dog.status, "exact")
        self.assertEqual(dog.substitutions, ())
        self.assertEqual(dot.status, "not_found")

    def test_abstains_when_two_spatial_paths_or_two_spellings_are_plausible(self):
        row = (stable("D"), stable("O"), ranked(("O", 0.72), ("G", 0.71), ("T", 0.70)))
        ambiguous, = search_tolerant((row, row), "DOG", build_neighbor_map(2, 3))
        self.assertFalse(ambiguous.found)
        dog, dot = search_tolerant((row,), ["DOG", "DOT"], build_neighbor_map(1, 3))
        self.assertEqual([dog.status, dot.status], ["not_found", "not_found"])
        backwards = search_tolerant((row,), ["DOG", "GOD"], build_neighbor_map(1, 3))
        self.assertEqual([result.status for result in backwards], ["uncertain", "uncertain"])

    def test_recovery_keeps_neighbor_edges_and_deduplicates_a_palindrome(self):
        grid = ((
            stable("L"), stable("E"), stable("V"), ranked(("F", 0.70), ("E", 0.68)), stable("L"),
        ),)
        neighbors = build_neighbor_map(1, 5)
        result, = search_tolerant(grid, "LEVEL", neighbors)
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(len(result.matches), 1)
        neighbors[0, 2] = ()
        blocked, = search_tolerant(grid, "LEVEL", neighbors)
        self.assertFalse(blocked.found)

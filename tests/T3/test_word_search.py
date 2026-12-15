import json
import tempfile
import unittest
from pathlib import Path

from src.T3.fixtures import DIRECTIONS, build_neighbor_map, load_fixture
from src.T3.word_search import load_words, search_exact


DATA = Path(__file__).resolve().parents[2] / "data" / "T3"


class ExactSearchTests(unittest.TestCase):
    def test_all_eight_directions_can_match_from_the_same_start(self):
        grid = [["X"] * 5 for _ in range(5)]
        grid[2][2] = "C"
        for dr, dc in DIRECTIONS:
            grid[2 + dr][2 + dc] = "A"
            grid[2 + 2 * dr][2 + 2 * dc] = "T"
        result, = search_exact(grid, ["CAT"], build_neighbor_map(5, 5))
        self.assertTrue(result.found)
        self.assertEqual(len(result.matches), 8)
        for match in result.matches:
            dr, dc = match.direction
            self.assertEqual(match.start, (2, 2))
            self.assertEqual(match.cells, ((2, 2), (2 + dr, 2 + dc), (2 + 2 * dr, 2 + 2 * dc)))
        self.assertEqual({match.direction for match in result.matches}, set(DIRECTIONS))

    def test_distinct_palindromes_and_crossing_paths(self):
        grid = ("LEVEL", "XXBXX", "XCATX", "XXTXX", "LEVEL")
        level, cat, bat, zebra = search_exact(
            grid, ["LEVEL", "CAT", "BAT", "ZEBRA"], build_neighbor_map(5, 5),
        )
        self.assertEqual([match.start for match in level.matches], [(0, 0), (4, 0)])
        self.assertEqual([match.direction for match in level.matches], [(0, 1), (0, 1)])
        self.assertEqual(cat.matches[0].cells, ((2, 1), (2, 2), (2, 3)))
        self.assertEqual(bat.matches[0].cells, ((1, 2), (2, 2), (3, 2)))
        self.assertFalse(zebra.found)
        self.assertEqual(zebra.matches, ())

    def test_neighbor_edges_are_required_and_directions_cannot_turn(self):
        neighbors = build_neighbor_map(1, 3)
        neighbors[0, 1] = ((0, 0),)
        cat, tac = search_exact(("CAT",), ["CAT", "TAC"], neighbors)
        self.assertFalse(cat.found)
        self.assertTrue(tac.found)
        bent, = search_exact(("CA", "XT"), "CAT", build_neighbor_map(2, 2))
        self.assertFalse(bent.found)

    def test_unread_cells_and_single_letters(self):
        grid = (("a", None, "A", ""),)
        a, aa = search_exact(grid, [" a ", "AA", "A"], build_neighbor_map(1, 4))
        self.assertEqual([match.cells for match in a.matches], [((0, 0),), ((0, 2),)])
        self.assertTrue(all(match.direction == (0, 0) for match in a.matches))
        self.assertFalse(aa.found)

    def test_load_words_accepts_a_bom_and_preserves_input_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words.txt"
            path.write_text(" cat\n\nBat\nCAT\nlevel\n", encoding="utf-8-sig")
            self.assertEqual(load_words(path), ("CAT", "BAT", "LEVEL"))

    def test_rejects_ragged_grids_and_non_letters(self):
        with self.assertRaises(ValueError):
            search_exact(("CAT", "T"), ["CAT"], {})
        with self.assertRaises(ValueError):
            search_exact(("CAT",), ["C4T"], {})

    def test_development_fixtures_match_their_reference_word_lists(self):
        sheets = json.loads((DATA / "sheets.json").read_text(encoding="utf-8"))
        for name, sheet in sheets.items():
            if sheet["split"] != "development":
                continue
            with self.subTest(sheet=name):
                directory = DATA / "fixtures" / name
                fixture = load_fixture(directory)
                grid = (directory / "ground_truth.txt").read_text(encoding="utf-8").splitlines()
                results = search_exact(grid, load_words(fixture.words_path), fixture.neighbors)
                self.assertCountEqual([item.word for item in results if not item.found], sheet["expected_missing"])
                for item in results:
                    for match in item.matches:
                        self.assertEqual("".join(grid[r][c] for r, c in match.cells), item.word)
                        for cell, adjacent in zip(match.cells, match.cells[1:]):
                            self.assertIn(adjacent, fixture.neighbors[cell])

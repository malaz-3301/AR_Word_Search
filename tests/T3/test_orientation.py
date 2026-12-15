import unittest

import numpy as np

from src.T3.fixtures import build_neighbor_map
from src.T3.orientation import detect_orientation, rotate_cell_grid
from src.T3.recognition import Candidate


def marked_cells(grid):
    images = np.zeros((len(grid), len(grid[0]), 3, 5), dtype=np.uint8)
    for row, line in enumerate(grid):
        for col, letter in enumerate(line):
            images[row, col, 0, 0] = ord(letter)
    return images


def read_marked_cell(cell):
    return (Candidate(chr(cell[0, 0]), 0.60),) if cell[0, 0] else (Candidate("X", 0.99),)


class OrientationTests(unittest.TestCase):
    def test_quarter_turn_rotates_rectangular_grid_and_glyph(self):
        cells = marked_cells(("CAT", "DOG"))
        rotated = rotate_cell_grid(cells, 1)
        self.assertEqual(rotated.shape, (3, 2, 5, 3))
        self.assertEqual(rotated[0, 0, -1, 0], ord("T"))
        np.testing.assert_array_equal(rotate_cell_grid(rotated, 3), cells)

    def test_all_captured_orientations_restore_paths_to_input_coordinates(self):
        cells = marked_cells(("CATX", "UVJY", "BATM"))
        expected_cat = (
            ((0, 0), (0, 1), (0, 2)),
            ((3, 0), (2, 0), (1, 0)),
            ((2, 3), (2, 2), (2, 1)),
            ((0, 2), (1, 2), (2, 2)),
        )
        for turns, path in enumerate(expected_cat):
            with self.subTest(captured_ccw=turns * 90):
                captured = rotate_cell_grid(cells, turns)
                neighbors = build_neighbor_map(*captured.shape[:2])
                result = detect_orientation(captured, ["CAT", "BAT", "ZEBRA"], neighbors, read_marked_cell)
                winner = result.winner
                self.assertIsNotNone(winner)
                self.assertEqual(winner.correction_degrees_ccw, (-turns % 4) * 90)
                self.assertEqual(winner.exact_word_count, 2)
                self.assertEqual(winner.words[0].matches[0].cells, path)
                dr, dc = (path[1][0] - path[0][0], path[1][1] - path[0][1])
                self.assertEqual(winner.words[0].matches[0].direction, (dr, dc))
                self.assertEqual(winner.candidates[path[0][0]][path[0][1]][0].letter, "C")
                self.assertFalse(winner.words[2].found)

    def test_color_input_uses_the_supplied_neighbor_map(self):
        grayscale = marked_cells(("CAT", "BAT"))
        color = np.repeat(grayscale[..., None], repeats=3, axis=-1)
        neighbors = build_neighbor_map(2, 3)
        neighbors[0, 0] = ((1, 0),)
        result = detect_orientation(color, ["CAT", "BAT"], neighbors, read_marked_cell)
        self.assertIsNotNone(result.winner)
        self.assertEqual(result.winner.correction_degrees_ccw, 0)
        self.assertFalse(result.winner.words[0].found)
        self.assertTrue(result.winner.words[1].found)

    def test_distinct_words_ties_and_zero_matches(self):
        cells = np.full((2, 3, 4, 4), 255, dtype=np.uint8)
        neighbors = build_neighbor_map(2, 3)

        def all_o(_):
            return (Candidate("O", 0.99),)

        tied = detect_orientation(cells, (word for word in ("OO", "oo")), neighbors, all_o)
        self.assertIsNone(tied.winner)
        self.assertEqual([trial.exact_word_count for trial in tied.trials], [1, 1, 1, 1])
        self.assertTrue(all(len(trial.words[0].matches) > 1 for trial in tied.trials))
        absent = detect_orientation(cells, "CAT", neighbors, all_o)
        self.assertIsNone(absent.winner)
        self.assertEqual([trial.exact_word_count for trial in absent.trials], [0, 0, 0, 0])

    def test_rejects_invalid_cell_arrays(self):
        for images in (np.zeros((2, 3)), np.zeros((2, 3, 0, 0), dtype=np.uint8)):
            with self.subTest(shape=images.shape):
                with self.assertRaises(ValueError):
                    detect_orientation(images, ["CAT"], {}, read_marked_cell)

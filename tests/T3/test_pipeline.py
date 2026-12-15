import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.T3.fixtures import build_neighbor_map, load_fixture
from src.T3.orientation import rotate_cell_grid
from src.T3.pipeline import solve_grid
from src.T3.recognition import Candidate


DATA = Path(__file__).resolve().parents[2] / "data" / "T3" / "fixtures"


class PipelineTests(unittest.TestCase):
    def test_exact_anchor_resolves_orientation_before_tolerant_recovery(self):
        source = np.zeros((2, 4, 3, 5), dtype=np.uint8)
        source[:, :, 0, 0] = [[ord(letter) for letter in row] for row in ("CATX", "DOGX")]
        crops = rotate_cell_grid(source, 1)

        def read_cell(image):
            marker = int(image[0, 0])
            if marker == ord("G"):
                return (Candidate("O", 0.71), Candidate("G", 0.70))
            return (Candidate(chr(marker), 0.95),) if marker else ()

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words.txt"
            path.write_text("CAT\nDOG\nZEBRA\n", encoding="utf-8")
            solution = solve_grid(4, 2, crops, path, build_neighbor_map(4, 2), read_cell=read_cell)
        self.assertEqual(solution.correction_degrees_ccw, 270)
        cat, dog, zebra = solution.words
        self.assertEqual((cat.status, dog.status, zebra.status), ("exact", "uncertain", "not_found"))
        self.assertEqual(dog.matches[0].cells, ((3, 1), (2, 1), (1, 1)))
        self.assertEqual(dog.substitutions[0].cell, (1, 1))

    def test_default_reader_accepts_the_neighbor_json_and_reports_paths(self):
        folder = DATA / "computer_vision"
        fixture = load_fixture(folder)
        result = solve_grid(fixture.rows, fixture.cols, fixture.cell_images,
                            fixture.words_path, folder / "neighbors.json")
        self.assertEqual(result.correction_degrees_ccw, 0)
        self.assertEqual(sum(word.found for word in result.words), 8)
        self.assertEqual(next(word for word in result.words if word.word == "ROBOT").status, "not_found")

    def test_unresolved_orientation_keeps_trials_without_word_decisions(self):
        folder = DATA / "computer_vision"
        fixture = load_fixture(folder)
        result = solve_grid(fixture.rows, fixture.cols, fixture.cell_images,
                            fixture.words_path, fixture.neighbors, read_cell=lambda _: ())
        self.assertIsNone(result.correction_degrees_ccw)
        self.assertIsNone(result.words)
        self.assertEqual([trial.exact_word_count for trial in result.orientation.trials], [0, 0, 0, 0])

    def test_rejects_mismatched_cell_or_neighbor_dimensions(self):
        folder = DATA / "computer_vision"
        fixture = load_fixture(folder)
        with self.assertRaisesRegex(ValueError, "Cell images"):
            solve_grid(9, 10, fixture.cell_images, fixture.words_path, fixture.neighbors)
        with self.assertRaisesRegex(ValueError, "neighbor file dimensions"):
            solve_grid(10, 10, fixture.cell_images, fixture.words_path, DATA / "nature" / "neighbors.json")

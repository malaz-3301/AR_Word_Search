import unittest
from pathlib import Path

import cv2
import numpy as np

from src.T3.pipeline import solve_grid
from src.T3.t2_bridge import prepare_t2_grid
from src.T3.word_search import load_words, search_exact


ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "data/T2/T01/perspective_data.npz"
FRAME = ROOT / "data/snapshots/live_testing/run_20261215_104936/T01_baseline_front.jpg"
CV_FIXTURE = ROOT / "data/T3/fixtures/computer_vision"


class T2BridgeTests(unittest.TestCase):
    def test_t01_geometry_produces_the_expected_t3_paths(self):
        image = cv2.imdecode(np.frombuffer(FRAME.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        grid = prepare_t2_grid(image, GEOMETRY)
        self.assertEqual(grid.cell_images.shape, (10, 10, 48, 48))
        self.assertEqual(sum(map(len, grid.neighbors.values())), 684)
        words = CV_FIXTURE / "words.txt"
        result = solve_grid(grid.rows, grid.cols, grid.cell_images, words, grid.neighbors)
        labels = (CV_FIXTURE / "ground_truth.txt").read_text(encoding="utf-8").splitlines()
        reference = search_exact(labels, load_words(words), grid.neighbors)
        self.assertEqual(result.correction_degrees_ccw, 0)
        self.assertEqual(
            [(word.word, word.matches) for word in result.words],
            [(word.word, word.matches) for word in reference],
        )

    def test_already_warped_input_checks_dimensions(self):
        with self.assertRaisesRegex(ValueError, "Warped image"):
            prepare_t2_grid(np.zeros((48, 48), dtype=np.uint8), GEOMETRY, already_warped=True)

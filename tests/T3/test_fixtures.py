import json
import unittest
from pathlib import Path

import numpy as np

from src.T3.fixtures import build_neighbor_map, load_fixture


DATA = Path(__file__).resolve().parents[2] / "data" / "T3"


class FixtureTests(unittest.TestCase):
    def test_corner_edge_and_interior_neighbors(self):
        neighbors = build_neighbor_map(3, 4)
        self.assertEqual(neighbors[0, 0], ((0, 1), (1, 0), (1, 1)))
        self.assertEqual(len(neighbors[0, 1]), 5)
        self.assertEqual(len(neighbors[1, 1]), 8)

    def test_saved_fixtures_match_their_annotations(self):
        sheets = json.loads((DATA / "sheets.json").read_text(encoding="utf-8"))
        for name, sheet in sheets.items():
            with self.subTest(sheet=name):
                directory = DATA / "fixtures" / name
                fixture = load_fixture(directory)
                expected_shape = (sheet["rows"], sheet["cols"], 48, 48)
                self.assertEqual(fixture.cell_images.shape, expected_shape)
                self.assertTrue((np.ptp(fixture.cell_images, axis=(2, 3)) > 0).all())
                labels = (directory / "ground_truth.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(labels), fixture.rows)
                for row in labels:
                    self.assertRegex(row, rf"^[A-Z]{{{fixture.cols}}}$")

                words = fixture.words_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(words), 10)
                self.assertEqual(len(set(words)), len(words))
                lines = []
                for (row, col), neighbors in fixture.neighbors.items():
                    for next_row, next_col in neighbors:
                        dr, dc = next_row - row, next_col - col
                        letters = []
                        r, c = row, col
                        while 0 <= r < fixture.rows and 0 <= c < fixture.cols:
                            letters.append(labels[r][c])
                            r, c = r + dr, c + dc
                        lines.append("".join(letters))
                missing = [word for word in words if not any(line.startswith(word) for line in lines)]
                self.assertCountEqual(missing, sheet["expected_missing"])

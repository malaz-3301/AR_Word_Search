import unittest
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from src.T3.fixtures import load_fixture
from src.T3.recognition import LetterReader, lower_stroke_fraction, read_cell
from src.T3.templates import (
    BANK_FILENAME,
    GLYPH_MARGIN,
    build_template_bank,
    load_template_bank,
)


DATA = Path(__file__).resolve().parents[2] / "data" / "T3"


class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = load_template_bank(DATA / "templates" / BANK_FILENAME)

    def test_four_fonts_cover_the_alphabet_without_clipping(self):
        for bank in (self.bank, build_template_bank(DATA / "fonts")):
            self.assertEqual(bank.shape, (4, 26, 32, 32))
            self.assertTrue(np.all(bank.any(axis=(-2, -1))))
            self.assertFalse(bank[..., :GLYPH_MARGIN, :].any())
            self.assertFalse(bank[..., -GLYPH_MARGIN:, :].any())
            self.assertFalse(bank[..., :, :GLYPH_MARGIN].any())
            self.assertFalse(bank[..., :, -GLYPH_MARGIN:].any())
            self.assertTrue(all(len({glyph.tobytes() for glyph in font}) == 26 for font in bank))

    def test_reader_ranks_distinct_letters(self):
        index = ascii_uppercase.index("Q")
        cell = 255 - np.pad(self.bank[0, index], 8)
        candidates = read_cell(cell, self.bank)
        self.assertEqual(len({candidate.letter for candidate in candidates}), 3)
        self.assertEqual(candidates[0].letter, "Q")
        self.assertGreaterEqual(candidates[0].score, candidates[1].score)
        self.assertGreaterEqual(candidates[1].score, candidates[2].score)
        self.assertEqual(read_cell(np.full((48, 48), 255, dtype=np.uint8), self.bank), ())

    def test_lower_strokes_distinguish_the_p_and_r_templates(self):
        p = self.bank[0, ascii_uppercase.index("P")] >= 128
        r = self.bank[0, ascii_uppercase.index("R")] >= 128
        self.assertGreater(lower_stroke_fraction(r), lower_stroke_fraction(p))

    def test_chamfer_recovers_a_printed_r_from_card_games(self):
        fixture = load_fixture(DATA / "fixtures" / "card_games")
        cell = fixture.cell_images[0, 12]
        self.assertEqual(read_cell(cell, self.bank)[0].letter, "P")
        candidates = LetterReader(self.bank, method="chamfer").read(cell)
        self.assertEqual(candidates[0].letter, "R")
        self.assertEqual(len({candidate.letter for candidate in candidates}), 3)

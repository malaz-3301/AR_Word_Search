import unittest
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from src.T3.recognition import read_cell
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

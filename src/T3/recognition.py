"""Baseline reader for comparing a cell with the T3 template bank."""

from dataclasses import dataclass
from string import ascii_uppercase

import cv2
import numpy as np

from .templates import normalize_glyph


@dataclass(frozen=True)
class Candidate:
    letter: str
    score: float


def isolate_letter(cell: np.ndarray) -> np.ndarray | None:
    """Extract the largest central component from a grayscale cell."""
    _, ink = cv2.threshold(cell, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = cell.shape
    best_label = None
    best_area = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        center_x, center_y = x + w / 2, y + h / 2
        centered_x = width / 4 <= center_x <= 3 * width / 4
        centered_y = height / 4 <= center_y <= 3 * height / 4
        if not (centered_x and centered_y):
            continue
        if w >= width - 1 or h >= height - 1:
            continue
        if area > best_area:
            best_area = area
            best_label = label
    if best_label is None:
        return None
    return (labels == best_label).astype(np.uint8) * 255


def read_cell(cell: np.ndarray, bank: np.ndarray) -> tuple[Candidate, ...]:
    """Return up to three distinct letters ranked by normalized correlation."""
    foreground = isolate_letter(cell)
    if foreground is None:
        return ()
    glyph = normalize_glyph(foreground)
    candidates = []
    for letter, font_templates in zip(ascii_uppercase, bank.swapaxes(0, 1)):
        score = max(
            float(cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)[0, 0])
            for template in font_templates
        )
        candidates.append(Candidate(letter, score))
    return tuple(sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:3])

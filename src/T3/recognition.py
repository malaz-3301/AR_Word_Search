"""Isolate cell glyphs and rank letters against the T3 template bank."""

from dataclasses import dataclass
from string import ascii_uppercase

import cv2
import numpy as np

from .templates import TEMPLATE_SIZE, normalize_glyph


@dataclass(frozen=True)
class Candidate:
    letter: str
    score: float


def isolate_letter(cell: np.ndarray, threshold: str = "otsu") -> np.ndarray | None:
    """Extract the largest central component from a grayscale cell."""
    if threshold == "clahe_otsu":
        cell = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cell)
    if threshold == "adaptive":
        block_size = min(25, min(cell.shape))
        if block_size % 2 == 0:
            block_size -= 1
        block_size = max(3, block_size)
        ink = cv2.adaptiveThreshold(
            cell, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 7,
        )
    else:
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


def lower_stroke_fraction(ink: np.ndarray) -> float:
    """Fraction of rows in the lower third that cross two or more ink strokes."""
    _, y, _, height = cv2.boundingRect(ink.astype(np.uint8))
    lower = ink[y + (2 * height) // 3:y + height]
    previous = np.pad(lower[:, :-1], ((0, 0), (1, 0)))
    return float(np.mean(np.count_nonzero(lower & ~previous, axis=1) >= 2))


def _distance_to_ink(ink: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


class LetterReader:
    """Reuse a template bank and its cached features across multiple cells."""

    def __init__(self, bank: np.ndarray, *, threshold: str = "otsu", method: str = "ncc"):
        if threshold not in ("otsu", "adaptive", "clahe_otsu"):
            raise ValueError(f"Unknown threshold: {threshold}")
        if method not in ("ncc", "iou", "chamfer", "ncc_strokes"):
            raise ValueError(f"Unknown matching method: {method}")
        self.threshold = threshold
        self.method = method
        self.templates = bank.reshape(-1, TEMPLATE_SIZE, TEMPLATE_SIZE)
        if method != "ncc":
            self.template_ink = self.templates >= 128
            self.template_areas = self.template_ink.sum(axis=(1, 2))
        if method == "chamfer":
            self.template_distances = np.stack([_distance_to_ink(ink) for ink in self.template_ink])
        elif method == "ncc_strokes":
            self.template_strokes = np.array([lower_stroke_fraction(ink) for ink in self.template_ink])

    def _scores(self, glyph: np.ndarray) -> np.ndarray:
        ink = glyph >= 128
        if self.method == "chamfer":
            glyph_distance = _distance_to_ink(ink)
            forward = self.template_distances[:, ink].mean(axis=1)
            reverse = (glyph_distance * self.template_ink).sum(axis=(1, 2)) / self.template_areas
            mean_distance = (forward + reverse) / 2
            return 1 / (1 + mean_distance)
        if self.method == "iou":
            shared = np.count_nonzero(self.template_ink & ink, axis=(1, 2))
            return shared / (self.template_areas + ink.sum() - shared)
        correlation = np.array([
            cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)[0, 0]
            for template in self.templates
        ])
        if self.method == "ncc_strokes":
            shape = 1 - np.abs(lower_stroke_fraction(ink) - self.template_strokes)
            return 0.9 * correlation + 0.1 * shape
        return correlation

    def read(self, cell: np.ndarray) -> tuple[Candidate, ...]:
        """Return up to three distinct letters ranked by the chosen method."""
        foreground = isolate_letter(cell, self.threshold)
        if foreground is None:
            return ()
        glyph = normalize_glyph(foreground)
        if not (glyph >= 128).any():
            return ()
        scores = self._scores(glyph).reshape(-1, len(ascii_uppercase)).max(axis=0)
        ranked = np.argsort(-scores, kind="stable")[:3]
        return tuple(
            Candidate(ascii_uppercase[index], float(scores[index]))
            for index in ranked
        )


def read_cell(cell: np.ndarray, bank: np.ndarray) -> tuple[Candidate, ...]:
    """Read with the original Otsu and normalized-correlation baseline."""
    return LetterReader(bank).read(cell)

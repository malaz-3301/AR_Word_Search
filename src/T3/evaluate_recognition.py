"""Reproduce the T3 reader comparison on the development fixtures."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from string import ascii_uppercase
from time import perf_counter_ns

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fixtures import load_fixture
from .recognition import Candidate, LetterReader, isolate_letter
from .templates import BANK_FILENAME, load_template_bank, normalize_glyph


EXPERIMENTS = (
    ("otsu", "ncc"),
    ("adaptive", "ncc"),
    ("clahe_otsu", "ncc"),
    ("otsu", "iou"),
    ("otsu", "ncc_strokes"),
    ("otsu", "chamfer"),
    ("adaptive", "chamfer"),
    ("clahe_otsu", "chamfer"),
)
BASELINE = ("otsu", "ncc")
CHAMFER = ("otsu", "chamfer")
REVIEW_CASES = (
    ("card_games", 0, 12),
    ("card_games", 0, 4),
    ("nature", 5, 8),
    ("card_games", 6, 14),
    ("card_games", 11, 9),
    ("nature", 6, 6),
)


@dataclass(frozen=True)
class LabeledCell:
    sheet: str
    row: int
    col: int
    letter: str
    image: np.ndarray


@dataclass(frozen=True)
class Reading:
    cell: LabeledCell
    candidates: tuple[Candidate, ...]
    duration_ms: float

    @property
    def prediction(self) -> str:
        return self.candidates[0].letter if self.candidates else "unread"


def load_development_cells(data: Path) -> list[LabeledCell]:
    annotations = json.loads((data / "sheets.json").read_text(encoding="utf-8"))
    cells = []
    for name, sheet in annotations.items():
        if sheet["split"] != "development":
            continue
        directory = data / "fixtures" / name
        fixture = load_fixture(directory)
        grid = (directory / "ground_truth.txt").read_text(encoding="utf-8").splitlines()
        for row, col in np.ndindex(fixture.rows, fixture.cols):
            cells.append(LabeledCell(name, row, col, grid[row][col], fixture.cell_images[row, col]))
    return cells


def evaluate(cells: list[LabeledCell], bank: np.ndarray, threshold: str, method: str) -> list[Reading]:
    reader = LetterReader(bank, threshold=threshold, method=method)
    if cells:
        reader.read(cells[0].image)
    readings = []
    for cell in cells:
        started = perf_counter_ns()
        candidates = reader.read(cell.image)
        elapsed_ms = (perf_counter_ns() - started) / 1_000_000
        readings.append(Reading(cell, candidates, elapsed_ms))
    return readings


def summarize(readings: list[Reading]) -> dict:
    return {
        "cells": len(readings),
        "top1": sum(item.prediction == item.cell.letter for item in readings),
        "top3": sum(any(c.letter == item.cell.letter for c in item.candidates) for item in readings),
        "unread": sum(item.prediction == "unread" for item in readings),
        "median_ms": round(median(item.duration_ms for item in readings), 3),
    }


def confusion_counts(readings: list[Reading]) -> Counter:
    return Counter((item.cell.letter, item.prediction) for item in readings)


def save_confusion_plot(results: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    predicted = [*ascii_uppercase, "∅"]
    counts_by_method = {key: confusion_counts(results[key]) for key in (BASELINE, CHAMFER)}
    max_count = max(max(counts.values()) for counts in counts_by_method.values())
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), layout="constrained")
    for axis, key, title in zip(axes, (BASELINE, CHAMFER), ("Otsu + NCC baseline", "Otsu + Chamfer")):
        counts = counts_by_method[key]
        values = np.asarray([
            [counts[actual, "unread" if label == "∅" else label] for label in predicted]
            for actual in ascii_uppercase
        ])
        errors = sum(item.prediction != item.cell.letter for item in results[key])
        image = axis.imshow(np.ma.masked_equal(values, 0), cmap="Blues", norm=LogNorm(vmin=1, vmax=max_count))
        for row, col in zip(*np.nonzero(values)):
            count = values[row, col]
            axis.text(col, row, str(count), ha="center", va="center", fontsize=7,
                      color="white" if count >= 12 else ("#263347" if row == col else "#a62727"))
        axis.set(xticks=range(len(predicted)), xticklabels=predicted,
                 yticks=range(26), yticklabels=list(ascii_uppercase),
                 xlabel="Predicted letter", ylabel="Ground-truth letter", title=f"{title}  |  {errors} errors")
        axis.tick_params(length=0, labelsize=8)
    fig.suptitle(f"T3 letter recognition on {len(results[BASELINE])} development cells",
                 fontsize=17, fontweight="bold")
    fig.colorbar(image, ax=axes, fraction=0.018, label="Cell count")
    fig.savefig(output, dpi=145)
    plt.close(fig)


def save_error_review(baseline: list[Reading], contender: list[Reading], data: Path, output: Path) -> None:
    pairs = {
        (before.cell.sheet, before.cell.row, before.cell.col): (before, after)
        for before, after in zip(baseline, contender, strict=True)
    }
    font_dir = data / "fonts"
    title = ImageFont.truetype(str(font_dir / "LiberationSans-Bold.ttf"), size=25)
    regular = ImageFont.truetype(str(font_dir / "Lato-Regular.ttf"), size=16)
    panel_width, panel_height = 445, 178
    canvas = Image.new("RGB", (911, 605), "#f2f5f8")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), "T3 error review", font=title, fill="#192735")
    draw.text((12, 44), "Original crop, isolated glyph, and the two rankings. Rows and columns start at 1.",
              font=regular, fill="#344558")
    for index, key in enumerate(REVIEW_CASES):
        before, after = pairs[key]
        cell = before.cell
        x = 10 + (panel_width + 1) * (index % 2)
        y = 69 + (panel_height + 1) * (index // 2)
        draw.rounded_rectangle((x, y, x + panel_width - 8, y + panel_height - 7), 8, fill="white")
        label = f"{cell.sheet.replace('_', ' ').title()} · Row {cell.row + 1}, column {cell.col + 1} · {cell.letter}"
        draw.text((x + 12, y + 9), label, font=regular, fill="#192735")
        normalized = normalize_glyph(isolate_letter(cell.image))
        for offset, image, caption in ((12, cell.image, "Original"), (107, 255 - normalized, "Isolated")):
            preview = Image.fromarray(image).resize((82, 82), Image.Resampling.NEAREST)
            canvas.paste(preview, (x + offset, y + 35))
            draw.text((x + offset, y + 121), caption, font=regular, fill="#344558")
        for offset, reading, label in ((36, before, "NCC"), (91, after, "Chamfer")):
            draw.text((x + 205, y + offset), label, font=regular, fill="#344558")
            letters = "   ".join(f"{c.letter} {c.score:.2f}" for c in reading.candidates)
            draw.text((x + 205, y + offset + 22), letters, font=regular,
                      fill="#176343" if reading.prediction == cell.letter else "#a62727")
    canvas.save(output)


def save_metrics(results: dict, output: Path) -> None:
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["threshold", "method", "sheet", "cells", "top1", "top3", "unread", "median_ms"],
            lineterminator="\n",
        )
        writer.writeheader()
        for (threshold, method), readings in results.items():
            groups = {"all_development": readings}
            for name in dict.fromkeys(item.cell.sheet for item in readings):
                groups[name] = [item for item in readings if item.cell.sheet == name]
            for name, group in groups.items():
                writer.writerow(dict(threshold=threshold, method=method, sheet=name, **summarize(group)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/T3"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/T3"))
    args = parser.parse_args()
    bank = load_template_bank(args.data_dir / "templates" / BANK_FILENAME)
    samples = load_development_cells(args.data_dir)
    results = {key: evaluate(samples, bank, *key) for key in EXPERIMENTS}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    save_metrics(results, out / "recognition_comparison.csv")
    save_confusion_plot(results, out / "recognition_confusion.png")
    save_error_review(results[BASELINE], results[CHAMFER], args.data_dir, out / "recognition_error_review.png")
    for key, readings in results.items():
        print(*key, summarize(readings))
    errors = [item for item in results[CHAMFER] if item.prediction != item.cell.letter]
    for item in errors:
        print(item.cell.sheet, item.cell.row + 1, item.cell.col + 1, item.cell.letter, item.prediction)


if __name__ == "__main__":
    main()

"""Build T3 fixtures from manually annotated photos of printed puzzles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .fixtures import build_neighbor_map


def sample_crops(crops: np.ndarray, sampled_size: int) -> np.ndarray:
    """Simulate lower resolution and restore the original crop dimensions."""
    rows, cols, height, width = crops.shape
    if height == width == sampled_size:
        return crops
    sampled = []
    for cell in crops.reshape(-1, height, width):
        small = cv2.resize(cell, (sampled_size, sampled_size), interpolation=cv2.INTER_AREA)
        sampled.append(cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC))
    return np.stack(sampled).reshape(rows, cols, height, width)


def crop_cells(
    source: Path,
    corners: list[list[int]],
    turns: int,
    rows: int,
    cols: int,
    cell_size: int,
) -> np.ndarray:
    encoded = np.frombuffer(source.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode {source}")

    # Corners are annotated on the upright photo in TL, TR, BR, BL order.
    upright = np.ascontiguousarray(np.rot90(image, turns))
    width, height = cols * cell_size, rows * cell_size
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(np.float32(corners), target)
    rectified = cv2.warpPerspective(upright, transform, (width, height))
    tiles = rectified.reshape(rows, cell_size, cols, cell_size).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tiles)


def prepare_fixtures(data_dir: Path, output_dir: Path, cell_size: int) -> None:
    if cell_size <= 1:
        raise ValueError("cell_size must be greater than 1")
    annotations = json.loads((data_dir / "sheets.json").read_text(encoding="utf-8"))
    for name, sheet in annotations.items():
        rows, cols = sheet["rows"], sheet["cols"]
        cells = crop_cells(
            data_dir / "raw" / f"{name}.webp",
            sheet["cell_grid_corners"],
            sheet["quarter_turns_ccw"],
            rows,
            cols,
            cell_size,
        )
        destination = output_dir / name
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / "cells.npz", cell_images=cells)
        neighbors = build_neighbor_map(rows, cols)
        metadata = {
            "rows": rows,
            "cols": cols,
            "neighbors": {f"{r},{c}": adjacent for (r, c), adjacent in neighbors.items()},
        }
        (destination / "neighbors.json").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        for filename in ("words.txt", "ground_truth.txt"):
            source = data_dir / "fixtures" / name / filename
            target = destination / filename
            if source.resolve() != target.resolve():
                target.write_bytes(source.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/T3"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cell-size", type=int, default=48)
    args = parser.parse_args()
    output_dir = args.output_dir or args.data_dir / "fixtures"
    prepare_fixtures(args.data_dir, output_dir, args.cell_size)


if __name__ == "__main__":
    main()

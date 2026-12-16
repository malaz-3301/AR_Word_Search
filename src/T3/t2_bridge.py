"""Build T3 input from a T2 perspective export and its corresponding image."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .fixtures import NeighborMap, build_neighbor_map
from .pipeline import solve_grid


@dataclass(frozen=True)
class T2Grid:
    rows: int
    cols: int
    cell_images: np.ndarray
    neighbors: NeighborMap


def _pixel_edges(values: np.ndarray, count: int, limit: int, axis: str) -> np.ndarray:
    if values.shape != (count + 1,) or not np.isfinite(values).all():
        raise ValueError(f"T2 needs {count + 1} finite {axis} boundaries")
    bounds = np.rint(values).astype(int)
    if bounds[0] < 0 or bounds[-1] > limit or np.any(np.diff(bounds) <= 0):
        raise ValueError(f"T2 {axis} boundaries must define non-empty cells inside the warp")
    return bounds


def prepare_t2_grid(
    image: np.ndarray,
    geometry_path: str | Path,
    *,
    already_warped: bool = False,
) -> T2Grid:
    """Crop 48 × 48 grayscale cells using T2's saved, possibly uneven boundaries."""
    with np.load(geometry_path, allow_pickle=False) as export:
        rows, cols = int(export["grid_rows"]), int(export["grid_columns"])
        width, height = int(export["warp_width"]), int(export["warp_height"])
        if min(rows, cols, width, height) <= 0:
            raise ValueError("T2 grid and warp dimensions must be positive")
        y = _pixel_edges(export["row_boundaries"], rows, height, "row")
        x = _pixel_edges(export["column_boundaries"], cols, width, "column")
        homography = export["homography_matrix"] if not already_warped else None

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Expected a grayscale or BGR frame")
    if gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a non-empty uint8 frame")

    if already_warped:
        if gray.shape != (height, width):
            raise ValueError(f"Warped image must have shape {(height, width)}")
        warped = gray
    else:
        if homography.shape != (3, 3) or not np.isfinite(homography).all():
            raise ValueError("T2 homography must be a finite 3 × 3 matrix")
        warped = cv2.warpPerspective(gray, homography, (width, height))

    cells = np.empty((rows, cols, 48, 48), dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            crop = warped[y[row]:y[row + 1], x[col]:x[col + 1]]
            method = cv2.INTER_AREA if min(crop.shape) >= 48 else cv2.INTER_CUBIC
            cells[row, col] = cv2.resize(crop, (48, 48), interpolation=method)
    return T2Grid(rows, cols, cells, build_neighbor_map(rows, cols))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frame", type=Path, help="Original source frame used by T2")
    source.add_argument("--warped", type=Path, help="Unannotated warped_color.png from the same T2 export")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    args = parser.parse_args()

    path = args.frame or args.warped
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not decode {path}")
    grid = prepare_t2_grid(image, args.geometry, already_warped=args.warped is not None)
    solution = solve_grid(grid.rows, grid.cols, grid.cell_images, args.words, grid.neighbors)
    print(json.dumps({
        "cell_images_shape": grid.cell_images.shape,
        "correction_degrees_ccw": solution.correction_degrees_ccw,
        "exact_word_counts": {
            trial.correction_degrees_ccw: trial.exact_word_count for trial in solution.orientation.trials
        },
        "words": None if solution.words is None else [asdict(word) for word in solution.words],
    }, indent=2))


if __name__ == "__main__":
    main()

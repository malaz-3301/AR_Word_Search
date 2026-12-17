# T2 export and T3 integration

The supplied T1/T2 notebook saves grid geometry, images and neighbor
information. `real_world_cell_maps[scenario_id]` stores each cell's
coordinates and bounds. `real_world_neighbor_maps[scenario_id]` stores
the eight directional neighbors. The example `T01/perspective_data.npz`
contains the homography, dimensions and row/column boundaries.

## Run T3 from the saved T2 exports

The repository includes T01–T10 in `outputs/t2/real_world_geometry/`.
Open `notebooks/T3/02_Word_Search_and_Orientation.ipynb` and run the
Option 2 cell. Set `scenario_id` to choose a scenario. The default words
are in `data/T3/fixtures/computer_vision/words.txt`; change `words_file`
when using another sheet. No separate `words.txt` at the root is needed.

From the repository root, the equivalent command for T01 is:

```text
python -m src.T3.t2_bridge --warped outputs/t2/real_world_geometry/T01/warped_color.png --geometry outputs/t2/real_world_geometry/T01/perspective_data.npz --words data/T3/fixtures/computer_vision/words.txt
```

Use the image and geometry from the same scenario. T3 reads these exports
without modifying them. A new T2 run is only needed for a new capture.

## Run the archived T01 source-frame example

Run this command from the repository root with the usual T3 dependencies.

```text
python -m src.T3.t2_bridge --frame data/snapshots/live_testing/run_20261215_104936/T01_baseline_front.jpg --geometry data/T2/T01/perspective_data.npz --words data/T3/fixtures/computer_vision/words.txt
```

For another T2 scenario, use the matching frame and geometry. If T2 already
saved an unannotated `warped_color.png`, pass `--warped` with that file.
`prepare_t2_grid` applies the stored crop boundaries, returns a rectangular
array of grayscale cell images, and recreates the standard eight-neighbor
map. The example produces a `(10, 10, 48, 48)` array, 684 directed neighbor
links and eight exact words with matching reference paths. `ROBOT` and
`ZEBRA` are absent in the supplied test grid.

## Open the original executed notebook

The 17 MB source notebook is stored losslessly in `notebook_parts/`.
Reconstruct it from the repository root with standard Python.

```bash
python -m src.T3.restore_t2_notebook
```

Open `notebooks/T2/T1_Video_Pipeline.ipynb` in Jupyter. Its 98 cells,
93 saved output objects, and execution metadata match the supplied
notebook byte for byte. Historical outputs and some code cells reference
the machine used for the original run.

# Graintools guide

This guide walks through the grain segmentation pipeline provided by
**graintools**. It covers how to simulate a synthetic dataset and how to
run the segmentation on it. All code snippets can be copied into a script
or notebook.

## Installation

```bash
pip install .            # core dependencies only
pip install ".[full]"    # includes lauetools (needed for simulation)
```

## 1. Simulating a dataset

The `graintools.simulation` module can generate a synthetic polycrystalline
sample with known grains, simulate their Laue patterns, and produce a
dataset that mirrors what a real raster scan would look like. This is
useful for testing and understanding the segmentation.

> **Note:** The simulation module depends on
> [LaueTools](https://github.com/BM32ESRF/lauetools/). Install with
> `pip install ".[full]"`.

### 1.1 Create the canvas

A `Dataset` object defines the scanned area and scan grid. Positions are
in micrometres.

```python
from graintools.simulation import Dataset

# 40x40 um area, 0.5 um step -> 81x81 = 6561 scan points
data = Dataset((0, 0), (40, 40), (0.5, 0.5))
print(f"Grid shape: {data.shape}, total images: {data.length}")
```

### 1.2 Generate grains

`generate_grains()` fills the canvas with blob-shaped grains. You can
pass explicit `centers` and `radii`, or let the method choose
automatically.

```python
import numpy as np
np.random.seed(42)

data.generate_grains()
print(f"Generated {len(data.grains)} grains")

# Visualise the grain map
data.grain_map
```

Each grain is a `Grain` object with a `center`, `radius`, and a
`contour` built from cubic Bezier curves by `draw_contour()`.

### 1.3 Simulate Laue patterns

`simulate()` assigns a random crystal orientation to each grain and
computes the diffraction peaks at every scan point using LaueTools.

```python
data.simulate("3H-SiC", [80, 1009, 1008, 0, 0])
```

After this call, `data.spots` is a `list[np.ndarray]` where
`data.spots[i]` contains the peak positions (X, Y on the detector)
recorded at scan point `i`. This list is the starting point of the
segmentation.

### 1.4 Explore the dataset interactively

In a Jupyter notebook with `%matplotlib widget`:

```python
%matplotlib widget
data.navigate()
```

This shows the scan grid on the left and the Laue pattern at the
selected position on the right.

---

## 2. Segmentation

The segmentation determines which diffraction peaks belong to which
grain. The idea is:

1. **LUT** -- Find representative peak positions on the detector by
   merging nearby peaks across the whole dataset.
2. **Tracking** -- For each LUT entry, find in which images it appears
   and record the peak properties. The result is one *spot family* per
   LUT entry.
3. **Appearance maps** -- Convert each spot family into a binary 2D map
   over the scan grid, showing *where* that peak was observed. Clean
   each map with connected component analysis (CCA).
4. **Matching** -- Group appearance maps by cosine similarity. Maps that
   look alike belong to the same grain.
5. **Result assembly** -- For each grain, combine its spot families into
   a spatial contour and an average diffraction pattern.

### 2.1 Using the `Segmenter` class

The `Segmenter` class runs the full pipeline and keeps intermediate
results as attributes.

```python
from graintools.segmentation import Segmenter

seg = Segmenter(
    data.spots,
    shape=data.shape,
    workers=4,      # number of parallel processes
    quiet=False      # set True to suppress progress bars
)

# Step 1: Build the look-up table
seg.build_lut(tol=1.0)
print(f"LUT entries: {len(seg.LUT)}")

# Step 2: Track peaks across images
seg.track(tol=1.5)

# Step 3: Build appearance maps + CCA
seg.build_amaps()

# Step 4: Match appearance maps
seg.match(threshold=0.85)
print(f"Clusters found: {len(seg.matching_indices)}")

# Step 5: Assemble result
seg.build_result(keep_largest_cc=True)
print(f"Grains found: {len(seg.result)}")

# Save to HDF5
seg.save("result.h5")
```

### 2.2 Loading results

```python
result = Segmenter.load("result.h5")

# result is a list of (contour, pattern) tuples
contour, pattern = result[0]
# contour: binary array of shape (num_rows, num_cols)
# pattern: array of shape (K, 2) with average (X, Y) positions
```

### 2.3 Visualising results

```python
import matplotlib.pyplot as plt

# Grain contours
fig, axes = plt.subplots(10, 10, figsize=(11, 11))
for ax, (contour, _) in zip(axes.flat, seg.result):
    ax.imshow(contour, cmap="binary")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Reconstructed grain contours")
fig.tight_layout()

# Laue patterns
fig, axes = plt.subplots(10, 10, figsize=(11, 11))
for ax, (_, pattern) in zip(axes.flat, seg.result):
    ax.scatter(*pattern.T, color="dodgerblue", s=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.invert_yaxis()
fig.suptitle("Reconstructed Laue patterns")
fig.tight_layout()
```

---

## 3. Using the lower-level API

Each pipeline step is also available as a standalone function. This is
useful when you want finer control or want to inspect intermediate
results.

```python
from graintools import segmentation

# LUT
LUT = segmentation.buildLUT(data.spots, shape=data.shape, tol=1.0, workers=4)

# Tracking
spot_families = segmentation.track_positions(data.spots, LUT, tol=1.5, workers=4)

# Appearance maps
amaps = []
for family in spot_families:
    amap = segmentation.to_binary_image(family[:, 0], shape=data.shape)
    amap = segmentation.get_largest_cc(amap)
    amaps.append(amap)

# Matching
matching_indices = segmentation.find_matches(amaps, threshold=0.85)

# Result
result = segmentation.result.build(
    spot_families, matching_indices, shape=data.shape, workers=4
)

# Save / load
segmentation.result.write_toh5("result.h5", result)
loaded = segmentation.result.read_fromh5("result.h5")
```

---

## 4. CLI for batch jobs

A command-line entrypoint is provided for running the pipeline on a
cluster (e.g. SLURM). It accepts two input formats:

```bash
# From a pickle file containing a list[np.ndarray]
graintools-segment --dataset peaks.pkl --shape 81 81 --output result.h5

# From a directory of .dat files (LaueTools PeakSearch output)
graintools-segment --datdir /path/to/datfiles --shape 81 81 --output result.h5
```

All pipeline parameters are exposed as flags:

```bash
graintools-segment --dataset peaks.pkl --shape 81 81 \
    --tol-lut 3.0 --tol-track 4.0 --threshold 0.85 \
    --workers 192 --quiet --verbose --output result.h5
```

- `--quiet` suppresses progress bars (recommended for batch jobs).
- `--verbose` prints timing and data size information for each step.

Run `graintools-segment --help` for the full list of options.

---

## 5. Parameter guidance

| Parameter     | Typical range | Description |
|---------------|---------------|-------------|
| `tol` (LUT)   | 1 -- 5 px     | Merge distance for building the look-up table. Should cover the spread of a peak cluster on the detector. |
| `tol` (track)  | 1 -- 5 px     | Search radius for tracking. Usually slightly larger than the LUT tolerance. |
| `threshold`    | 0.7 -- 0.95   | Cosine similarity threshold for matching appearance maps. Lower values merge more aggressively. |
| `workers`      | 1 -- N_cores  | Number of parallel processes. Scale with available CPUs. |

The right tolerances depend on how much the peak positions vary across
the scan. Zooming into the raw peak cloud (overlay all peak lists) helps
estimate the spread of each cluster.

## 6. Output format

Results are stored in an HDF5 file with the following structure:

```
result.h5
├── grain0000/
│   ├── contour   (num_rows, num_cols) uint8
│   └── pattern   (K, M) float64
├── grain0001/
│   ├── contour
│   └── pattern
...
```

- **contour**: binary appearance map of the grain over the scan grid.
- **pattern**: average diffraction pattern. Each row is one reflection.
  Columns match the input peak properties (X, Y, and optionally
  intensity and other fitted parameters).

"""Command-line entrypoint for the graintools segmentation pipeline.

Usage examples:

    # From a pickle file containing a list[np.ndarray]
    graintools-segment --dataset peaks.pkl --shape 101 101 --output result.h5

    # From a directory of .dat files (LaueTools PeakSearch output)
    graintools-segment --datdir /path/to/datfiles --shape 101 101 --output result.h5

    # With custom tolerances and SLURM-friendly settings
    graintools-segment --dataset peaks.pkl --shape 101 101 \\
        --tol-lut 3.0 --tol-track 4.0 --threshold 0.85 \\
        --workers 192 --quiet --output result.h5
"""

import argparse
import glob
import os
import pickle
import time

import numpy as np

from .segmentation import Segmenter


def load_dataset_pickle(path):
    """Load a dataset from a pickle file.

    The file is expected to contain a list[np.ndarray], one array per
    scan image, as produced by the peak search stage.

    Args:
        path (str): Path to the .pkl file.

    Returns:
        list[np.ndarray]: The dataset.
    """
    with open(path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset


def load_dataset_datdir(directory, num_images):
    """Load a dataset from a directory of .dat files.

    Each file is a LaueTools PeakSearch output with a one-line header,
    readable with numpy.loadtxt(skiprows=1). Files are expected to be
    named img_0000.dat, img_0001.dat, etc.

    Args:
        directory  (str): Path to the directory containing .dat files.
        num_images (int): Expected number of images (must match the
                          scan grid shape).

    Returns:
        list[np.ndarray]: The dataset.

    Raises:
        FileNotFoundError: If an expected .dat file is missing.
    """
    dataset = []
    for i in range(num_images):
        filename = f"img_{i:0>4d}.dat"
        filepath = os.path.join(directory, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Expected file {filepath} not found. "
                f"Directory contains {len(glob.glob(os.path.join(directory, '*.dat')))} .dat files, "
                f"but {num_images} images are expected from the scan shape."
            )
        peaks = np.loadtxt(filepath, skiprows=1)
        # Handle case where file has only one peak (loadtxt returns 1D)
        if peaks.ndim == 1:
            peaks = peaks.reshape(1, -1)
        dataset.append(peaks)
    return dataset


def main():
    formatter = lambda prog: argparse.RawDescriptionHelpFormatter(
        prog, max_help_position=40
    )
    parser = argparse.ArgumentParser(
        description="Run the graintools grain segmentation pipeline.",
        formatter_class=formatter,
        epilog=__doc__
    )

    # Input: one of --dataset or --datdir is required
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--dataset', type=str, metavar='<path>',
        help='Path to a pickle file containing the dataset (list[np.ndarray]).'
    )
    input_group.add_argument(
        '--datdir', type=str, metavar='<path>',
        help='Path to a directory of .dat files (LaueTools PeakSearch output).'
    )

    # Scan grid
    parser.add_argument(
        '--shape', type=int, nargs=2, required=True,
        metavar=('<rows>', '<cols>'),
        help='Scan grid shape: number of rows and columns.'
    )
    parser.add_argument(
        '--order', type=str, default='C', choices=['C', 'F'],
        help='Scan order: C for row-major, F for column-major. Default: C.'
    )

    # Pipeline parameters
    parser.add_argument(
        '--tol-lut', type=float, default=3.0, metavar='<px>',
        help='LUT construction tolerance in pixels. Default: 3.0.'
    )
    parser.add_argument(
        '--tol-track', type=float, default=4.0, metavar='<px>',
        help='Peak tracking tolerance in pixels. Default: 4.0.'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.85, metavar='<0-1>',
        help='Cosine similarity threshold for matching. Default: 0.85.'
    )
    parser.add_argument(
        '--chunksize-lut', type=int, default=400, metavar='<n>',
        help='Chunk size for LUT construction. Default: 400.'
    )
    parser.add_argument(
        '--chunksize-track', type=int, default=1000, metavar='<n>',
        help='Chunk size for peak tracking. Default: 1000.'
    )
    parser.add_argument(
        '--use-intensity', action='store_true',
        help='Use intensity for disambiguation during tracking.'
    )
    parser.add_argument(
        '--no-cca', action='store_true',
        help='Skip connected component analysis in result assembly.'
    )

    # Execution
    parser.add_argument(
        '--workers', type=int, default=4, metavar='<n>',
        help='Number of parallel worker processes. Default: 4.'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress progress bars (recommended for batch jobs).'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Print timing and data size info for each step.'
    )

    # Output
    parser.add_argument(
        '--output', type=str, default='result.h5', metavar='<path>',
        help='Path for the output HDF5 file. Default: result.h5.'
    )

    args = parser.parse_args()
    shape = tuple(args.shape)
    num_images = shape[0] * shape[1]

    # --- Load dataset ---
    if args.verbose:
        print(f"Scan grid: {shape[0]} x {shape[1]} = {num_images} images")

    t0 = time.time()
    if args.dataset:
        dataset = load_dataset_pickle(args.dataset)
        if args.verbose:
            print(f"Loaded dataset from {args.dataset} "
                  f"({len(dataset)} images, {time.time() - t0:.1f}s)")
    else:
        dataset = load_dataset_datdir(args.datdir, num_images)
        if args.verbose:
            print(f"Loaded dataset from {args.datdir} "
                  f"({len(dataset)} images, {time.time() - t0:.1f}s)")

    if len(dataset) != num_images:
        parser.error(
            f"Dataset has {len(dataset)} images but shape "
            f"{shape[0]}x{shape[1]} = {num_images} expected."
        )

    # --- Run pipeline ---
    seg = Segmenter(dataset, shape=shape, order=args.order,
                    workers=args.workers, quiet=args.quiet)

    def run_step(name, fn):
        t = time.time()
        fn()
        elapsed = time.time() - t
        if args.verbose:
            print(f"  {name}: {elapsed:.1f}s")

    if args.verbose:
        print("Running segmentation pipeline:")

    run_step("LUT construction",
             lambda: seg.build_lut(tol=args.tol_lut, chunksize=args.chunksize_lut))
    if args.verbose:
        print(f"    LUT size: {len(seg.LUT)} entries")

    run_step("Peak tracking",
             lambda: seg.track(tol=args.tol_track, chunksize=args.chunksize_track,
                               use_intensity=args.use_intensity))

    run_step("Appearance maps + CCA", lambda: seg.build_amaps())

    run_step("Appearance map matching",
             lambda: seg.match(threshold=args.threshold))
    if args.verbose:
        print(f"    Clusters: {len(seg.matching_indices)}")

    run_step("Result assembly",
             lambda: seg.build_result(keep_largest_cc=not args.no_cca))
    if args.verbose:
        print(f"    Grains: {len(seg.result)}")

    # --- Save ---
    t = time.time()
    seg.save(args.output)
    if args.verbose:
        print(f"  Saved to {args.output} ({time.time() - t:.1f}s)")
        print(f"Total: {time.time() - t0:.1f}s")

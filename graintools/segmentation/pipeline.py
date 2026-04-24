import numpy as np

from .lut import buildLUT
from .tracking import track_positions
from .amaps import to_binary_image, get_largest_cc
from .matching import find_matches
from .result import build, write_toh5, read_fromh5


class Segmenter:
    """Orchestrates the grain segmentation pipeline.

    Holds the shared configuration (dataset, scan shape, scan order,
    number of workers) and stores intermediate results between steps.
    Each step calls the corresponding library function and saves the
    output as an attribute.

    Typical usage::

        seg = Segmenter(dataset, shape=(101, 101), workers=40)
        seg.build_lut(tol=3.0)
        seg.track(tol=4.0)
        seg.build_amaps()
        seg.match(threshold=0.85)
        seg.build_result()
        seg.save("output.h5")

    Args:
        dataset (list[np.ndarray]): Peak lists for each image in the scan.
            Each array has shape (N_i, >=2), where the first two columns
            are (X, Y) detector coordinates.
        shape        (tuple[int]): Scan grid shape (num_rows, num_cols).
        order  ({'C', 'F'}, optional): Scan order. 'C' for row-major,
            'F' for column-major. Defaults to 'C'.
        workers      (int, optional): Number of parallel workers for
            all pipeline steps. Defaults to 4.
        quiet       (bool, optional): If True, suppress progress bars
            in all steps. Defaults to False.
    """

    def __init__(self, dataset, shape, order='C', workers=4, quiet=False):
        self.dataset = dataset
        self.shape = shape
        self.order = order
        self.workers = workers
        self.quiet = quiet

        # Intermediate results, populated by each step
        self.LUT = None
        self.spot_families = None
        self.amaps = None
        self.matching_indices = None
        self.result = None

    def build_lut(self, tol=3.0, chunksize=400):
        """Build the look-up table of representative peak positions.

        Args:
            tol        (float): Distance threshold for merging peaks.
                                Defaults to 3.0.
            chunksize    (int): Chunk size for parallel processing.
                                Defaults to 400.
        """
        self.LUT = buildLUT(
            self.dataset,
            shape=self.shape,
            tol=tol,
            chunksize=chunksize,
            workers=self.workers,
            quiet=self.quiet
        )

    def track(self, tol=4.0, chunksize=1000, use_intensity=False):
        """Track LUT positions across the dataset to build spot families.

        Requires build_lut() to have been called first.

        Args:
            tol             (float): Search window half-side in pixels.
                                     Defaults to 4.0.
            chunksize         (int): Number of LUT entries per chunk.
                                     Defaults to 1000.
            use_intensity    (bool): Use intensity for disambiguation.
                                     Defaults to False.
        """
        if self.LUT is None:
            raise RuntimeError("LUT not built. Call build_lut() first.")

        self.spot_families = track_positions(
            self.dataset,
            self.LUT,
            tol=tol,
            workers=self.workers,
            chunksize=chunksize,
            use_intensity=use_intensity,
            quiet=self.quiet
        )

    def build_amaps(self):
        """Convert spot families to appearance maps with CCA cleaning.

        For each spot family, builds a binary appearance map over the
        scan grid and retains only the largest connected component.

        Requires track() to have been called first.
        """
        if self.spot_families is None:
            raise RuntimeError(
                "Spot families not built. Call track() first."
            )

        self.amaps = []
        for family in self.spot_families:
            if family is None or family.shape[0] == 0:
                self.amaps.append(np.zeros(self.shape, dtype=np.uint8))
                continue

            image_indices = family[:, 0].astype(int)
            amap = to_binary_image(image_indices, shape=self.shape,
                                   order=self.order)
            amap = get_largest_cc(amap)
            self.amaps.append(amap)

    def match(self, threshold=0.85):
        """Group appearance maps by cosine similarity.

        Requires build_amaps() to have been called first.

        Args:
            threshold (float): Cosine similarity threshold.
                               Defaults to 0.85.
        """
        if self.amaps is None:
            raise RuntimeError(
                "Appearance maps not built. Call build_amaps() first."
            )

        self.matching_indices = find_matches(
            self.amaps,
            threshold=threshold,
            quiet=self.quiet
        )

    def build_result(self, keep_largest_cc=True):
        """Assemble final grain results (contour + pattern).

        Requires match() to have been called first.

        Args:
            keep_largest_cc (bool): Clean spot families before assembling.
                                    Defaults to True.
        """
        if self.matching_indices is None:
            raise RuntimeError(
                "Matching not done. Call match() first."
            )
        if self.spot_families is None:
            raise RuntimeError(
                "Spot families not built. Call track() first."
            )

        self.result = build(
            self.spot_families,
            self.matching_indices,
            shape=self.shape,
            order=self.order,
            keep_largest_cc=keep_largest_cc,
            workers=self.workers
        )

    def save(self, h5path, compression='gzip', compression_opts=4):
        """Save the segmentation result to an HDF5 file.

        Requires build_result() to have been called first.

        Args:
            h5path              (str): Output file path.
            compression         (str): Compression filter. Defaults to 'gzip'.
            compression_opts    (int): Compression level. Defaults to 4.
        """
        if self.result is None:
            raise RuntimeError(
                "Result not built. Call build_result() first."
            )

        write_toh5(h5path, self.result,
                   compression=compression,
                   compression_opts=compression_opts)

    @staticmethod
    def load(h5path):
        """Load a previously saved segmentation result.

        This returns the list of (contour, pattern) tuples directly,
        not a Segmenter instance, since the intermediate pipeline state
        is not stored in the HDF5 file.

        Args:
            h5path (str): Path to the HDF5 file.

        Returns:
            list[tuple[np.ndarray]]: One (contour, pattern) per grain.
        """
        return read_fromh5(h5path)

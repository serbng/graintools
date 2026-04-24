import numpy as np
import multiprocessing as mp
from tqdm.autonotebook import tqdm
from numba.typed import List
from numba import njit

from ..utils import linear_chunks

def to_numba_list(dataset):
    """Convert a Python list of arrays to a numba.typed.List.

    Each array is cast to C-contiguous float64, which is required by
    functions compiled with numba.njit.

    Args:
        dataset (list[np.ndarray]): Peak lists, one per image.

    Returns:
        numba.typed.List[np.ndarray]: The same arrays in a numba-compatible
                                      container.
    """
    numba_list = List()
    for peaklist in dataset:
        numba_list.append(np.ascontiguousarray(peaklist, dtype=np.float64))
    return numba_list

@njit
def track_one_peak(dataset, peak_x, peak_y, tol, use_intensity):
    """Track a single peak position across all images in the dataset.

    For each image, find peaks within a square tolerance window centered on
    (peak_x, peak_y). If multiple candidates are found, select the best one
    using either positional proximity or intensity continuity.

    This function is compiled with numba.njit to speed up the inner loop,
    which runs over every image in the dataset for every LUT entry.

    Args:
        dataset (numba.typed.List[np.ndarray]): Peak lists for each image.
            Each array has columns [X, Y, ...]. If use_intensity is True,
            the third column must contain the intensity.
        peak_x  (np.float64): X-coordinate on the detector to track.
        peak_y  (np.float64): Y-coordinate on the detector to track.
        tol     (np.float64): Half-side of the square search window (pixels).
        use_intensity (bool): If True and multiple peaks fall within the
            tolerance, keep the one whose intensity is closest to the
            previous match. If False, keep the positionally closest one.

    Returns:
        np.ndarray: Array of shape (N, M+1) where N is the number of images
            in which a match was found and M is the number of columns in
            each peak list. Column 0 is the image index; the remaining
            columns are the peak properties from the original data.
    """
    # numba.typed.List of 1D arrays
    # At the end of the function the arrays will be stacked to make a 2D one
    rows = List()
    have_prev = False
    I_prev    = 0.0

    for image_index in range(len(dataset)):
        peaks = dataset[image_index]

        if peaks.shape[0] == 0:
            continue # List is empty, nothing to find

        x_dist = np.abs(peaks[:, 0] - peak_x)
        y_dist = np.abs(peaks[:, 1] - peak_y)
        mask   = (x_dist < tol) & (y_dist < tol)

        if not mask.any():
            continue # Nothing matched, move on

        matching_indices = np.where(mask)[0]

        best_match = matching_indices[0]
        # If I have more than one match
        if matching_indices.size > 1:
            # Choose the closest in intensity
            if use_intensity and have_prev:
                smallest_Idiff = 1.0e300
                for k in matching_indices:
                    Idiff = np.abs(peaks[k, 2] - I_prev)
                    if Idiff < smallest_Idiff:
                        smallest_Idiff = Idiff
                        best_match     = k
            # Choose the closest on the detector
            else:
                smallest_dist = 1.0e300
                for k in matching_indices:
                    dist = x_dist[k] + y_dist[k]
                    if dist < smallest_dist:
                        smallest_dist = dist
                        best_match    = k

        # Build the row of the result
        # [image_index, peak_x, peak_y, I, ... additional peak data]
        M = peaks.shape[1]
        row = np.empty(M+1, dtype=np.float64)
        row[0] = float(image_index) # To be consistent with typing
        for j in range(M):
            row[j + 1] = peaks[best_match, j]
        # Append intermediate result to overall list
        rows.append(row)
        # Update intensity value
        I_prev    = peaks[best_match, 2]
        have_prev = True

    # np.vstack does not work with njit, so we stack manually
    N = len(rows)
    if N == 0:
        M = dataset[0].shape[1]+1
        return np.empty((0, M), dtype=np.float64)

    else:
        M = rows[0].shape[0]
        result = np.empty((N, M), dtype=np.float64)
        for i in range(N):
            result[i, :] = rows[i]
        return result


def _track_chunk(dataset, LUT, chunk_indices, tol, use_intensity):
    """Track a chunk of LUT entries across the dataset.

    For each LUT index in chunk_indices, call track_one_peak and collect
    the result. This function is called inside worker processes.

    Args:
        dataset (numba.typed.List[np.ndarray]): Peak lists (numba-compatible).
        LUT              (np.ndarray): Array of shape (N, 2) with detector
                                       positions to track.
        chunk_indices     (list[int]): Subset of LUT indices to process.
        tol                   (float): Search window half-side (pixels).
        use_intensity          (bool): Disambiguate by intensity if True.

    Returns:
        dict: Mapping from LUT index to the tracking result (np.ndarray).
    """
    result = {}
    for idx in chunk_indices:
        matches = track_one_peak(dataset, LUT[idx, 0], LUT[idx, 1], tol, use_intensity)
        result[idx] = matches
    return result

# Module-level globals shared across worker processes
_NUMBA_DATASET = None
_LUT = None
_TOL = None
_USE_INTENSITY = None

def _init_worker(dataset, LUT, tol, use_intensity):
    """Initialize each worker process with shared data.

    Called once per worker when the multiprocessing Pool starts. Converts
    the dataset to a numba.typed.List and stores all parameters as
    module-level globals so that _worker can access them without
    serialization overhead.

    Args:
        dataset (list[np.ndarray]): The full dataset of peak lists.
        LUT          (np.ndarray): LUT positions to track.
        tol               (float): Search tolerance.
        use_intensity      (bool): Whether to use intensity for disambiguation.
    """
    global _NUMBA_DATASET, _LUT, _TOL, _USE_INTENSITY

    _NUMBA_DATASET = to_numba_list(dataset)
    _LUT    = LUT
    _TOL    = tol
    _USE_INTENSITY = use_intensity

def _worker(chunk_indices):
    """Worker function for the multiprocessing Pool.

    Thin wrapper around _track_chunk that reads shared data from
    module-level globals set by _init_worker.

    Args:
        chunk_indices (list[int]): LUT indices to process in this chunk.

    Returns:
        dict: Mapping from LUT index to tracking result.
    """
    return _track_chunk(
        _NUMBA_DATASET,
        _LUT,
        chunk_indices,
        _TOL,
        _USE_INTENSITY
    )

def track_positions(dataset, LUT, tol, workers=4, chunksize=1000,
                    use_intensity=False, quiet=False):
    """Track all LUT positions across the dataset to build spot families.

    For each entry in the LUT, every image in the dataset is searched for
    a peak within a square tolerance window. The result is a "spot family":
    a record of where and how a reflection appeared across the scan.

    A spot family is an array of shape (N, M+1) where N is the number of
    images in which the peak was found and M is the number of columns in
    each peak list. The first column is the image index::

        spot_family = [[image_index0, x0, y0, I0, ...],
                       [image_index1, x1, y1, I1, ...],
                       ...]

    The LUT is split into chunks and processed in parallel. Each worker
    converts the dataset to a numba.typed.List once at initialization.

    Args:
        dataset (list[np.ndarray]): Peak lists for each image in the scan.
        LUT           (np.ndarray): Array of shape (N, 2) with detector
                                    positions to track, as built by buildLUT.
        tol                (float): Half-side of the square search window
                                    (pixels). Typically slightly larger than
                                    the LUT construction tolerance.
        workers    (int, optional): Number of parallel worker processes.
                                    Defaults to 4.
        chunksize  (int, optional): Number of LUT entries per chunk.
                                    Defaults to 1000.
        use_intensity (bool, optional): When multiple peaks fall within
            tolerance, use intensity continuity to pick the best match.
            If False, the positionally closest peak is kept.
            Defaults to False.
        quiet      (bool, optional): If True, suppress the progress bar.
                                     Defaults to False.

    Returns:
        list[np.ndarray]: One spot family per LUT entry. Each element is
            an array of shape (N_i, M+1), or shape (0, M+1) if the peak
            was never found.
    """
    N       = len(LUT)
    chunks  = linear_chunks(N, chunksize)
    results = [None] * N

    with mp.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(dataset, LUT, tol, use_intensity)) as pool:

        imap = pool.imap_unordered(_worker, chunks)
        iterator = imap if quiet else tqdm(imap, total=len(chunks), desc='Tracking peaks')
        for chunk_result in iterator:
            for peak_idx, arr in chunk_result.items():
                results[peak_idx] = arr

    return results

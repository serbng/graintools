import numpy as np
import multiprocess as mp
from tqdm.autonotebook import tqdm
from numba.typed import List
from numba import njit

from ..utils import linear_chunks

def to_numba_list(dataset):
    """Convert built-in python list of np.arrays to a numba.typed.List of np.arrays.
    Makes the dataset compatible with functions that use numba just-in-time compiler numba.njit

    Args:
        dataset (list[np.ndarray]) : list containing the peak positions of each image in the dataset.

    Returns:
        dataset (numba.typed.List[np.ndarray]): list of C-contiguous, np.float64 arrays.
    numba.typed.List of np.ndarray
        A typed list of C-contiguous float64 arrays, suitable
        for use within Numba `@njit` functions.
    """
    numba_list = List()
    for peaklist in dataset:
        numba_list.append(np.ascontiguousarray(peaklist, dtype=np.float64))
    return numba_list

@njit
def track_one_peak(dataset, peak_x, peak_y, tol, use_intensity):
    """Track a peak across the dataset and keep the closest one found in each image (if any).
    This function uses numba.njit just-in-time compiler to spead up this very repetitive operation 
    over a very large number of peaks

    Args:
        dataset (numba.typed.List[np.ndarray]): list containing the peak positions of each image in the dataset.
                                                Each array is expected to have the X, Y positions of the peaks
                                                in the first two columns. If use_intensity=True, then the third
                                                column is expected to contain the intensity of the peaks.
        peak_x  (np.float64): X-coordinate (in pixels) of the peak to track.
        peak_y  (np.float64): Y-coordinate (in pixels) of the peak to track
        tol     (np.float64): 
        use_intensity (bool): If True, when there is more than one peak close to (peak_x, peak_y) keep the closest
                              in intensity to the previous match. If false, the closest is kept


    Returns:
        result (np.ndarray): 2D array of shape (N, M+1) where:
                                * N is the number of matches found
                                * M is the number of columns of each array of the dataset
                                * An additional column is prepended containing the image index of the peak that matched
    """
    # numba.typed.List of 1D arrays
    # At the end of the function the arrays will be stacked to make a 2D one
    result_rows = List() 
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
        row   = np.empty(M+1, dtype=np.float64)
        row[0] = float(image_index) # To be consistent with typing
        for j in range(M):
            row[j + 1] = peaks[best_match, j]
        # Append intermediate result to overall list
        result_rows.append(row)
        # Update intensity value
        I_prev    = peaks[best_match, 2]
        have_prev = True

    # np.vstack does not work, so we implement the same functionality by ourselves
    N = len(result_rows)
    if N == 0: # If no matches
        M = dataset[0].shape[1]+1
        return np.empty((0, M), dtype=np.float64)
    
    else:
        # number of columns = length of the row (mindblowing, I know)
        M = result[0].shape[0]
        result = np.empty((N, M), dtype=np.float64)
        for i in range(N):
            result[i, :] = result_rows[i]
        return result
    

def _track_chunk(dataset, LUT, chunk_indices, tol, use_intensity):
    """_summary_

    Args:
        dataset (numba.typed.List[np.ndarray]): list containing the peak positions of each image in the dataset.
                                                Each array is expected to have the X, Y positions of the peaks
                                                in the first two columns. If use_intensity=True, then the third
        LUT (np.ndarray): _description_
        chunk_indices (list[int]): _description_
        tol (float): _description_
        use_intensity (bool): _description_

    Returns:
        _type_: _description_
    """
    result = {}
    for idx in chunk_indices:
        matches = track_one_peak(dataset, LUT[idx, 0], LUT[idx, 1], tol, use_intensity)
        result[idx] = matches
    return result

# global variables initialized in each worker process
NUMBA_DATASET         = None
GLOBAL_LUT            = None
GLOBAL_TOLERANCE      = None
GLOBAL_INTENSITY_FLAG = None

def init_worker(dataset, lut, tolerance, use_intensity):
    """
    Worker initializer to set up global state.

    Converts the raw dataset into a Numba-compatible structure and
    stores global parameters for the worker.

    Parameters
    ----------
    dataset : list of np.ndarray
        Raw peak data per image.
    lut : np.ndarray
        Lookup table of central peak coordinates.
    tolerance : float
        Pixel tolerance for peak matching.
    use_intensity : bool
        Whether to use intensity for disambiguation.
    """
    global NUMBA_DATASET, GLOBAL_LUT, GLOBAL_TOLERANCE, GLOBAL_INTENSITY_FLAG
    
    NUMBA_DATASET         = to_numba_list(dataset)
    GLOBAL_LUT            = lut
    GLOBAL_TOLERANCE      = tolerance
    GLOBAL_INTENSITY_FLAG = use_intensity

def _worker(chunk_index):
    """
    Lightweight worker function that processes one chunk.

    Parameters
    ----------
    chunk_idx : sequence of int
        Indices defining which peaks to process.

    Returns
    -------
    dict
        Mapping from peak index to its matched peaks array.
    """
    return _track_chunk(
        NUMBA_DATASET,
                        GLOBAL_LUT,     chunk_index,
                        GLOBAL_TOLERANCE,     
                        GLOBAL_INTENSITY_FLAG)

def track_positions(dataset, LUT, tol,
                              workers=4,
                              chunksize=1000,
                              use_intensity=False):
    """
    Build spot families by tracking peaks in parallel using Numba and multiprocessing.

    Parameters
    ----------
    dataset : list of np.ndarray
        Raw peak data per image, each array of shape (n_peaks_img, N_COL).
    LUT : np.ndarray
        Lookup table of central peak coordinates, shape (N_peaks, 2 or more).
    tolerance : float
        Pixel tolerance for matching peaks.
    workers : int, optional
        Number of parallel worker processes, by default 4.
    chunk_size : int, optional
        Number of peaks to process per chunk, by default 1000.
    use_intensity : bool, optional
        Whether to use intensity to break ties, by default False.

    Returns
    -------
    list of np.ndarray
        A list of length N_peaks, where each entry is an array of matched
        peaks (shape (k, N_COL+1) with column 0 = image index).
    """
    N       = len(LUT)
    chunks  = linear_chunks(N, chunksize)
    results = [None] * N

    # Create and initialize pool
    with mp.Pool(
        processes=workers, 
        initializer=init_worker, 
        initargs=(dataset, LUT, tol, use_intensity)
    ) as pool:
        
        imap = pool.imap_unordered(_worker, tqdm(chunks, total=len(chunks), desc='Processing chunks'))
        for chunk_result in imap:
            for i_peak, arr in chunk_result.items():
                results[i_peak] = arr

    return results
import numpy as np
import multiprocess as mp
from tqdm.autonotebook import tqdm
from numba.typed import List
from numba import njit

# For use without numba
from sklearn.neighbors import KDTree


from ..utils import linear_chunks

def _build_kdtrees(dataset):
    kdtrees = []
    for peaklist in dataset:
        if len(peaklist) > 0:
            tree = KDTree(peaklist[:,:2])
        else:
            tree = None
        kdtrees.append(tree)
    return kdtrees

# def _track_peak(dataset, kdtrees, peak, tolerance, use_intensity=False):
#     result = []
    
#     for img_index, (peaklist, tree) in enumerate(zip(dataset,
#                                                      kdtrees)):
#         if tree is None or len(peaklist) == 0:
#             continue # Image is empty -> nothing to find
        
#         # Search in the tree of image: img_index
#         idx, dist = tree.query_radius(peak.reshape(1,-1), r=tolerance, return_distance=True, sort_results=True)
#         matching_indices = idx[0]
#         distances = dist[0]
        
#         if len(matching_indices) == 0:
#             continue # No match
        
#         matching_peaks = peaklist[matching_indices]
#         if len(matching_peaks) > 1: # When I have multiple peaks to choose from
#             if use_intensity and len(result) != 0:
#                 # I want to take the closest one in intensity with respect to the previous peak
#                 I = matching_peaks[:, 2]
#                 # Previous intensity
#                 # Result[-1] is np.array([image_index, x_position, y_position, intensity, ...])
#                 I_prev  = result[-1][3]
#                 I_diffs = np.abs(I - I_prev)
#                 chosen_index = np.argmin(I_diffs)
#                 chosen_peak  = matching_peaks[chosen_index]
#             else: # I take the closest one in the camera space, the first one
#                 chosen_peak  = matching_peaks[0]
#         else:
#             chosen_peak = matching_peaks
        
#         to_append = np.insert(chosen_peak, 0, img_index)
#         result.append(to_append)
    
#     if len(result) == 0:
#         M = dataset[0].shape[1]
#         return np.empty((0, M+1))
#     else:
#         return np.vstack(result)

# def _track_chunk(LUT, chunk_indices, dataset, kdtrees, tolerance, use_intensity):
#     """
#     Elabora un sottoinsieme (chunk) di picchi 'ideali' 
#     e ritorna un dizionario con i risultati per ciascun picco del chunk.
    
#     Esempio di output:
#         results_dict[i_peak] = array (k, M+1)
#     """
#     sub_results = {}
#     for i_peak in chunk_indices:
#         peak = LUT[i_peak]
#         matches = _track_peak(dataset, kdtrees, peak, tolerance, use_intensity)
#         sub_results[i_peak] = matches
#     return sub_results

# def build_spot_families(dataset, LUT, tolerance=2.0, workers=4, chunk_size=1000, use_intensity=False):
#     N = len(LUT)
#     chunks  = linear_chunks(N, chunk_size)
#     kdtrees = _build_kdtrees(dataset)
#     spot_families = [None] * N
    
#     def _worker_function(chunk):
#         return _track_chunk(LUT, chunk, dataset, kdtrees, tolerance, use_intensity)
    
#     with mp.Pool(processes=workers) as pool:
#         # imap_unordered returns the results as the workers end their task
#         for partial_dict in pool.imap_unordered(
#                                         _worker_function, 
#                                         tqdm(chunks, total=len(chunks), desc='Processing chunks')):
#             for i_peak, match_array in partial_dict.items():
#                 spot_families[i_peak] = match_array
                
#     return spot_families

# # -------------------------------------------------------------------------
# # IF FOR SOME REASON YOU WANT TO DO IT FULLY IN NUMPY
# # BUT IT'S FROM 33% (APPLE M2 MACBOOKAIR 16/512) TO 50% SLOWER (ESRF SLURM)
# # -------------------------------------------------------------------------

# def _track_peak_np(dataset, peak_LUT, tolerance, use_intensity=False):
#     result = []

#     for img_index, peaklist in enumerate(dataset):
#         x_dist = np.abs(peaklist[:,0] - peak_LUT[0])
#         y_dist = np.abs(peaklist[:,1] - peak_LUT[1])

#         matching_indices = (x_dist < tolerance) & (y_dist < tolerance)
        
#         if not any(matching_indices):
#             continue
        
#         matching_peaks = peaklist[matching_indices]
        
#         if len(matching_peaks) > 1:
#             if use_intensity and len(result) > 0:
#                 I = matching_peaks[:,2]
#                 I_prev = result[-1][3]
#                 I_diffs = np.abs(I - I_prev)
                
#                 chosen_index = np.argmin(I_diffs)
#                 chosen_peak = matching_peaks[chosen_index]
#             else: #take the closest one in the camera
#                 x_dist = x_dist[matching_indices]
#                 y_dist = y_dist[matching_indices]
#                 chosen_index = np.argmin(x_dist + y_dist)
#                 chosen_peak  = matching_peaks[chosen_index]
#         else:
#             chosen_peak  =  matching_peaks
            
#         result.append(np.insert(chosen_peak, 0, img_index))
        
#     return np.vstack(result)

# def _track_chunk_np(LUT, chunk_indices, dataset, tolerance, use_intensity):
#     sub_results = {}
#     for i_peak in chunk_indices:
#         peak = LUT[i_peak]
#         matches = _track_peak_np(dataset, peak, tolerance, use_intensity)
#         sub_results[i_peak] = matches
#     return sub_results

# def build_spot_families_np(dataset, LUT, tolerance, workers=4, chunk_size=1000, use_intensity=False):
#     N = len(LUT)
#     chunks = linear_chunks(N, chunk_size)
#     spot_families = [None] * N
    
#     def _worker_function(chunk):
#         return _track_chunk_np(LUT, chunk, dataset, tolerance, use_intensity)
    
#     with mp.Pool(processes=workers) as pool:
#         for partial_dict in pool.imap_unordered(
#                                             _worker_function,
#                                             tqdm(chunks, total=len(chunks), desc='Processing chunks')):
#             for i_peak, match_array in partial_dict.items():
#                 spot_families[i_peak] = match_array
#     return spot_families


def _numba_dataset(dataset):
    """
    Prepare a Python list of NumPy arrays for processing with Numba.

    Parameters
    ----------
    dataset : list of np.ndarray
        Each element is a two-dimensional array of shape
        (N_peaks, M_COLS), containing at least the columns
        [x_position, y_position, intensity].

    Returns
    -------
    numba.typed.List of np.ndarray
        A typed list of C-contiguous float64 arrays, suitable
        for use within Numba `@njit` functions.
    """
    numba_dataset = List()
    for arr in dataset:
        arr64 = np.ascontiguousarray(arr, dtype=np.float64)
        numba_dataset.append(arr64)
    return numba_dataset

@njit
def _track_peak(nb_dataset, peak_x, peak_y, tolerance, use_intensity):
    """
    Track a single peak across a sequence of images using Numba JIT.

    Parameters
    ----------
    dataset : numba.typed.List of 2D float64 arrays
        Typed list where each element is a (N_peaks, M_COLS) array
        of peak parameters for one image.
    peak_x : float64
        X-coordinate of the central peak to track.
    peak_y : float64
        Y-coordinate of the central peak to track.
    tolerance : float64
        Maximum allowed pixel distance to consider a match.
    use_intensity : bool
        If True, disambiguate multiple spatial candidates by
        comparing intensity similarity to the previous match.

    Returns
    -------
    np.ndarray
        A 2D array of matched peaks with shape (k, M_COLS+1), where:
        - column 0 is the image index (as float64),
        - columns 1..M_COLS are the matched peak parameters.
        If no matches are found, returns an empty array of shape
        (0, M_COL+1).
    """
    rows = List()         # typed.List di array 1‑D
    have_prev = False
    I_prev    = 0.0

    for img_idx in range(len(nb_dataset)):
        peaks = nb_dataset[img_idx]
        
        if peaks.shape[0] == 0:
            continue # List is empty, nothing to find

        x_dist = np.abs(peaks[:, 0] - peak_x)
        y_dist = np.abs(peaks[:, 1] - peak_y)
        mask   = (x_dist < tolerance) & (y_dist < tolerance)

        if not mask.any():
            continue # Nothing matched, move on

        indices = np.where(mask)[0]
        
        best    = indices[0]
        # If I have more than one match
        if indices.size > 1:
            if use_intensity and have_prev:
                best_diff = 1.0e308
                for k in indices:
                    diff = np.abs(peaks[k, 2] - I_prev)
                    if diff < best_diff:
                        best_diff = diff
                        best      = k
            else:
                best_d = 1.0e308
                for k in indices:
                    d = x_dist[k] + y_dist[k]
                    if d < best_d:
                        best_d = d
                        best   = k

        # costruiamo la riga [img_idx, ... dati del picco ...]
        n_col = peaks.shape[1]
        row   = np.empty(n_col + 1, dtype=np.float64)
        row[0] = float(img_idx)
        for j in range(n_col):
            row[j + 1] = peaks[best, j]

        rows.append(row)
        I_prev    = peaks[best, 2]
        have_prev = True

    # np.vstack does not work, so we implement the same functionality
    # by ourselves
    n_rows = len(rows)
    if n_rows == 0:
        # No matches
        return np.empty((0, nb_dataset[0].shape[1] + 1), dtype=np.float64)
    else:
        # number of columns = length of the row, duh!
        n_cols = rows[0].shape[0]
        result = np.empty((n_rows, n_cols), dtype=np.float64)
        for i in range(n_rows):
            result[i, :] = rows[i]
        return result
    

def _track_chunk(chunk_indices, LUT, nb_dataset, tolerance, use_intensity):
    out = {}
    for i_peak in chunk_indices:
        matches = _track_peak(nb_dataset,
                              LUT[i_peak, 0], # x_position
                              LUT[i_peak, 1], # y_position
                              tolerance,
                              use_intensity)
        out[i_peak] = matches
    return out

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
    
    NUMBA_DATASET         = _numba_dataset(dataset)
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
    return _track_chunk(chunk_index,
                        GLOBAL_LUT,
                        NUMBA_DATASET,        
                        GLOBAL_TOLERANCE,     
                        GLOBAL_INTENSITY_FLAG)

def track_positions(dataset, LUT, tolerance,
                              workers=4,
                              chunk_size=1000,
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
    chunks  = linear_chunks(N, chunk_size)
    results = [None] * N

    # 2) Creiamo il pool con initializer
    with mp.Pool(processes   = workers,
                 initializer = init_worker,
                 initargs    = (dataset, LUT, tolerance, use_intensity)) as pool:
        
        for partial in pool.imap_unordered(_worker, 
                                           tqdm(chunks, total=len(chunks), desc='Processing chunks')):
            
            for i_peak, arr in partial.items():
                results[i_peak] = arr

    return results
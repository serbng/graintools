import numpy as np
import multiprocess as mp
from sklearn.neighbors import KDTree
from tqdm import tqdm

def _linear_chunks(total, chunk_size):
    indices = list(range(total))
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = indices[start:end]
        chunks.append(chunk)
    return chunks

def _build_kdtrees(dataset):
    kdtrees = []
    for peaklist in dataset:
        if len(peaklist) > 0:
            tree = KDTree(peaklist[:,:2])
        else:
            tree = None
        kdtrees.append(tree)
    return kdtrees

def _track_peak(dataset, kdtrees, peak, tolerance, use_intensity=False):
    result = []
    
    for img_index, (peaklist, tree) in enumerate(zip(dataset,
                                                     kdtrees)):
        if tree is None or len(peaklist) == 0:
            continue # Image is empty -> nothing to find
        
        # Search in the tree of image: img_index
        idx, dist = tree.query_radius(peak.reshape(1,-1), r=tolerance, return_distance=True, sort_results=True)
        matching_indices = idx[0]
        distances = dist[0]
        
        if len(matching_indices) == 0:
            continue # No match
        
        matching_peaks = peaklist[matching_indices]
        if len(matching_peaks) > 1: # When I have multiple peaks to choose from
            if use_intensity and len(result) != 0:
                # I want to take the closest one in intensity with respect to the previous peak
                I = matching_peaks[:, 2]
                # Previous intensity
                # Result[-1] is np.array([image_index, x_position, y_position, intensity, ...])
                I_prev  = result[-1][3]
                I_diffs = np.abs(I - I_prev)
                chosen_index = np.argmin(I_diffs)
                chosen_peak  = matching_peaks[chosen_index]
            else: # I take the closest one in the camera space, the first one
                chosen_peak  = matching_peaks[0]
        else:
            chosen_peak = matching_peaks
        
        to_append = np.insert(chosen_peak, 0, img_index)
        result.append(to_append)
    
    if len(result) == 0:
        M = dataset[0].shape[1]
        return np.empty((0, M+1))
    else:
        return np.vstack(result)

def _track_chunk(LUT, chunk_indices, dataset, kdtrees, tolerance, use_intensity):
    """
    Elabora un sottoinsieme (chunk) di picchi 'ideali' 
    e ritorna un dizionario con i risultati per ciascun picco del chunk.
    
    Esempio di output:
        results_dict[i_peak] = array (k, M+1)
    """
    sub_results = {}
    for i_peak in chunk_indices:
        peak = LUT[i_peak]
        matches = _track_peak(dataset, kdtrees, peak, tolerance, use_intensity)
        sub_results[i_peak] = matches
    return sub_results

def build_spot_families(dataset, LUT, tolerance=2.0, workers=4, chunk_size=1000, use_intensity=False):
    N = len(LUT)
    chunks  = _linear_chunks(N, chunk_size)
    kdtrees = _build_kdtrees(dataset)
    spot_families = [None] * N
    
    def _worker_function(chunk):
        return _track_chunk(LUT, chunk, dataset, kdtrees, tolerance, use_intensity)
    
    with mp.Pool(processes=workers) as pool:
        # imap_unordered returns the results as the workers end their task
        for partial_dict in pool.imap_unordered(
                                        _worker_function, 
                                        tqdm(chunks, total=len(chunks), desc='Processing chunks')):
            for i_peak, match_array in partial_dict.items():
                spot_families[i_peak] = match_array
                
    return spot_families

# -------------------------------------------------------------------------
# IF FOR SOME REASON YOU WANT TO DO IT FULLY IN NUMPY
# BUT IT'S FROM 33% (APPLE M2 MACBOOKAIR 16/512) TO 50% SLOWER (ESRF SLURM)
# -------------------------------------------------------------------------

def _track_peak_np(dataset, peak_LUT, tolerance, use_intensity=False):
    result = []

    for img_index, peaklist in enumerate(dataset):
        x_dist = np.abs(peaklist[:,0] - peak_LUT[0])
        y_dist = np.abs(peaklist[:,1] - peak_LUT[1])

        matching_indices = (x_dist < tolerance) & (y_dist < tolerance)
        
        if not any(matching_indices):
            continue
        
        matching_peaks = peaklist[matching_indices]
        
        if len(matching_peaks) > 1:
            if use_intensity and len(result) > 0:
                I = matching_peaks[:,2]
                I_prev = result[-1][3]
                I_diffs = np.abs(I - I_prev)
                
                chosen_index = np.argmin(I_diffs)
                chosen_peak = matching_peaks[chosen_index]
            else: #take the closest one in the camera
                x_dist = x_dist[matching_indices]
                y_dist = y_dist[matching_indices]
                chosen_index = np.argmin(x_dist + y_dist)
                chosen_peak  = matching_peaks[chosen_index]
        else:
            chosen_peak  =  matching_peaks
            
        result.append(np.insert(chosen_peak, 0, img_index))
        
    return np.vstack(result)

def _track_chunk_np(LUT, chunk_indices, dataset, tolerance, use_intensity):
    sub_results = {}
    for i_peak in chunk_indices:
        peak = LUT[i_peak]
        matches = _track_peak_np(dataset, peak, tolerance, use_intensity)
        sub_results[i_peak] = matches
    return sub_results

def build_spot_families_np(dataset, LUT, tolerance, workers=4, chunk_size=1000, use_intensity=False):
    N = len(LUT)
    chunks = _linear_chunks(N, chunk_size)
    spot_families = [None] * N
    
    def _worker_function(chunk):
        return _track_chunk_np(LUT, chunk, dataset, tolerance, use_intensity)
    with mp.Pool(processes=workers) as pool:
        for partial_dict in pool.imap_unordered(
                                            _worker_function,
                                            tqdm(chunks, total=len(chunks), desc='Processing chunks')):
            for i_peak, match_array in partial_dict.items():
                spot_families[i_peak] = match_array
    return spot_families
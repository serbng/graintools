import numpy as np
import multiprocess as mp
from sklearn.neighbors import KDTree
from tqdm import tqdm

def _grid_chunks(num_rows, num_cols, chunk_size):
    """
    Suddivide una griglia di dimensioni num_rows x num_cols
    in sotto-griglie (chunk) di dimensione chunk_size x chunk_size (circa).
    Restituisce una lista di "chunk", dove ciascun chunk è 
    una lista di indici lineari (r * num_cols + c) 
    corrispondenti alle celle (r, c) del sotto-blocco.
    
    Esempio: chunk_size=10 -> blocchi 10x10,
    l'ultimo blocco può essere più piccolo se 81 non è un multiplo di 10.
    """
    chunks = []
    for r_start in range(0, num_rows, chunk_size):
        r_end = min(r_start + chunk_size, num_rows)
        for c_start in range(0, num_cols, chunk_size):
            c_end = min(c_start + chunk_size, num_cols)
            
            # Costruiamo la lista di indici "lineari" di questo sotto-blocco
            subgrid_indices = []
            for r in range(r_start, r_end):
                for c in range(c_start, c_end):
                    idx = r * num_cols + c
                    subgrid_indices.append(idx)
            
            chunks.append(subgrid_indices)
    
    return chunks

def _linear_chunks(total, chunk_size):
    indices = list(range(total))
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = indices[start:end]
        chunks.append(chunk)
    return chunks

def _remove_duplicates(peak_positions, tolerance=1.0):
    """
    Used in buildLUT -> _process_chunk
    Rimuove posizioni duplicate (entro 'tolerance') all'interno dello stesso chunk.
    Restituisce un array con posizioni "unique".
    """
    if len(peak_positions) == 0:
        return peak_positions
    
    tree = KDTree(peak_positions)
    used = np.zeros(len(peak_positions), dtype=bool)
    unique_positions = []
    
    for i, peak in enumerate(peak_positions):
        if used[i]:
            continue
        # Find closes spots within a given tolerance
        idx = tree.query_radius(peak.reshape(1, -1), r=tolerance)
        neighbors = idx[0]
        used[neighbors] = True
        # Take the mean position of the neighbouring peaks
        unique_positions.append(peak_positions[neighbors].mean(axis=0))
    
    return np.array(unique_positions)

def _process_chunk(dataset, chunk_indices, tolerance=1.0):
    """
    Worker function used in buildLUT.
    Funzione che verrà eseguita in parallelo per la costruzione della LUT
    - chunk_indices: lista degli indici (o ID) delle immagini da processare.
    - tolerance: tolleranza per la deduplicazione interna al chunk.
    
    Passi:
    1) Carica le posizioni dei picchi per ciascuna immagine del chunk
    2) Concatena tutti i picchi in un unico array
    3) Rimuove duplicati interni entro 'tolerance'
    4) Restituisce l'array di posizioni uniche del chunk
    """
    chunk_peaks_list = []
    for image_number in chunk_indices:
        peaks = dataset[image_number][:,:2]
        chunk_peaks_list.append(peaks)
    
    if len(chunk_peaks_list) == 0:
        return np.zeros((0,2))
    
    # Concatena tutte le posizioni del chunk
    chunk_peaks = np.vstack(chunk_peaks_list)
    # Deduplica internamente
    chunk_peaks = _remove_duplicates(chunk_peaks, tolerance)
    return chunk_peaks

def _merge_chunks(peak_positions, chunk_peaks, tolerance=1.0):
    """
    Used in buildLUT to merge the results coming from the worker function.
    Aggiorna la lista globale 'peaks' con i picchi 
    provenienti dal chunk (chunk_peaks).
    Usa un KD-Tree costruito UNA volta su 'positions' 
    per verificare la distanza > 'tolerance'.
    Ritorna un array numpy aggiornato.
    """
    if len(peak_positions) == 0:
        return chunk_peaks.copy()
    
    tree = KDTree(peak_positions)
    to_add = []
    
    for chunk_peak in chunk_peaks:
        dist, _ = tree.query(chunk_peak.reshape(1, -1), k=1)
        if dist[0][0] > tolerance:
            to_add.append(chunk_peak)
    
    if len(to_add) == 0:
        return peak_positions
    
    to_add = np.array(to_add)
    return np.concatenate([peak_positions, to_add], axis=0)

def buildLUT(dataset, 
             dataset_shape=None,
             tolerance=3.0, 
             chunk_size=400,
             workers=4):
    """
    Scorre tutte le immagini (81x81=6561), dividendole in blocchi (chunk) 
    da 'chunk_size' immagini. Ogni chunk viene processato in parallelo
    con 'n_jobs' processi.
    
    Passi:
    1) Suddividere i 6561 ID di immagine in chunk.
    2) Avviare un Pool di multiprocessing con n_jobs worker.
    3) Eseguire process_chunk() su ciascun chunk in parallelo (mappa).
    4) Per ogni risultato, aggiornare la lista globale con update_global_with_chunk().
    5) Restituisce l'array numpy di posizioni globali (x, y) uniche.
    """
    if dataset_shape is None:
        chunks = _linear_chunks(len(dataset), chunk_size)
    else:
        num_rows, num_cols = dataset_shape
        
        if num_rows*num_cols != len(dataset):
            raise IndexError(
                f"dataset_shape {dataset_shape} incompatible with dataset length ({len(dataset)})."
                f"{dataset_shape[0]} * {dataset_shape[1]} != {len(dataset)}."
            )
            
        chunk_size = int(np.sqrt(chunk_size))
        chunks = _grid_chunks(num_rows, num_cols, chunk_size)
            
    # Avviamo il pool di processi
    with mp.Pool(processes=workers) as pool:
        # Mapping the function _process_chunk onto each chunk
        # imap_unordered returns a generator of results, computed in parallel
        results = pool.imap_unordered(
            lambda chunk: _process_chunk(dataset, chunk, tolerance), 
            tqdm(chunks, total=len(chunks), desc='Processing chunks')
        )
        
        LUT = np.zeros((0, 2))
        # Cycle through the chunks peaks
        for chunk_peaks in results:
            LUT = _merge_chunks(LUT, chunk_peaks, tolerance=tolerance)
            
    return LUT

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

def _track_peak_np(dataset, peak_LUT, tolerance, use_intensity=False):
    result = []

    for img_index, peaklist in enumerate(dataset):
        
        matching_indices  = (peaklist[:,0] < peak_LUT[0] + tolerance)
        matching_indices &= (peaklist[:,0] > peak_LUT[0] - tolerance)
        matching_indices &= (peaklist[:,1] < peak_LUT[1] + tolerance)
        matching_indices &= (peaklist[:,1] > peak_LUT[1] - tolerance)


        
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
                x_dist = matching_peaks[:,0] - peak_LUT[0]
                y_dist = matching_peaks[:,1] - peak_LUT[1]
                #x_dist = x_dist[matching_indices]
                #y_dist = y_dist[matching_indices]
                manhattan_dist = x_dist + y_dist
                chosen_index = np.argmin(manhattan_dist)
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
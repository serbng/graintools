import numpy as np
from tqdm.autonotebook import tqdm
from numba import njit, prange

def filter_spot_families(spot_families, appearance_maps):
    """For each of the spot_families, remove the peaks that don't fall within the largest connected component.
    """
    filtered_families = []
    for family, amap in zip(spot_families, appearance_maps):
        if family.size == 0:
            filtered_families.append(family)
            continue
        
        # Flattened indices where the amap is non-zero
        cc_indices = np.flatnonzero(amap)  

        all_indices = family[:, 0].astype(int)
        # Boolean mask of which rows to keep
        to_keep = np.isin(all_indices, cc_indices)

        filtered_families.append(family[to_keep])

    return filtered_families

def _prepare_maps(appearance_maps):
    """
    For each appearance map, return a flattened version and its L2 norm
    
    Parameters
    ----------
    appearance_map list | np.ndarray: Iterable containing the appearance maps. Shape (N, M, M)
    
    Returns
    -------
    flattened_maps  np.ndarray: array with shape (N, appearance_map.size) dtype np.uint8
    norms           np.ndarray: array with shape (N,)                     dtype np.float32
    """
    N = len(appearance_maps)
    P = appearance_maps[0].size 
    
    flattened_maps = np.zeros((N, P), dtype=np.uint8)
    norms          = np.zeros(N, dtype=np.float32)
    
    for i, map in enumerate(appearance_maps):
        flat = map.ravel().astype(np.uint8)
        flattened_maps[i] = flat
        # When the vector contains only 0/1, no need to square
        norms[i] = np.sqrt(flat.sum())
        
    return flattened_maps, norms

@njit(parallel=True)
def _match_one_image(image1, flattened_amaps, norms, threshold):
    """
    Numba-JITed appearance map matcher. The matcher computes the cosine similarity
    
    cos(image1, image2) = (image1 dot image2) / ||image1|| ||image2||
    
    For each image2 in flattened_amaps. Then, returns a boolean mask to keep the
    maps for which cos(image1, image2) >= threshold.
    
    Parameters
    ----------
    image1
    flattened_amaps
    norms
    threshold
    
    image1    : uint8[6561]    target flattened map
    flat_maps : uint8[N,6561]  all maps
    norms     : float32[N]     Euclidean norms of each map
    cos_thr   : float32        minimum cosine similarity
    
    returns   : boolean[N] mask of which maps >= threshold
    """
    N, P = flattened_amaps.shape
    mask = np.zeros(N, dtype=np.bool_)

    # Compute norm1 = ||image1||
    sum1 = 0
    for j in range(P):
        sum1 += image1[j]
    norm1 = np.sqrt(sum1)
    
    # If the image is empty, return early
    if norm1 == 0.0:
        return mask

    for i in prange(N): # For each amap
        norm2 = norms[i]
        
        if norm2 == 0.0:
            continue  # amap is empty, can't match

        # Intersection count = image1 \cdot flat_maps[i]
        intersection = 0
        amap = flattened_amaps[i]
        for j in range(P):
            intersection += image1[j] & amap[j]

        # cosine similarity
        cosine_similarity = intersection / (norm1 * norm2)
        
        if cosine_similarity >= threshold:
            mask[i] = True

    return mask


def find_matches(appearance_maps, threshold):
    """
    Walk through the maps in order, for each unseen image i:
      1) find all j>i with cosine(i,j) >= cos_thr
      2) form a group [i] + list(j's)
      3) mark i and all j as seen
    Returns
    -------
    groups : List[List[int]]
        Each sub-list is the indices of one distinct group of matching maps.
    """
    # 1) Prepare flat_maps and norms once
    flattened_maps, norms = _prepare_maps(appearance_maps)
    N = flattened_maps.shape[0]

    seen = np.zeros(N, dtype=bool)
    matches_list = []

    for i in tqdm(range(N-1), total=N-1, desc='Finding matches'):
        if seen[i]:
            continue

        # compare i only to j's with j>i
        maps_subset  = flattened_maps[i+1:]
        norms_subset = norms[i+1:]
        mask     = _match_one_image(
            flattened_maps[i],  # array (appearance_map.size,)       and dtype np.uint8
            maps_subset,        # array (N-i-1, appearance_map.size) and dtype uint8
            norms_subset,       # array (N-i-1, )                    and dtype np.float32
            np.float32(threshold)
        )
        # absolute indices of matches (need to add the starting index, i.e. i+1)
        js = np.nonzero(mask)[0] + (i+1)

        # matches are itself + the j's
        matches = [i] + js.tolist()
        matches_list.append(matches)

        # mark them all as seen
        seen[matches] = True

    return matches_list
import numpy as np
from tqdm import tqdm
from numba import njit, prange

def filter_spot_families(spot_families, appearance_maps):
    """appearance_maps should contain only the largest connected component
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

def prepare_maps_cosine(appearance_maps):
    """
    Convert list of (81,81) binary arrays into:
      - flat_maps: uint8[N, 6561] array
      - norms:     float32[N] of sqrt(popcounts)
    """
    N = len(appearance_maps)
    P = appearance_maps[0].size  # 81*81
    flat_maps = np.zeros((N, P), dtype=np.uint8)
    norms     = np.zeros(N,      dtype=np.float32)
    for i, m in enumerate(appearance_maps):
        flat = m.ravel().astype(np.uint8)
        flat_maps[i] = flat
        norms[i]     = np.sqrt(flat.sum())  # Euclidean norm of 0/1 vector
    return flat_maps, norms

@njit(parallel=True)
def find_matches_cosine_numba(image1, flat_maps, norms, cos_thr):
    """
    Numba‐JITed cosine‐similarity matcher.
    
    image1    : uint8[6561]    target flattened map
    flat_maps : uint8[N,6561]  all maps
    norms     : float32[N]     Euclidean norms of each map
    cos_thr   : float32        minimum cosine similarity
    
    returns   : boolean[N] mask of which maps ≥ cos_thr
    """
    N, P = flat_maps.shape
    mask = np.zeros(N, dtype=np.bool_)

    # Compute norm1 = ||image1||
    sum1 = 0
    for j in range(P):
        sum1 += image1[j]
    norm1 = np.sqrt(sum1)
    if norm1 == 0.0:
        return mask  # empty target: no matches

    # For each candidate
    for i in prange(N):
        norm2 = norms[i]
        if norm2 == 0.0:
            continue  # skip empty maps

        # Intersection count = image1 · flat_maps[i]
        inter = 0
        row   = flat_maps[i]
        for j in range(P):
            inter += image1[j] & row[j]

        # cosine similarity
        cos_sim = inter / (norm1 * norm2)
        if cos_sim >= cos_thr:
            mask[i] = True

    return mask


def find_unique_groups_cosine(appearance_maps, cos_thr):
    """
    Walk through the maps in order, for each unseen image i:
      1) find all j>i with cosine(i,j) >= cos_thr
      2) form a group [i] + list(j's)
      3) mark i and all j as seen
    Returns
    -------
    groups : List[List[int]]
        Each sub‐list is the indices of one distinct group of matching maps.
    """
    # 1) Prepare flat_maps and norms once
    flat_maps, norms = prepare_maps_cosine(appearance_maps)
    N = flat_maps.shape[0]

    seen   = np.zeros(N, dtype=bool)
    groups = []

    for i in tqdm(range(N-1), total=N-1, desc='Finding groups'):
        if seen[i]:
            continue   # skip any image already in a previous group

        # compare i only to j>i
        sub_flat = flat_maps[i+1:]
        sub_norm = norms[i+1:]
        mask     = find_matches_cosine_numba(
            flat_maps[i],       # uint8[6561]
            sub_flat,           # uint8[N-i-1,6561]
            sub_norm,           # float32[N-i-1]
            np.float32(cos_thr)
        )
        # absolute indices of matches
        js = np.nonzero(mask)[0] + (i+1)

        # form this group
        group = [i] + js.tolist()
        groups.append(group)

        # mark them all as seen
        seen[i]       = True
        seen[js]      = True

    # Optionally, if you want to include any leftover singletons (maps
    # with no matches and never processed because seen was False):
    # for i in range(N):
    #     if not seen[i]:
    #         groups.append([i])

    return groups











def dot_product_norm(arr1, arr2):
    """Normalized dot product of two binary images"""
    norm_arr = arr1 if np.count_nonzero(arr1) > np.count_nonzero(arr2) else arr2
    return (np.multiply(arr1, arr2).sum()) / (np.multiply(norm_arr, norm_arr).sum())

def dot_product(arr1, arr2):
    return np.multiply(arr1, arr2).sum()

def size_difference(arr1, arr2):
    """Return size_difference (in percentage) between two arrays of equal shape
    (np.count_nonzero(arr1) - np.count_nonzero(arr2))/np.count_nonzero(arr1)
    """
    size1, size2 = np.count_nonzero(arr1), np.count_nonzero(arr2)
    return abs(size1 - size2)/max(size1, size2)

def matching_parameters(images, precision=3):
    size = len(images)
    dot_products = np.zeros((size, size))
    size_diffs   = np.zeros((size, size))
    
    for i, image1 in enumerate(images):
        for j, image2 in enumerate(images):
            dot_products[i,j] = dot_product_norm(image1, image2)
            size_diffs[i,j]   =  size_difference(image1, image2) 
    
   #width = width of the columns + white spaces + square brackets
    width =  size*(precision+2)  +   (size-1)   + 2
    
    with np.printoptions(precision=precision):
        print(f"┌{'─'*width}┐\n│{'Dot products': ^{width}}│\n└{'─'*width}┘")
        print(dot_products)
        print(f"┌{'─'*width}┐\n│{'Size differences [%]': ^{width}}│\n└{'─'*width}┘")
        print(size_diffs)
    
def find_matches(image1, image_stack, dprod=0.65, sdiff=0.25):
    matching_indices = []
    for i, image2 in enumerate(image_stack):
        if size_difference(image1, image2) > sdiff:
            continue
        if dot_product_norm(image1, image2) > dprod:
            matching_indices.append(i)
    return matching_indices

def remove_permutations(index_list):
    """From a list of lists of indices, remove the lists that differ only by permutation of the elements.
    
    Parameters
    ----------
    index_list list[list[int]]: 
    
    Example
    ----------
    In [1]: a = [[1,2,3], [2,3,4], [5,6,7], [7,5,6], [3,1,2]]

    In [2]: remove_permutations(a)
    Out[2]: [[1, 2, 3], [2, 3, 4], [5, 6, 7]]
    """
    old_list = [set(index) for index in index_list]
    new_list = [old_list[0]]
    for index in old_list[1:]:
        if index not in new_list:
            new_list.append(index)
    return [list(index) for index in new_list]  

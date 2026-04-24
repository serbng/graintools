import numpy as np
from tqdm.autonotebook import tqdm
from numba import njit, prange

from .amaps import bounding_box, bboxes_overlap

def prepare_amaps(amaps):
    """Flatten appearance maps and precompute their L2 norms.

    Each binary appearance map is flattened into a 1D vector. Because the
    maps contain only 0/1 values, the L2 norm simplifies to sqrt(sum).

    Args:
        amaps (list[np.ndarray]): Appearance maps, each a 2D binary array
                                  of the same shape.

    Returns:
        flat_amaps (np.ndarray): Array of shape (N, P) where N is the number
                                 of maps and P is their flattened size.
                                 dtype=np.uint8.
        norms      (np.ndarray): Array of shape (N,) with the L2 norm of
                                 each flattened map. dtype=np.float32.
    """
    N = len(amaps)
    P = amaps[0].size

    flat_amaps = np.zeros((N, P), dtype=np.uint8)
    norms      = np.zeros(N, dtype=np.float32)

    for i, amap in enumerate(amaps):
        vect_amap = amap.ravel().astype(np.uint8)
        flat_amaps[i] = vect_amap
        # For binary vectors: ||v||^2 = sum(v), so ||v|| = sqrt(sum(v))
        norms[i] = np.sqrt(vect_amap.sum())

    return flat_amaps, norms

@njit(parallel=True)
def match_one_map(flat_amap1, flat_amaps, norms, threshold, candidates):
    """Find appearance maps that match flat_amap1 above a similarity threshold.

    Computes cosine similarity between flat_amap1 and each candidate map::

        cos(u, v) = (u . v) / (||u|| * ||v||)

    Only the indices listed in `candidates` are compared; the rest are
    skipped. This allows the caller to pre-filter using bounding box
    overlap, avoiding unnecessary computation for maps that cannot
    possibly match.

    This function is compiled with numba.njit(parallel=True) so that the
    loop over candidates runs across CPU cores.

    Args:
        flat_amap1 (np.ndarray): Flattened binary map, shape (P,). uint8.
        flat_amaps (np.ndarray): All flattened maps, shape (N, P). uint8.
        norms      (np.ndarray): Precomputed norms, shape (N,). float32.
        threshold  (np.float32): Minimum cosine similarity to be a match.
        candidates (np.ndarray): Indices into flat_amaps to compare against.
                                 int64.

    Returns:
        np.ndarray: Boolean array of shape (len(candidates),). Entry k is
                    True if flat_amaps[candidates[k]] matches flat_amap1.
    """
    C = candidates.shape[0]
    P = flat_amaps.shape[1]
    mask = np.zeros(C, dtype=np.bool_)

    # Compute norm of the query map
    sum1 = 0
    for j in range(P):
        sum1 += flat_amap1[j]
    norm1 = np.sqrt(sum1)

    if norm1 == 0.0:
        return mask

    for ci in prange(C):
        i = candidates[ci]
        norm2 = norms[i]

        if norm2 == 0.0:
            continue

        # Dot product (for binary vectors, this counts the intersection)
        intersection = 0
        amap = flat_amaps[i]
        for j in range(P):
            intersection += flat_amap1[j] & amap[j]

        cosine_similarity = intersection / (norm1 * norm2)

        if cosine_similarity >= threshold:
            mask[ci] = True

    return mask

def find_matches(amaps, threshold, quiet=False):
    """Group appearance maps by cosine similarity.

    For each appearance map, find all other maps whose cosine similarity
    exceeds the threshold. Maps assigned to a cluster are not compared
    again (single-assignment clustering).

    Before computing similarity, bounding boxes are checked: two maps
    whose bounding boxes do not overlap cannot have nonzero cosine
    similarity, so they are skipped. This reduces the number of
    expensive pairwise comparisons.

    Args:
        amaps (list[np.ndarray]): Appearance maps, each a 2D binary array
                                  of the same shape.
        threshold       (float): Cosine similarity threshold. Maps with
                                 similarity >= threshold are grouped together.
        quiet            (bool): If True, suppress the progress bar.
                                 Defaults to False.

    Returns:
        list[list[int]]: Each sub-list contains the indices of maps that
                         belong to the same cluster. Every map index appears
                         in exactly one sub-list.
    """
    # Flatten maps and precompute norms
    flat_amaps, norms = prepare_amaps(amaps)
    N = flat_amaps.shape[0]

    # Precompute all bounding boxes at once: (N, 4) array
    amap_stack = np.array(amaps, dtype=np.uint8)
    bboxes = bounding_box(amap_stack)

    seen = np.zeros(N, dtype=bool)
    matches_list = []

    iterator = range(N - 1)
    if not quiet:
        iterator = tqdm(iterator, total=N - 1, desc='Finding matches')

    for i in iterator:
        if seen[i]:
            continue

        bbox_i = bboxes[i]
        # If the map is empty (sentinel value -1), skip it
        if bbox_i[0] == -1:
            seen[i] = True
            continue

        # Vectorized bounding box overlap: compare bbox_i against all
        # remaining bboxes at once, then filter by not-seen and j > i
        overlap_mask = bboxes_overlap(bbox_i, bboxes)
        overlap_mask[:i + 1] = False   # only j > i
        overlap_mask[seen] = False     # skip already-clustered maps
        # Exclude empty maps (sentinel -1)
        overlap_mask[bboxes[:, 0] == -1] = False

        # Start the cluster with map i
        matches = [i]

        candidates = np.where(overlap_mask)[0].astype(np.int64)
        if len(candidates) > 0:
            mask = match_one_map(
                flat_amaps[i],
                flat_amaps,
                norms,
                np.float32(threshold),
                candidates
            )
            js = candidates[mask]
            matches.extend(js.tolist())

        matches_list.append(matches)
        seen[matches] = True

    # Any remaining unseen maps form their own single-element clusters
    for i in np.where(~seen)[0]:
        if bboxes[i, 0] != -1:
            matches_list.append([i])

    return matches_list

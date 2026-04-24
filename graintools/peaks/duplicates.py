import numpy as np
from scipy.spatial import KDTree

def remove_duplicates(peaklist, tol=0.5):
    """Remove duplicate peaks that lie within a given tolerance.

    For each group of peaks whose (X, Y) positions are within `tol` of
    each other, keep only the one closest to the group center (i.e. the
    first one found by the KDTree query, which is the seed of the group).

    Unlike segmentation.lut._remove_duplicates, this function operates
    on full peak arrays (not just positions) and keeps an existing row
    rather than computing a mean position.

    Args:
        peaklist (np.ndarray): Array of shape (N, M) where the first two
                               columns are (X, Y) detector coordinates.
        tol            (float): Distance threshold. Peaks within this
                                distance are considered duplicates.
                                Defaults to 0.5.

    Returns:
        np.ndarray: Array of shape (K, M) with K <= N unique peaks.
    """
    if len(peaklist) == 0:
        return peaklist

    peak_positions = peaklist[:, :2]

    tree = KDTree(peak_positions)
    used = np.zeros(len(peaklist), dtype=bool)
    unique_positions = []

    for i, peak in enumerate(peak_positions):
        if used[i]:
            continue
        neighbors = tree.query_ball_point(peak, r=tol)
        used[neighbors] = True
        unique_positions.append(peaklist[i, :])

    return np.array(unique_positions)

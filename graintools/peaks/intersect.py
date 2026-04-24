import numpy as np
from scipy.spatial import KDTree

def intersect(peaklist1, peaklist2, tol=1.0):
    """Return peaks from peaklist1 that also appear in peaklist2.

    A peak in peaklist1 is considered present in peaklist2 if any peak
    in peaklist2 lies within `tol` of its (X, Y) position.

    Args:
        peaklist1 (np.ndarray): Array of shape (N, M), first two columns
                                are (X, Y) coordinates.
        peaklist2 (np.ndarray): Array of shape (P, >=2), first two columns
                                are (X, Y) coordinates.
        tol            (float): Distance threshold. Defaults to 1.0.

    Returns:
        np.ndarray: Subset of peaklist1, shape (K, M), containing only
                    peaks that have a match in peaklist2.
    """
    if len(peaklist2) == 0:
        return np.empty((0, peaklist1.shape[1]))

    peak_positions1 = peaklist1[:, :2]
    peak_positions2 = peaklist2[:, :2]

    tree = KDTree(peak_positions1)

    # For each peak in peaklist2, find all peaks in peaklist1 within tol
    neighbors = tree.query_ball_point(peak_positions2, r=tol)

    # Flatten and deduplicate the matched indices
    matched = []
    for idx_list in neighbors:
        matched.extend(idx_list)

    if len(matched) == 0:
        return np.empty((0, peaklist1.shape[1]))

    intersection_idx = np.unique(matched)
    return peaklist1[intersection_idx]

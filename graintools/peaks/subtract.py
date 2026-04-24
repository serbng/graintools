import numpy as np
from scipy.spatial import KDTree

def subtract(peaklist1, peaklist2, tol=1.0):
    """Remove from peaklist1 any peak that appears in peaklist2.

    A peak in peaklist1 is removed if any peak in peaklist2 lies within
    `tol` of its (X, Y) position.

    Args:
        peaklist1 (np.ndarray): Array of shape (N, M), first two columns
                                are (X, Y) coordinates.
        peaklist2 (np.ndarray): Array of shape (P, >=2), first two columns
                                are (X, Y) coordinates.
        tol            (float): Distance threshold. Defaults to 1.0.

    Returns:
        np.ndarray: Subset of peaklist1, shape (K, M), with matched
                    peaks removed.
    """
    if len(peaklist2) == 0:
        return peaklist1

    peak_positions1 = peaklist1[:, :2]
    peak_positions2 = peaklist2[:, :2]

    tree = KDTree(peak_positions1)

    # For each peak in peaklist2, find all peaks in peaklist1 within tol
    neighbors = tree.query_ball_point(peak_positions2, r=tol)

    # Flatten and deduplicate the indices to remove
    to_remove = []
    for idx_list in neighbors:
        to_remove.extend(idx_list)

    if len(to_remove) == 0:
        return peaklist1

    to_remove = np.unique(to_remove)
    return np.delete(peaklist1, to_remove, axis=0)

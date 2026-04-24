import numpy as np
from scipy.spatial import KDTree

def _build_kdtrees(dataset):
    """Build a KDTree for each peaklist in the dataset.

    Args:
        dataset (list[np.ndarray]): Peak lists, each with (X, Y) in the
                                    first two columns.

    Returns:
        list[KDTree or None]: One tree per peaklist, None for empty lists.
    """
    kdtrees = []
    for peaklist in dataset:
        if len(peaklist) > 0:
            tree = KDTree(peaklist[:, :2])
        else:
            tree = None
        kdtrees.append(tree)
    return kdtrees

def track(peaklists, positions, tol, use_intensity=False):
    """Track peak positions across a list of peaklists.

    For each peaklist, find the peak closest to each specified position
    within the given tolerance. When multiple candidates exist, select
    by proximity or intensity continuity.

    Args:
        peaklists (list[np.ndarray]): Peak lists, each of shape (N, M)
            where the first two columns are (X, Y) coordinates. If
            use_intensity is True, the third column must be intensity.
        positions      (array-like): A single (X, Y) position or an
            array of shape (P, 2).
        tol                 (float): Search radius in pixels.
        use_intensity        (bool): When multiple matches are found,
            pick the one closest in intensity to the previous match.
            Defaults to False.

    Returns:
        np.ndarray or list[np.ndarray]:
            - If a single position is given: array of shape
              (len(peaklists), M) with NaN where no match was found.
            - If multiple positions: a list of such arrays, one per
              position.
    """
    # Ensure positions is at least 2D (so a single (x, y) becomes shape (1,2))
    positions = np.atleast_2d(positions)
    num_positions = positions.shape[0]

    # Number of columns in each peaklist (e.g. 2 or 3)
    M = peaklists[0].shape[1]
    num_peaklists = len(peaklists)

    kdtrees = _build_kdtrees(peaklists)

    # Preallocate results: (num_peaklists, M, num_positions)
    results = np.full((num_peaklists, M, num_positions), np.nan)

    for i, (peaklist, tree) in enumerate(zip(peaklists, kdtrees)):
        if tree is None or len(peaklist) == 0:
            continue

        # Query the tree for all positions at once
        idx_list = tree.query_ball_point(positions, r=tol)

        for j, matching_indices in enumerate(idx_list):
            if len(matching_indices) == 0:
                continue

            matching_peaks = peaklist[matching_indices]

            if len(matching_peaks) > 1:
                if use_intensity and i > 0:
                    I_prev = results[i-1, 2, j]

                    if np.isnan(I_prev):
                        chosen_peak = matching_peaks[0]
                    else:
                        I_diffs = np.abs(matching_peaks[:, 2] - I_prev)
                        chosen_peak = matching_peaks[np.argmin(I_diffs)]
                else:
                    # Pick the closest to the target position
                    dists = np.linalg.norm(matching_peaks[:, :2] - positions[j], axis=1)
                    chosen_peak = matching_peaks[np.argmin(dists)]
            else:
                chosen_peak = matching_peaks[0]

            results[i, :, j] = chosen_peak

    if num_positions == 1:
        return results[:, :, 0]
    else:
        return [results[:, :, j] for j in range(num_positions)]

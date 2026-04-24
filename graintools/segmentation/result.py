import numpy as np
import multiprocessing as mp
import h5py

from ..peaks import remove_duplicates
from .amaps import to_binary_image, get_largest_cc

def families_largest_cc(spot_families, shape, order='C'):
    """Clean spot families by keeping only entries in the largest connected component.

    For each spot family, build its appearance map, extract the largest
    connected component, and discard rows whose image index falls outside
    that component. This removes spurious detections that are spatially
    disconnected from the main grain region.

    Args:
        spot_families (list[np.ndarray]): Spot families as built by
            track_positions. Each array has columns
            [image_index, x, y, I, ...].
        shape  (tuple[int]): Scan grid shape (num_rows, num_cols).
        order  ({'C', 'F'}): 'C' for row-major scanning, 'F' otherwise.

    Returns:
        list[np.ndarray]: Filtered spot families with the same structure.
    """
    filtered_families = []
    for family in spot_families:
        if family.size == 0 or family.ndim == 1:
            filtered_families.append(family)
            continue

        image_indices = family[:, 0].astype(int)
        largest_cc = get_largest_cc(to_binary_image(image_indices, shape=shape, order=order))
        cc_indices = np.flatnonzero(largest_cc)

        # Keep only rows whose image index belongs to the largest cc
        to_keep = np.isin(image_indices, cc_indices)
        filtered_families.append(family[to_keep])

    return filtered_families

def grain_contour_and_pattern(matching_families, shape, order='C'):
    """Compute the contour and average pattern of a single grain.

    Given the spot families that belong to the same grain (as determined
    by appearance map matching), combine them into:
    - a binary contour (appearance map) showing where the grain is
    - an average diffraction pattern with one row per unique reflection

    Args:
        matching_families (list[np.ndarray]): Spot families belonging to
            the same grain. Each array has columns
            [image_index, x, y, I, ...].
        shape       (tuple[int]): Scan grid shape (num_rows, num_cols).
        order ({'C', 'F'}, optional): Scan order. Defaults to 'C'.

    Returns:
        tuple: (contour, pattern) where contour is a binary array of
               shape `shape` and pattern is an array of shape (K, M-1)
               with the average peak properties per reflection.
    """
    if matching_families == []:
        return (
            np.array([], dtype=np.uint64),
            np.empty((1, 0), dtype=float)
        )

    image_indices   = []
    spots_avg_props = []
    for family in matching_families:
        image_indices.append(family[:, 0].astype(np.uint64, copy=False))
        spots_avg_props.append(family[:, 1:].mean(axis=0))

    unique_indices = np.unique(np.concatenate(image_indices))

    contour = to_binary_image(unique_indices, shape=shape, order=order)
    pattern = remove_duplicates(np.vstack(spots_avg_props))

    return contour, pattern

def build(spot_families, matching_indices, shape, order='C',
          keep_largest_cc=True, workers=4):
    """Assemble the segmentation result: one (contour, pattern) per grain.

    Combines spot families according to the clustering from find_matches.
    For each cluster, computes the grain's spatial footprint (contour) and
    its average diffraction pattern.

    Args:
        spot_families (list[np.ndarray]): Spot families from track_positions.
        matching_indices (list[list[int]]): Clustering from find_matches.
            Each sub-list contains the indices of spot families that
            belong to the same grain.
        shape           (tuple[int]): Scan grid shape (num_rows, num_cols).
        order ({'C', 'F'}, optional): Scan order. Defaults to 'C'.
        keep_largest_cc (bool, optional): If True, clean each spot family
            by keeping only entries in its largest connected component
            before assembling. Defaults to True.
        workers      (int, optional): Number of parallel workers.
                                      Defaults to 4.

    Returns:
        list[tuple[np.ndarray]]: One (contour, pattern) tuple per grain.
            contour is a binary array of shape `shape`, pattern is an
            array of average peak properties.
    """
    if keep_largest_cc:
        spot_families = families_largest_cc(spot_families, shape=shape, order=order)

    matching_families_list = [
        [spot_families[i] for i in indices] for indices in matching_indices
    ]

    with mp.Pool(workers) as pool:
        result = pool.starmap(
            grain_contour_and_pattern,
            [(x, shape, order) for x in matching_families_list],
            chunksize=1
        )

    return result

def write_toh5(h5path, result, compression='gzip', compression_opts=4):
    """Save segmentation result to an HDF5 file.

    Creates one group per grain (grain0000, grain0001, ...), each
    containing two datasets: 'contour' (the appearance map) and
    'pattern' (the average diffraction pattern).

    Args:
        h5path            (str): Path of the HDF5 file to write.
        result (list[tuple]): List of (contour, pattern) as returned
                                          by build().
        compression       (str, optional): Compression filter.
                                           Defaults to 'gzip'.
        compression_opts  (int, optional): Compression level.
                                           Defaults to 4.
    """
    with h5py.File(h5path, "w") as h5f:
        for i, (contour, pattern) in enumerate(result):
            group = h5f.create_group(f"grain{i:0>4d}")
            group.create_dataset(
                "contour",
                data=contour,
                compression=compression,
                compression_opts=compression_opts,
                dtype=contour.dtype
            )
            group.create_dataset(
                "pattern",
                data=pattern,
                compression=compression,
                compression_opts=compression_opts,
                dtype=pattern.dtype
            )

def read_fromh5(h5path):
    """Load segmentation result from an HDF5 file written by write_toh5.

    Args:
        h5path (str): Path of the HDF5 file to read.

    Returns:
        list[tuple[np.ndarray]]: List of (contour, pattern) per grain,
            in lexicographic order of the grain group names.

    Raises:
        KeyError: If a grain group is missing 'contour' or 'pattern'.
    """
    result = []
    with h5py.File(h5path, "r") as h5f:
        grain_groups = sorted(
            name for name, obj in h5f.items()
            if isinstance(obj, h5py.Group) and name.startswith("grain")
        )
        for gname in grain_groups:
            group = h5f[gname]
            if "contour" not in group or "pattern" not in group:
                raise KeyError(
                    f"Group '{gname}' is missing required datasets "
                    f"'contour' and/or 'pattern'."
                )
            contour = group["contour"][()]
            pattern = group["pattern"][()]
            result.append((contour, pattern))
    return result

import numpy as np
import multiprocess as mp
import h5py
from tqdm import tqdm

from ..peaks import remove_duplicates
from .amaps import to_binary_image, get_largest_cc

def families_largest_cc(spot_families, shape, order='C'):
    """For each of the spot_families, remove the peaks that don't fall within the largest connected component.
    """
    filtered_families = []
    for family in spot_families:
        if family.size == 0:
            filtered_families.append(family)
            continue
        
        image_indices = family[:, 0].astype(int)
        largest_cc = get_largest_cc(to_binary_image(image_indices, shape=shape, order=order))
        cc_indices = np.flatnonzero(largest_cc)  

        # Boolean mask of which rows to keep
        to_keep = np.isin(image_indices, cc_indices)

        filtered_families.append(family[to_keep])

    return filtered_families

def grain_contour_and_pattern(matching_families, shape, order='C'):
    """_summary_

    Args:
        matching_families (list[np.ndarray]): _description_
        shape        (_type_): shape of the dataset
        order (str, optional): 'C' if the indices reference a row-major matrix, 'F' otherwise.
                                See numpy.reshape documentation:
                                https://numpy.org/doc/2.0/reference/generated/numpy.reshape.html

    Returns:
        contour (np.ndarray): 
        pattern (np.ndarray):
    """
    if matching_families == []:
        return (
            np.array([], dtype=np.uint64),
            np.empty((1,0), dtype=float)
        )
    
    image_indices   = []
    spots_avg_props = []
    for family in matching_families:
        image_indices.append(family[:,0].astype(np.uint64, copy=False))
        spots_avg_props.append(family[:,1:].mean(axis=1))
    
    unique_indices = np.unique(np.concatenate(image_indices))
    
    contour = to_binary_image(unique_indices, shape=shape, order=order)
    pattern = remove_duplicates(np.vstack(spots_avg_props))
    
    return contour, pattern
    
def build(spot_families, matching_indices, shape, order='C', keep_largest_cc=True, workers=4):
    """_summary_

    Args:
        spot_families   (list[np.ndarray]): _description_
        matching_indices (list[list[int]]): _description_
        shape                 (tuple[int]): _description_
        order              (str, optional): _description_. Defaults to 'C'.
        keep_largest_cc   (bool, optional): _description_. Defaults to True.
        workers            (int, optional): _description_. Defaults to 4.

    Returns:
        result (list[tuple[np.ndarray, np.ndarray]]): _description_
    """
    if keep_largest_cc:
        spot_families = [
            families_largest_cc(family, shape=shape, order=order) for family in spot_families
        ]
    
    matching_families_list = [
        [spot_families[i] for i in indices] for indices in matching_indices
    ]
    
    with mp.Pool(workers) as pool:
        result = pool.starmap(
            lambda x: grain_contour_and_pattern(x, shape=shape, order=order),
            matching_families_list
        )
    
    return result

def write_toh5(h5path, result, compression='gzip', compression_opts=4):
    """_summary_

    Args:
        h5path (_type_): _description_
        result (_type_): _description_
        compression (str, optional): _description_. Defaults to 'gzip'.
        compression_opts (int, optional): _description_. Defaults to 4.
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
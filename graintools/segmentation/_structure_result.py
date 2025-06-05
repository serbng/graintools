import numpy as np
from tqdm import tqdm
from collections import defaultdict

from numba import njit, types
from numba.typed import Dict, List

from graintools.peaks import remove_duplicates

@njit
def _build_typed_dict(families_list):
    # key   type: int64
    # value type: List of 2D float64 arrays
    typed_dict = Dict.empty(
        key_type=types.int64,
        value_type=types.ListType(types.float64[:]) # each element of the list is a 1D array
    )                                               # when converting this dict to a python one
                                                    # the list of 1D array will be converted in a single 2D array
    
    for fam in families_list:
        indices = fam[:, 0].astype(np.int64) # image indices
        for img_index in indices:
            row_2d = fam[indices == img_index, 1:] # (1, ncols)
            #row_1d = row_2d[0]
            
            if img_index in typed_dict:
                image_peaks = typed_dict[img_index]   
            else:
                image_peaks = List.empty_list(types.float64[:])
                
            image_peaks.append(row_2d)
            typed_dict[img_index] = image_peaks
    
    return typed_dict

# 2) A thin wrapper that 
#    (a) converts your Python list -> Numba List, 
#    (b) calls the njit-compiled function, and 
#    (c) stitches the result back into a plain dict of np.ndarrays.
def _build_dict2(families_list):
    # Prepare dataset for numba njit-ed function
    numba_list = List()
    for fam in families_list:
        numba_list.append(fam.astype(np.float64))
    
    # Use the numba function
    typed_dict = _build_typed_dict(numba_list)
    
    # Convert it into a python dictionary
    family_dict = {}
    for key in typed_dict:
        peaks = typed_dict[key]
        
        family_dict[int(key)] = np.vstack(peaks)
        
    return family_dict

def _build_dict(families_list):
    """Used in graintools.segmentation._structure_result.structure_result.
    
    
    Parameters
    ----------
    families_list list[np.ndarray]: list of spot families that are thought to belong to the same grain
    
    Returns
    -------
    result (dict): dictionary where
                   * keys          [int]: image numbers found in the grain
                   * values [np.ndarray]: array containing the peaks and their properties 
                                          (I, FWHM, orientation, x_dev, y_dev, ...)
                                              
    """
    family_dict = defaultdict(list)
    
    for fam in families_list:
        indices = fam[:, 0].astype(int)
        for idx in np.unique(indices):
            family_dict[idx].append(fam[indices == idx, 1:])
    
    for key in family_dict.keys():
        family_dict[key] = np.vstack(family_dict[key])
    
    return family_dict

def _polish_dict(family_dict, tol, min_nb_spots):
    """Used in graintools.segmentation._structure_result.structure_result.
    
    Given a dictionary built with _build_dict, filter its values by removing eventual duplicate spots and even entire entries if they contain too few peaks.
    
    Parameters
    ----------
    family_dict (dict): dictionary to apply clean up
    tol        (float): tolerance value used when removing the duplicates. A really low value (< 0.5) is sufficient
    min_nb_spots (int): minimum number of spots that an image must have to be kept in the dictionary
    
    Returns
    -------
    result (dict): polished dictionary
    """
    to_remove = []
    for key, value in family_dict.items():
        # Filter n.1
        if tol is not None:
            family_dict[key] = remove_duplicates(value, tol=tol)
        
        if len(family_dict[key]) < min_nb_spots:
            to_remove.append(key)
    
    # Filter n.2
    if min_nb_spots is not None and to_remove != []:
        for key in to_remove:
            del family_dict[key]
    
    return family_dict

def _family_weighed_amap(family_dict, data_shape):
    """Used in graintools.segmentation._rw_result.write_toh5
    
    From a dictionary, supposed to contain data of a grain, build a map with the number of spots present in each image
    
    Parameters
    ----------
    family_dict           (dict): dictionary containing the data of a grain
    data_shape (tuple(int, int)): shape of the dataset
    
    Returns
    -------
    amap (np.ndarray): result in the form of an array with dtype int
    """
    amap = np.zeros(data_shape[0] * data_shape[1], dtype=int)
    
    for key, value in family_dict.items():
        amap[key] = len(value)
        
    return amap.reshape(data_shape).astype(int)

def structure_result(spot_families, match_list, tol=None, min_nb_spots=None):
    """Given the spot families and the lists of the indices that correspond to a match, build a dictionary where
    * keys          [int]: image numbers found in the grain
    * values [np.ndarray]: array containing the peaks and their properties (I, FWHM, orientation, x_dev, y_dev, ...)
    
    Parameters
    ----------
    spot_families list[np.ndarray]: spot families obtained looking around the positions of the LUT, as given by
                                    segmentation.track_positions(dataset, LUT, tol=x)
    match_list     list[list[int]]: lists of indices of spot families recognized as beloging to the same grain
    tol               float | None: if a number is given, for each key, i.e. for each image, remove eventual duplicate spots that may appear within the tolerance
    min_nb_spots        int | None: if a number is given discard the families (/grains) with less than min_nb_spots spots
    
    Returns
    -------
    result  list[dict]: A list with as many dictionaries as number of distinct matches.
    """
    family_dicts = []
    matching_families = [[spot_families[i] for i in matches] for matches in match_list]
    
    for fam in tqdm(matching_families, total=len(matching_families)):
        family_dict = _build_dict(fam)
        
        if tol is not None:
            family_dict = _polish_dict(family_dict, tol=tol, min_nb_spots=min_nb_spots)
        
        if len(family_dict) > 0:
            family_dicts.append(family_dict)
        
    return family_dicts

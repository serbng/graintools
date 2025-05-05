import numpy as np

def filter_spot_families(spot_families, appearance_maps):
    filtered_families = []
    for family, map in zip(spot_families, appearance_maps):
        if family.size == 0:
            filtered_families.append(family)
            continue
        
        # 1) Which scan-positions are in the CC?
        #    flat_indices is a 1D array of all idx where map==1
        cc_indices = np.flatnonzero(map)  

        # 2) Build a Boolean mask of which rows to keep
        all_indices = family[:, 0].astype(int)
        to_keep = np.isin(all_indices, cc_indices)

        # 3) Apply it
        filtered_families.append(family[to_keep])

    return filtered_families
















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

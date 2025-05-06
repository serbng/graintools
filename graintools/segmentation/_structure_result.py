import numpy as np
from collections import defaultdict

from graintools.peaks import remove_duplicates

def _build_dict(families_list):
    family_dict = defaultdict(list)
    set_images = [set(fam[:,0].astype(int)) for fam in families_list]
    image_indices = set.union(*set_images)
    
    for index in image_indices:
        for fam in families_list:
            to_take = np.where(fam[:,0].astype(int) == index)[0]
            
            if len(to_take) > 0:
                family_dict[index].append(fam[to_take, 1:])
        
        family_dict[index] = np.vstack(family_dict[index])
        
    return family_dict

def _polish_dict(family_dict, tol):
    for key, value in family_dict.items():
        family_dict[key] = remove_duplicates(value, tol=tol)
    
    return family_dict

def _family_weighed_amap(family_dict, data_shape):
    amap = np.zeros(data_shape[0] * data_shape[1], dtype=int)
    
    for key, value in family_dict.items():
        amap[key] = len(value)
        
    return amap.reshape(data_shape).astype(int)

def structure_result(spot_families, match_list):
    family_dicts = []
    matching_families = [[spot_families[i] for i in matches] for matches in match_list]
    
    for fam in matching_families:
        family_dicts.append(_build_dict(fam))
        
    return family_dicts

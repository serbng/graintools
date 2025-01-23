import sys, os
sys.path.append("/Users/sergio/Library/CloudStorage/ProtonDrive-sergio.bongiorno@protonmail.com-folder/PhD")
from fileparsing import DatFile, DatFileSeries

import numpy as np
import matplotlib.pyplot as plt
from time import time
from tqdm.autonotebook import tqdm

### COPY PASTED FROM 

def filterby(datfile: DatFile, 
             attr: str = '', 
             rule = lambda x: x,
             filter_dict: dict = {},
             return_fit_params: bool = False,
             overwrite: bool = False):
    """Filter the peaks according to a given rule

    Args:
        attr (str): name of the attribute to filter by
        rule (function): Function that specifies the criterion of the filtering. Should return a boolean!
        filter_dict (dict): alternatively a dictionary can be specified where the key is the attribute and the value the rule to follow. If it is specified, attr and rule are ignored.
        return_fit_params (bool, optional): whether to return all the dat file columns or just the positions of the peaks. Defaults to False.
        overwrite (bool, optional): whether to overwrite the values of the attributes with the new ones. If False, the values that match the filtering rule are returned. Defaults to False.
    """
    attributes = list(datfile._headers_to_attrs().values())
    
    # If the dictionary is specified
    if len(filter_dict) > 0:
        matching_indices = np.full((datfile.number_spots,), True)
        for attr, rule in filter_dict.items():
            matching_indices = np.logical_and(matching_indices,
                                                rule(getattr(datfile, attr)))
    # else, I'm checking only one condition
    else: 
        matching_indices = rule(getattr(datfile, attr))
    
    # If matching_indices is full of False, i.e. nothing matches
    # write proper result and exit
    if not any(matching_indices):
        if overwrite:
            for attribute in attributes:
                setattr(datfile, attribute, np.NaN)
            return
        else:
            shape = (11,) if return_fit_params else (2,)
            return np.full(shape, np.NaN)
    
    # If I want to overwrite the attributes I take a shorter route
    if overwrite:
        for attribute in attributes:
            setattr(datfile, attribute, getattr(datfile, attribute)[matching_indices])
        datfile.number_spots = len(datfile.x_position)
        return
    
    # otherwise go all the way and return proper result
    filtered = {}
    for attribute in attributes:
        filtered[attribute] = getattr(datfile, attribute)[matching_indices]
    
    if return_fit_params:
        return np.vstack(tuple([attribute for attribute in filtered.values()])).T
    else:
        return np.vstack((filtered['x_position'], 
                          filtered['y_position'])).T

datfolder = "/Users/sergio/Documents/phd/file parsing/datfiles"

def boxify(value: np.array, center: float, side: float):
    return np.logical_and(np.greater(value, center - side/2), np.less(value, center + side/2))

if __name__ == '__main__':
    print("Reading files...")
    df = DatFile(os.path.join(datfolder, 'img_5650.dat'))
    dfs = DatFileSeries(datfolder, (0,6561))
    t1 = time()
    for x_pos, y_pos in tqdm(zip(df.x_position, df.y_position), total = df.number_spots):
        filterr = {'x_position': lambda x: boxify(x, x_pos, 4),
                   'y_position': lambda x: boxify(x, y_pos, 4)}
        result = np.empty((0,11))
        for datfile in dfs.datlist:
            temp = datfile.filterby(filter_dict = filterr, return_fit_params = True)
            if temp.shape != (11,):
                distances = np.abs(temp[:,0] - x_pos) + np.abs(temp[:,1] - y_pos)
                temp = temp[distances.argmin()]
            result = np.vstack((result, temp))
        
    t2 = time() - t1
    print(f"Search took {t2:.2f} seconds")
    
    fig, ax = plt.subplots()
    im = ax.imshow(result[:,-1].reshape(81,81))
    plt.colorbar(im)
    plt.show()

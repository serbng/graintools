import h5py
import numpy as np
from tqdm import tqdm

from ._structure_result import _family_weighed_amap

def write_result_tohdf5(grain_dicts, data_shape, filename=None, columns=None):
    
    if filename is None:
        filename = "result.h5"
        
        
    with h5py.File(filename, "w") as f:
        for i, grain in tqdm(enumerate(grain_dicts),
                             total=len(grain_dicts),
                             desc='Writing to file'):
            
            amap = _family_weighed_amap(grain, data_shape)
            
            outer_group = f.create_group(f"grain_{i:0>4d}")
            outer_group.create_dataset("contour", data=amap, compression='gzip', chunks=True)
            
            for image, peaks in grain.items():
                image_group = outer_group.create_group(f"image_{image:0>4d}")
                image_group.create_dataset("peaks", data=peaks, compression='gzip', chunks=True)
                
                if columns is not None:
                    image_group.attrs["columns"] = np.array(columns, dtype='S')
                    
def read_result_fromhdf5(filename):
    result = []  # will map (list_idx, image_idx) → structured array

    with h5py.File(filename, "r") as f:
        for grain in tqdm(f):                 # e.g. "list_0", "list_1", ...
            grain_dict = {}
            grain_index = int(grain.split("_")[1])
            outer_group = f[grain]

            for image in outer_group:       # e.g. "12", "23", …
                if not image.startswith("image"):
                    continue
                image_number = int(image.split("_")[1])
                image_group  = outer_group[image]
                data = image_group["peaks"][()]  # 2D float array
                
                grain_dict[image_number] = data
            
            result.append(grain_dict)

    return result
    
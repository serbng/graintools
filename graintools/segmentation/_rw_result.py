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
            
            outer_group = f.create_group(f"grain_{i:0>3d}")
            outer_group.create_dataset("contour", data=amap, compression='gzip', chunks=True)
            
            for image, peaks in grain.items():
                image_group = outer_group.create_group(f"image_{image:0>4d}")
                image_group.create_dataset("peaks", data=peaks, compression='gzip', chunks=True)
                
                if columns is not None:
                    image_group.attrs["columns"] = np.array(columns, dtype='S')
                    
def read_result_fromhdf5(filename):
    result = {}  # will map (list_idx, image_idx) → structured array

    with h5py.File(filename, "r") as f:
        for group in f:                 # e.g. "list_0", "list_1", …
            group_index = int(group.split("_")[1])
            outer_group = f[group]

            for image in outer_group:       # e.g. "12", "23", …
                image_number = int(image.split("_")[1])
                image_group  = outer_group[image_number]
                data = image_group["peaks"][()]  # 2D float array
                try:
                    cols = [c.decode() for c in image_group.attrs["columns"]]
                
                    # Wrap in a record array for named access:
                    rec = np.rec.fromarrays(data.T, names=",".join(cols))
                    result[(group_index, image)] = rec
                except:
                    result[group_index] = data

    return result
    
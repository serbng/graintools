import numpy as np
from graintools.utils import mesh_points

class Dataset:
    def __init__(self, start_point: tuple, end_point: tuple, step_size: tuple):
        self.start_point = start_point
        self.end_point   = end_point
        self.step_size   = step_size
        self.scan_points = mesh_points(start_point, end_point, step_size)
        self.length      = len(self.scan_points)
        self.scan_shape  = tuple([int((end_point[i] - start_point[i])/step_size[i]) + 1 for i in range(2)])
        self.grain_list  = []
        self.grain_indices_in_image = []
        self.spots = {}
        
    def add_grain(self, grain):
        self.grain_list.append(grain)
        
    def to_image_number(self, i: int, j: int):
        """From scan position indices (i,j) to flattened image number"""
        # index in self.scan_points
        col = (i - self.start_point[0]) / self.step_size[0]
        row = (j - self.start_point[1]) / self.step_size[1]
        return int(row * self.scan_shape[0] + col)
    
    def to_scan_position(self, image_number: int):
        """From flattened image number to scan position (i,j)"""
        return tuple(self.scan_points[image_number])
        
    def grains_in_scan_position(self, i: int, j: int):
        """returns the grains in self.grain_list that belong to image (i,j)"""
        grains = []
        for grain_index in self.grain_indices_in_image[self.to_image_number(i,j)]:
            grains.append(self.grain_list[grain_index])
        return grains
    
    def grains_in_image_number(self, image_number: int):
        """returns the grains in self.grain_list that belong to image image_number"""
        grains = []
        for grain_index in self.grain_indices_in_image[image_number]:
            grains.append(self.grain_list[grain_index])
        return grains
    
    def gather_spots(self, default = None):
        for image_number in range(self.length):
            if default is not None:
                result = default
            else:
                result = np.empty((0,2))
                
            try:
                for grain in self.grains_in_image_number(image_number):
                    result = np.vstack((result, grain.spots))
            except IndexError:
                pass
            
            self.spots[f"image {image_number}"] = result
            
    def spots_in_image(self, image_number: int):
        return self.spots[f"image {image_number}"]
    
    def savetxt(self, path: str, suffix: str = 'img_'):
        for i in range(self.length):
            filename = f"{path}{suffix}{i:0>4d}.txt"
            np.savetxt(filename, self.spots[f"image {i}"], 
                       fmt=["%12.2f", "%10.2f"], header="x_position, y_position")
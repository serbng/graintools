import numpy as np

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path

from LaueTools import lauecore
from LaueTools import CrystalParameters as CP

# Calibration parameters
# [dd, xcen, ycen, xbet, xgam]
calib_params = [82.779, 1024.77, 1128.18, 0.425, 0.342]
kf_direction = "Z>0"
pixel_size   = 0.0734
frame_dims   = [2018., 2016.]
deteictor_diameter = 148.1212


def grain_contour(center: float, scale: float, num_edges: int = 7, r: float = 0.25):
    # number of points in the Path
    N = 3*num_edges + 1
    # There is the initial point and 3 points per cubic bezier curve. Thus, the curve will only pass though n points, which will be the sharp edges, the other 2 modify the shape of the bezier curve

    angles = np.linspace(0, 2*np.pi, N)
    codes  = np.full(N, Path.CURVE4)
    codes[0] = Path.MOVETO

    # Distorted points of the unit circle
    points = np.stack((np.cos(angles), np.sin(angles))).T * (2*r*np.random.random(N) + 1 - r)[:, None]
    # Path vertices
    vertices = center + points * scale
    # Close path onto itself, instead of changing last code to Path.CLOSEPOLY, 
    # which would close the path using a straight line
    vertices[-1,:] = vertices[0,:]
    
    return Path(vertices, codes)

def generate_mesh(start: tuple, end: tuple, step: tuple):
    xpoints = ((end[0] - start[0]) / step[0] + 1) * 1j
    ypoints = ((end[1] - start[1]) / step[1] + 1) * 1j
    
    return np.mgrid[start[0]:end[0]:xpoints,
                    start[1]:end[1]:ypoints].reshape(2,-1).T
    
class Grain:
    def __init__(self):
        
        self.contour = None
        self.orientation = None
        self.material = ''
        self.spots = np.array([])
        
        # self.contour = grain_contour(position, size, 7, 0.25)
        # self.orientation = orientation
        # self.material = '4H-SiC'
        # self.spots = self.simulate()
        
    def set_contour(self, contour: Path):
        self.contour = contour
        
    def set_orientation(self, orientation: np.ndarray):
        self.orientation = orientation
        
    def set_material(self, material: str):
        self.material = material
    
    def set_spots(self):
        self.spots = self.simulate()
        
    def simulate(self, Emin, Emax, calibration_params, **kwargs):
        #TODO check if orientaion and material are set
        simulation_parameters = CP.Prepare_Grain(self.material, self.orientation)
        
        #kwargs should contain
        # kf_direction: str, pixelsize: float, dim: list[2]
        result = lauecore.SimulateLaue_full_np(simulation_parameters, 
                                               Emin, Emax, 
                                               calibration_params,
                                               force_extinction = simulation_parameters[1],
                                               removeharmonics = 1,
                                               **kwargs)
        # ttheta, chi, miller_idx, x_position, y_position, energy
        return np.array([result[3], result[4]]).reshape(-1, 2)

class Dataset:
    def __init__(self, start_point: tuple, end_point: tuple, step_size: tuple):
        self.start_point = start_point
        self.end_point   = end_point
        self.step_size   = step_size
        self.scan_points = generate_mesh(start_point, end_point, step_size)
        self.length      = len(self.scan_points)
        self.scan_shape  = tuple([int(end_point[i] - start_point[i]) for i in range(2)])
        self.grain_list  = []
        self.image2grainnum = []
        self.spots = {'image 0': None}
        
    def add_grain(self, grain: Grain):
        self.grain_list.append(grain)
        
    def image_to_index(self, image_number: tuple):
        cols_per_row = (self.end_point[1] - self.start_point[1])/self.step_size[1] + 1
        # index in self.scan_points
        return int(image_number[0] + image_number[1] * cols_per_row)
        
    def grainindices_in_scanposition(self, image_number: tuple):
        cols_per_row = (self.end_point[1] - self.start_point[1])/self.step_size[1] + 1
        # index in self.scan_points
        scan_index = int(image_number[0] + image_number[1] * cols_per_row)
        
        return self.image2grainnum[scan_index]
    
    def image_to_position(self, image_number: tuple):
        cols_per_row = (self.end_point[1] - self.start_point[1])/self.step_size[1] + 1
        # index in self.scan_points
        scan_index = int(image_number[0] + image_number[1] * cols_per_row)
        return self.scan_points[scan_index]
        
    def image_spots(self, image_number: tuple):
        pass
    
    def simulate(self):
        for i in range(self.length):
            spot_list = np.empty((0,2))
            for grain_index in self.image2grainnum[i]:
                spot_list = np.concatenate((spot_list, self.grain_list[grain_index].spots))
            self.spots[f'image {i}'] = spot_list
        
def random_orientation():
    alpha = np.random.random() * 2*np.pi
    beta  = np.random.random() * 2*np.pi
    gamma = np.random.random() * 2*np.pi
    cosa = np.cos(alpha); sina = np.sin(alpha)
    cosb = np.cos(beta);  sinb = np.sin(beta)
    cosg = np.cos(gamma); sing = np.sin(gamma)

    # Rotation matrix is Rz(gamma) * Ry(beta) * Rx(alpha)
    UB = np.array([[cosb * cosg, sina * sinb*cosg - cosa * sing, cosa*sinb*cosg + sina*sing],
                   [cosb * sing, sina * sinb*sing + cosa * cosg, cosa*sinb*sing - sina*cosg],
                   [  - sinb   , sina * cosb                   , cosa*cosb                 ]])
    return UB

if __name__ == '__main__':
    np.random.seed(9314123)
    # Grain position and size
    print("Generating dataset...", end = "\r")
    grain_pos = generate_mesh((-2, -2), (42, 42), (5, 5))
    grain_num = len(grain_pos)
    grain_size = np.random.rand(grain_num) * 3 + 3
        
    dataset = Dataset((0,0), (40,40), (0.5, 0.5))

    # Generate grain list
    grain_list = []
    for pos, size in zip(grain_pos, grain_size):
        grain = Grain()
        grain.set_material('4H-SiC')
        grain.set_orientation(np.array([[ 0.75607900390409,   0.124396237091483, -0.642357719169959],
                                        [-0.21333052180773,   0.974721805616837, -0.062410173364872],
                                        [ 0.618736315663338,  0.184020049660725,  0.762640276028682]]))
        grain.set_contour(grain_contour(pos, size))
        grain.set_spots()
        
        dataset.add_grain(grain)
        
    
    for pos in dataset.scan_points:
        grain_indices = []
        for n, grain in enumerate(dataset.grain_list):
            if grain.contour.contains_point(pos):
                grain_indices.append(n)
        dataset.image2grainnum.append(grain_indices)
    
    dataset.simulate()
    
    print("Generating dataset... Done")

    print("Plotting...", end = '\r')
    image = (12,50)
    fig, ax = plt.subplots(1,2, figsize = (12,6))
    for n, grain in enumerate(dataset.grain_list):
        color = 'red' if n in dataset.grainindices_in_scanposition(image) else 'black'
        patch = patches.PathPatch(grain.contour, alpha = 0.3, lw=2, color = color)
        ax[0].add_patch(patch)
    
    image_dot = dataset.image_to_position(image)
    ax[0].scatter(image_dot[0], image_dot[1], marker = 'o', color = 'red', s = 5)
    ax[0].set_aspect('equal')
    ax[0].set_xlim(0, 40)
    ax[0].set_ylim(0, 40)
    
    image_index = dataset.image_to_index(image)
    ax[1].scatter(dataset.spots[f'image {image_index}'][:,0], dataset.spots[f'image {image_index}'][:,1], s = 5)
    ax[1].set_aspect('equal')
    ax[1].set_xlim(0, 2016)
    ax[1].set_ylim(0, 2018)
    ax[1].invert_yaxis()
    
    plt.show()
    print("Plotting... Done")

import numpy as np

def mesh_points(start: tuple, end: tuple, step: tuple):
    xpoints = ((end[0] - start[0]) / step[0] + 1) * 1j
    ypoints = ((end[1] - start[1]) / step[1] + 1) * 1j
    
    return np.mgrid[start[0]:end[0]:xpoints,
                    start[1]:end[1]:ypoints].reshape(2,-1, order = 'F').T
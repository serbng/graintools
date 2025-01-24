import numpy as np
import matplotlib.pyplot as plt
from scipy.special import binom
from LaueTools import CrystalParameters as CP
from LaueTools import lauecore

# Creating closed smooth paths from
# https://stackoverflow.com/questions/50731785/create-random-shape-contour-using-matplotlib

def bernstein(n, k, t):
    return binom(n, k) * t**k * (1.0 - t)**(n - k)

def bezier(points, num=200):
    N = len(points)
    t = np.linspace(0, 1, num=num)
    curve = np.zeros((num, 2))
    for i in range(N):
        curve += np.outer(bernstein(N - 1, i, t), points[i])
    return curve

class Segment():
    def __init__(self, p1, p2, angle1, angle2, **kwargs):
        self.p1 = p1; self.angle1 = angle1
        self.p2 = p2; self.angle2 = angle2
        self.num_points = kwargs.get("num_points", 100)
        radius = kwargs.get("radius", 0.3)
        distance = np.sqrt(np.sum(self.p2 - self.p1)**2)
        # Will be used to calculate the control points
        self.radius = radius*distance
        # [[p1x, p1y], [ctrl1x, ctrl1y], [ctrl2x, ctrl2y], [p2x, p2y]]
        self.points = np.zeros((4,2))
        self.points[0,:] = self.p1
        self.points[3,:] = self.p2
        self.calculate_intermediate_points()

    def calculate_intermediate_points(self):
        self.points[1,:] = self.p1 + np.array([self.radius * np.cos(self.angle1),
                                               self.radius * np.sin(self.angle1)])

        self.points[2,:] = self.p2 + np.array([self.radius * np.cos(self.angle2),
                                               self.radius * np.sin(self.angle2)])

        self.curve = bezier(self.points, self.num_points)

def ccw_sort(points):
    distance    = points - np.mean(points, axis = 0)
    orientation = np.arctan2(distance[:, 0], distance[:, 1]) 
    return points[np.argsort(orientation), :]

def get_curve(points, **kwargs):
    segments = []
    for i in range(len(points)-1):
        seg = Segment(points[i,  :2], 
                      points[i+1,:2], 
                      points[i,   2],
                      points[i+1, 2], **kwargs)
        segments.append(seg)
    curve = np.concatenate([s.curve for s in segments])
    return segments, curve

def bezier_interpolation(a, rad = 0.2, edgy = 0):
    """ Given an array of points *a*, connect them with a third order Bézier curve
    *rad* is a number between 0 and 1 to steer the distance of the control points.
    *edgy* is a parameter which controls how "edgy" the curve is. edgy = 0 is the smoothest."""
    p = np.arctan(edgy)/np.pi + 0.5 
    # sort counterclockwise
    a = ccw_sort(a)
    # append to a the first element to create a closed curve
    a = np.append(a, np.atleast_2d(a[0, :]), axis = 0)
    dist = np.diff(a, axis = 0)
    ang  = np.arctan2(dist[:, 1], dist[:, 0])
    # restrict angles to +- pi/2
    f = lambda ang: (ang >= 0)*ang + (ang < 0)*(ang + 2*np.pi)
    ang = f(ang)
    ang1 = ang
    # Shift position by 1, last one is re-introduced as first
    ang2 = np.roll(ang, 1)
    ang  = p*ang1 + (1 - p)*ang2 + (np.abs(ang2 - ang1) > np.pi) * np.pi
    ang  = np.append(ang, [ang[0]])
    a    = np.append(a, np.atleast_2d(ang).T, axis = 1)

    segments, curve = get_curve(a, radius=rad, method="var")
    x, y = curve.T
    return x, y, a
    
def get_random_points(n = 5, scale = 1, distortion = 0.1):
    """create n random points in the unit circle, then distort them and scale them."""
    angles = np.random.random(n)*2*np.pi
    radii  = 2*distortion * np.random.random(n) + 1 - distortion
    points = np.stack((radii * np.cos(angles), radii * np.sin(angles))).T 
    return scale*points

def random_UB():
    alpha = np.random.random() * 2*np.pi
    beta  = np.random.random() * 2*np.pi
    gamma = np.random.random() * 2*np.pi
    cosa = np.cos(alpha); sina = np.sin(alpha)
    cosb = np.cos(beta);  sinb = np.sin(beta)
    cosg = np.cos(gamma); sing = np.sin(gamma)

    # Rotation matrix is Rz(gamma) * Ry(beta) * Rx(alpha
    UB = np.array([[cosb * cosg, sina * sinb*cosg - cosa * sing, cosa*sinb*cosg + sina*sing],
                   [cosb * sing, sina * sinb*sing + cosa * cosg, cosa*sinb*sing - sina*cosg],
                   [  - sing   , sina * cosb                   , cosa*cosb                 ]])
    return UB

def grain_to_image_indices(x, y, scan_size = (40, 40), step = 0.5):
    # Units expressed in µm
    
    positions = np.mgrid[0:scan_size[0]:(scan_size[0]/step + 1)*1j,
                         0:scan_size[1]:(scan_size[1]/step + 1)*1j].reshape(2,-1).T
    # This returns
    # array([[ 0. ,  0. ],
    #        [ 0. ,  0.5],
    #        [ 0. ,  1. ],
    #        ...,
    #        [40. , 40. ],])
    image_indices = []
    for position in positions:
        if is_inside(position, x, y):
            image_indices.append(position)
    
def is_inside(point, x, y):
    """
    point: []
    """
    definitely_outside = (point[0] < x.min() or point[0] > x.max()) and (point[1] < y.min() or point[1] > y.max())
    
    if definitely_outside:
        return False
    
    

if __name__ == '__main__':
    """Generate a set of grains with variable size
    Assign randomly two UB matrices per grain
    Display the grain boundaries
    Generate the dataset
    """
    
    print("Generating mesh...", end = "\r")
    # Generate boundaries that are equally spaces in a grid (-2, 42)
    # whose dimension is random between 2 and 5 (in terms of radius)
    density = 15j
    centers = np.mgrid[-2:42:density, -2:42:density].reshape(2,-1).T
    number_of_grains = len(centers)
    scales  = np.random.rand(number_of_grains) * 3 + 2
    print("Generating mesh... Done")
    print("Number of grains: ", number_of_grains)

    print("Generating dataset...", end = "\r")
    # Dictionary with dataset info
    dataset = {}
    
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.set_xlim(0,40)
    ax.set_ylim(0,40)
    
    for grain_number, center, scale in zip(range(number_of_grains), centers, scales):
       a = get_random_points(n = 10, scale = scale) + center
       x, y, _ = bezier_interpolation(a, rad = 0.15, edgy = 0.)
       ax.fill(x, y, alpha = 0.5)
       # Save in a dictionary
    #    dataset[f"grain_{grain_number}"] = [ # UB stack
    #                                        [[random_UB(),
    #                                          random_UB()]],
    #                                         # 
    #                                        grain_to_image_indices(x,y)
    #                                       ]
    print("Generating dataset... Done")

    
    print("Plotting...")
    
    plt.show()

# Calibration parameters
# [dd, xcen, ycen, xbet, xgam]
calib_params = [82.779, 1024.77, 1128.18, 0.425, 0.342]
kf_direction = "Z>0"
pixel_size   = 0.0734
frame_dims   = (2018, 2016)
deteictor_diameter = 148.1212

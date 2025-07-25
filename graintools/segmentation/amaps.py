import numpy as np
import cv2 as cv
from copy import deepcopy

def to_binary_image(positions, shape):
    """Returns a matrix of given shape, where
        matrix[i,j] = 1, if peak is present in image[i,j]
        matrix[i,j] = 0 otherwise
        
    Parameters
    ----------
    positions  np.ndarray: flattened array with the index of the images where a given peak was found
    shape           tuple: size of the resulting image in pixels
    
    Example
    ----------
    >>> to_binary_image(np.array([3,5,7]), (3,3))
    array([[0, 0, 0],
           [1, 0, 1],
           [0, 1, 0]], dtype=uint8)
    """
    positions = positions.astype(np.uint64)
    # Linear array to be reshaped later
    image = np.zeros(shape[0]*shape[1], dtype=np.uint8)
    image[positions] = 1
    return image.reshape(shape)

def _largest_cc_label(stats):
    """Return the label of the largest connected component, after the background. 
    (cv2.connectedComponentWithStats() does not guarantee that the largest component
    has index 1)
    
    Parameters
    ----------
    stats  np.ndarray: statistics on the result of connected component analysis 
                       as returned by cv2.connectedComponentWithStats()

    Returns
    ----------
    label    np.int64: label value, i.e. the index of the row of the stats array
                       corresponding to the largest connected component
    """
    # Order goes from smallest to largest. 
    # The background is expected to have the largest area, so the largest blob is the second last
    # (Background index would be -1)                                                     │
    return np.argsort(stats[:, cv.CC_STAT_AREA])[-2] # <─────────────────────────────────┘

def _get_cc(labeled_image, label):
    """Return only the components with the specified label.
    
    Parameters
    ----------
    labeled_image  np.ndarray: labeled image resulting from connected component analysis
                               as returned by cv2.connectedComponentWithStats()
                               
    Returns
    ----------
    out            np.ndarray: out[i,j] = 1 if (i,j) in component, 0 otherwise
    """
    return np.where(labeled_image != label, 0, 1).astype(np.uint8)

def get_largest_cc(image):
    """Perform connected component analysis and return a binary image with the largest
    component (after the background).

    Parameters
    ----------
    image    np.ndarray: array with dtype np.uint8 containing image data

    Returns:
    out      np.ndarray: array with data of the largest connected component
    """
    if np.count_nonzero(image) > image.size/2:
        return image # if the image has more ones than zeros do nothing
    
    num_labels, labeled_image, stats, centroids = cv.connectedComponentsWithStats(image)
    return _get_cc(labeled_image, _largest_cc_label(stats))
import numpy as np
from scipy.ndimage import label

def to_binary_image(indices, shape, order='C'):
    """Build a binary image from linear indices.

    Construct a 2D array of zeros with ones at the positions specified by
    the linear indices. This converts a list of image numbers (from a spot
    family) into a spatial map over the scan grid.

    Args:
        indices (np.ndarray): Linear indices whose positions will be set to 1.
        shape    (tuple[int]): Shape of the scan grid (num_rows, num_cols).
        order    ({'C', 'F'}): 'C' for row-major (scan row by row), 'F' for
                               column-major. See numpy.reshape docs.

    Returns:
        np.ndarray: Binary image of shape `shape` with dtype uint8.

    Example:
        >>> to_binary_image(np.array([3, 5, 7, 8]), (3, 4))
        array([[0, 0, 0, 1],
               [0, 1, 0, 1],
               [1, 0, 0, 0]], dtype=uint8)

        >>> to_binary_image(np.array([3, 5, 7, 8]), (3, 4), order='F')
        array([[0, 1, 0, 0],
               [0, 0, 1, 0],
               [0, 1, 1, 0]], dtype=uint8)
    """
    image = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    image[indices.astype(np.uint64)] = 1
    return image.reshape(shape, order=order)

def get_largest_cc(image):
    """Keep only the largest connected component of a binary image.

    Performs connected component analysis with 8-connectivity and retains
    only the component with the most pixels. Background (zeros) is never
    counted as a component — scipy.ndimage.label assigns label 0 to
    background and labels 1..N to foreground components — so even if a
    grain covers most of the scan, it is correctly identified.

    Args:
        image (np.ndarray): Binary image with dtype uint8.

    Returns:
        np.ndarray: Binary image containing only the largest connected
                    component, with dtype uint8.
    """
    # 8-connectivity: a 3x3 structuring element of ones
    structure = np.ones((3, 3), dtype=int)
    labeled_image, num_labels = label(image, structure=structure)

    if num_labels == 0:
        return image

    # Find the label with the most pixels
    # labels go from 1 to num_labels (0 is background)
    areas = np.bincount(labeled_image.ravel())[1:]  # skip background
    largest_label = np.argmax(areas) + 1             # +1 because we skipped 0

    return (labeled_image == largest_label).astype(np.uint8)

def bounding_box(images):
    """Compute the bounding box of the nonzero region of binary images.

    Accepts a single 2D image or a stack of images (3D array). For each
    image, returns [row_min, row_max, col_min, col_max] such that all
    nonzero pixels lie within those bounds.

    Args:
        images (np.ndarray): A single binary image of shape (M, M) or a
                             stack of shape (N, M, M).

    Returns:
        np.ndarray or None:
            - For a single image: array of shape (4,) with
              [row_min, row_max, col_min, col_max], or None if the
              image is entirely zero.
            - For a stack: array of shape (N, 4). Images that are
              entirely zero get [-1, -1, -1, -1] as a sentinel.
    """
    if images.ndim == 2:
        rows = np.any(images, axis=1)
        cols = np.any(images, axis=0)

        if not rows.any():
            return None

        row_min, row_max = np.where(rows)[0][[0, -1]]
        col_min, col_max = np.where(cols)[0][[0, -1]]

        return np.array([row_min, row_max, col_min, col_max], dtype=np.int32)

    # Stack of images: shape (N, num_rows, num_cols)
    N, num_rows, num_cols = images.shape
    bboxes = np.full((N, 4), -1, dtype=np.int32)

    # For each image, check which rows/cols have any nonzero pixel
    rows_any = np.any(images, axis=2)  # (N, num_rows)
    cols_any = np.any(images, axis=1)  # (N, num_cols)

    # Mask of non-empty images
    nonempty = np.any(rows_any, axis=1)  # (N,)

    # argmax on a boolean array returns the index of the first True
    # To find the last True, flip and compute: length - 1 - argmax(flipped)
    bboxes[nonempty, 0] = np.argmax(rows_any[nonempty], axis=1)
    bboxes[nonempty, 1] = num_rows - 1 - np.argmax(rows_any[nonempty, ::-1], axis=1)
    bboxes[nonempty, 2] = np.argmax(cols_any[nonempty], axis=1)
    bboxes[nonempty, 3] = num_cols - 1 - np.argmax(cols_any[nonempty, ::-1], axis=1)

    return bboxes

def bboxes_overlap(bbox1, bbox2):
    """Check whether bounding boxes overlap.

    Two boxes overlap if and only if they overlap in both the row and
    column dimensions. This is a necessary condition for two appearance
    maps to have nonzero cosine similarity.

    Accepts either a single bounding box or a stack of bounding boxes
    for bbox2, enabling vectorized comparison of one box against many.

    Args:
        bbox1 (np.ndarray): A single bounding box, shape (4,).
                            [row_min, row_max, col_min, col_max].
        bbox2 (np.ndarray): A single bounding box of shape (4,) or a
                            stack of shape (N, 4).

    Returns:
        bool or np.ndarray:
            - If bbox2 is shape (4,): a single bool.
            - If bbox2 is shape (N, 4): a boolean array of shape (N,).
    """
    if bbox2.ndim == 1:
        rows_overlap = bbox1[0] <= bbox2[1] and bbox2[0] <= bbox1[1]
        cols_overlap = bbox1[2] <= bbox2[3] and bbox2[2] <= bbox1[3]
        return bool(rows_overlap and cols_overlap)

    # Vectorized: bbox1 is (4,), bbox2 is (N, 4)
    rows_overlap = (bbox1[0] <= bbox2[:, 1]) & (bbox2[:, 0] <= bbox1[1])
    cols_overlap = (bbox1[2] <= bbox2[:, 3]) & (bbox2[:, 2] <= bbox1[3])
    return rows_overlap & cols_overlap

# import numpy as np
# import cv2 as cv
# import multiprocessing as mp
# import matplotlib.pyplot as plt
# from pandas import DataFrame
# from file_parsing import DatFileSeries
# from data_visualization import draw_colorbar
# from configtools import _tqdm_kwargs
# from time import time
# from tqdm import tqdm
# from copy import deepcopy

# _nb_cpus = mp.cpu_count()

# def track_peak(dfs, peak_position: tuple, boxsizes: tuple):
#     peak_x, peak_y = peak_position[0], peak_position[1]
#     boxsize_x, boxsize_y = boxsizes[0], boxsizes[1]
    
#     mask = {'x_position': lambda x: (x > peak_x - boxsize_x/2) & (x < peak_x + boxsize_x/2),
#             'y_position': lambda x: (x > peak_y - boxsize_y/2) & (x < peak_y + boxsize_y/2)}
    
#     nb_attributes = dfs.datlist[0].data_asarray.shape[1]
    
#     peaks = np.empty((0,nb_attributes + 1))
    
#     for i, datfile in enumerate(dfs.datlist):
#         #filtering
#         matching_indices = np.full((datfile.number_spots,), True)
#         for attribute, rule in mask.items():
#             matching_indices = np.logical_and(matching_indices,
#                                               rule(getattr(datfile, attribute)))
        
#         # If nothing matches    
#         if not any(matching_indices):
#             continue
        
#         result = datfile.data_asarray[matching_indices]
        
#         if len(result) > 1:
#             distance_x = np.abs(result[:, 0] - peak_x)
#             distance_y = np.abs(result[:, 1] - peak_y)
        
#             result = result[np.argmin(distance_x + distance_y), :]
            
#         peaks = np.vstack((peaks, np.append(i, result)))
        
#     return peaks

# def generate_mesh(start: tuple, end: tuple, step: tuple):
#     xpoints = ((end[0] - start[0]) / step[0] + 1) * 1j
#     ypoints = ((end[1] - start[1]) / step[1] + 1) * 1j
    
#     return np.mgrid[start[0]:end[0]:xpoints,
#                     start[1]:end[1]:ypoints].reshape(2,-1, order = 'F').T



# def to_binary_image(positions, shape):
#     """Returns a matrix of given shape, where
#         matrix[i,j] = 1, if peak is present in image[i,j]
#         matrix[i,j] = 0 otherwise
        
#     Parameters
#     ----------
#     positions  np.ndarray: flattened array with the index of the images where a given peak was found
#     shape           tuple: size of the resulting image in pixels
    
#     Example
#     ----------
#     >>> to_binary_image(np.array([3,5,7]), (3,3))
#     array([[0, 0, 0],
#            [1, 0, 1],
#            [0, 1, 0]], dtype=uint8)
#     """
#     image = np.zeros(shape, dtype=np.uint8)
#     for position in positions:
#         i = int(position // shape[0])
#         j = int(position  % shape[1])
#         image[i,j] = 1    
#     return image


# def remove_duplicates(arr, tol=0.1):
#     """Go through the peak list arr and, for each peak position, remove the peaks whose manhattan distance is smaller than tol
#     """   
#     total  = len(arr)-1
    
#     t0 = time()
#     to_remove = []
#     for i, (x, y) in enumerate(arr[:,:2]):
#         to_print = f"Progress: {i: >6d}/{total: <6d}. "
#         if i in to_remove:
#             continue
            
#         indices  = (arr[:,0] < x+tol) & (arr[:,0] > x-tol) & (arr[:,1] > y-tol) &  (arr[:,1] < y+tol)
#         indices  = np.where(indices == True)[0]

#         if len(indices) <= 1:
#             print(to_print, end = '\r')
#             continue
        
#         #arr = np.delete(arr, indices, axis=0)
#         # keep track of all indices that have been removed to skip searches for peaks already removed
#         to_remove.extend(indices[1:])
        
#         to_print += f"Removing {len(to_remove): >6d} spots. "
#         print(to_print, end = '\r')
    
#     t1 = time() - t0
#     m = int(t1 // 60)
#     s = int(t1  % 60)
#     print(f"\nDone. It took {m}min(s) and {s}seconds.")
    
#     return np.delete(arr, to_remove, axis=0)

# def remove_duplicates_np(peaklist, **kwargs):
#     x_position = peaklist[:,0]
#     y_position = peaklist[:,1]
#     nb_peaks   = len(peaklist)
    
    
    
#     for x, y in zip(x_position, y_position):
#         indices = np.logical_and(np.isclose(x, np.ones(nb_peaks)*x, **kwargs),
#                                  np.isclose(y, np.ones(nb_peaks)*y, **kwargs))
#         if len(indices) <= 2:
#             continue
        
    
#         np.delete()
    
# def build_LUT(df):
#     pass


# def _largest_cc_label(stats):
#     """Return the label of the largest connected component, after the background. 
#     (cv2.connectedComponentWithStats() does not guarantee that the largest component
#     has index 1)
    
#     Parameters
#     ----------
#     stats  np.ndarray: statistics on the result of connected component analysis 
#                        as returned by cv2.connectedComponentWithStats()

#     Returns
#     ----------
#     label    np.int64: label value, i.e. the index of the row of the stats array
#                        corresponding to the largest connected component
#     """
#     # Order goes from smallest to largest. 
#     # The background is expected to have the largest area, so the largest blob is the second last
#     # (Background index would be -1)                                                     │
#     return np.argsort(stats[:, cv.CC_STAT_AREA])[-2] # <─────────────────────────────────┘

# def _get_cc(labeled_image, label):
#     """Return only the components with the specified label.
    
#     Parameters
#     ----------
#     labeled_image  np.ndarray: labeled image resulting from connected component analysis
#                                as returned by cv2.connectedComponentWithStats()
                               
#     Returns
#     ----------
#     out            np.ndarray: out[i,j] = 1 if (i,j) in component, 0 otherwise
#     """
#     return np.where(labeled_image != label, 0, 1).astype(np.uint8)

# def get_largest_cc(image):
#     """Perform connected component analysis and return a binary image with the largest
#     component (after the background).

#     Parameters
#     ----------
#     image    np.ndarray: array with dtype np.uint8 containing image data

#     Returns:
#     out      np.ndarray: array with data of the largest connected component
#     """
#     num_labels, labeled_image, stats, centroids = cv.connectedComponentsWithStats(image)
#     return _get_cc(labeled_image, _largest_cc_label(stats))
    
# def filter_by_length(families, length=100, inplace=True):
#     if not inplace:
#         families = deepcopy(families)
    
#     to_remove = []
#     for i, family in enumerate(families):
#         if len(family) < length:
#             to_remove.append(i)
    
#     for i in reversed(to_remove):
#         del families[i]
        
#     if not inplace:
#         return families
    
# def filter_by_cc_area():
#     pass

# def filter_by_cc_aspect_ratio():
#     pass

# def filter_by_largest_cc_size(images, minsize=None, return_excluded=False):
#     # If not specified, choose 1% of the image area
#     if minsize is None:
#         minsize = int(0.01 * images.shape[1] * images.shape[2])
        
#     to_remove = []
#     for i, image in enumerate(images):
#         # Compute connected components
#         num_labels, labeled_image, stats, centroids = cv.connectedComponentsWithStats(image)
#         # If largest component is too small, store its position in the image stack 
#         if stats[_largest_cc_label(stats), cv.CC_STAT_AREA] < minsize:
#             to_remove.append(i)       
#     to_remove = np.array(to_remove, dtype = np.uint32)
    
#     if return_excluded:
#         return np.delete(images, to_remove, axis=0), images[to_remove]
    
#     return np.delete(images, to_remove, axis=0)

# def filter_cc_area():
#     pass

# def filter_cc_aspect_ratio():
#     pass

# def dot_product_norm(arr1, arr2):
#     """Normalized dot product of two binary images"""
#     norm_arr = arr1 if np.count_nonzero(arr1) > np.count_nonzero(arr2) else arr2
#     return (np.multiply(arr1, arr2).sum()) / (np.multiply(norm_arr, norm_arr).sum())

# def dot_product(arr1, arr2):
#     return np.multiply(arr1, arr2).sum()

# def size_difference(arr1, arr2):
#     """Return size_difference (in percentage) between two arrays of equal shape
#     (np.count_nonzero(arr1) - np.count_nonzero(arr2))/np.count_nonzero(arr1)
#     """
#     size1, size2 = np.count_nonzero(arr1), np.count_nonzero(arr2)
#     return abs(size1 - size2)/max(size1, size2)

# def matching_parameters(images, precision=3):
#     size = len(images)
#     dot_products = np.zeros((size, size))
#     size_diffs   = np.zeros((size, size))
    
#     for i, image1 in enumerate(images):
#         for j, image2 in enumerate(images):
#             dot_products[i,j] = dot_product_norm(image1, image2)
#             size_diffs[i,j]   =  size_difference(image1, image2) 
    
#    #width = width of the columns + white spaces + square brackets
#     width =  size*(precision+2)  +   (size-1)   + 2
    
#     with np.printoptions(precision=precision):
#         print(f"┌{'─'*width}┐\n│{'Dot products': ^{width}}│\n└{'─'*width}┘")
#         print(dot_products)
#         print(f"┌{'─'*width}┐\n│{'Size differences [%]': ^{width}}│\n└{'─'*width}┘")
#         print(size_diffs)
    
# def find_match(image1, image_stack, dprod=0.65, sdiff=0.25):
#     matching_indices = []
#     for i, image2 in enumerate(image_stack):
#         if size_difference(image1, image2) > sdiff:
#             continue
#         if dot_product_norm(image1, image2) > dprod:
#             matching_indices.append(i)
#     return matching_indices

# def remove_permutations(index_list):
#     """From a list of lists of indices, remove the lists that differ only by permutation of the elements.
    
#     Parameters
#     ----------
#     index_list list[list[int]]: 
    
#     Example
#     ----------
#     In [1]: a = [[1,2,3], [2,3,4], [5,6,7], [7,5,6], [3,1,2]]

#     In [2]: remove_permutations(a)
#     Out[2]: [[1, 2, 3], [2, 3, 4], [5, 6, 7]]
#     """
#     old_list = [set(index) for index in index_list]
#     new_list = [old_list[0]]
#     for index in old_list[1:]:
#         if index not in new_list:
#             new_list.append(index)
#     return [list(index) for index in new_list]
        
# def segment(images, min_gsize=None):
#     image_size = images.shape[1] * images.shape[2]
    
#     if min_gsize is None:
#         min_gsize = int(0.01 * image_size)
    
#     print("Getting largest connected components from images... ", end = '')
#     images = np.array([get_largest_cc(image) for image in images])
#     print("Done")
    
#     print("Removing small components... ", end = '')
#     to_remove = []
#     for i, image in enumerate(images):
#         if np.count_nonzero(image) < min_gsize:
#             to_remove.append(i)
#     images = np.delete(images, to_remove, axis=0)
#     print(f"Done\nRejected {len(to_remove)} images")
        
#     print("Matching... ", end = '')
#     iterator = tqdm(zip(images, itertools.repeat(images)), total = len(images), desc = 'Progress', **ct._tqdm_kwargs)
#     with mp.Pool(_nb_cpus) as pool:
#         indices_list = pool.starmap(find_match, iterator, chunksize=1)
    

    
        
# # ---------------------------------------------------------------------------- #


# class SpotFamily:
#     def __init__(self, **kwargs):
#         self._columns = ['image_number',
#                          'x_position',
#                          'y_position',
#                          'intensity',
#                          'intensity_sub',
#                          'fwhm_major_axis',
#                          'fwhm_minor_axis',
#                          'inclination',
#                          'x_deviation',
#                          'y_deviation',
#                          'intensity_background',
#                          'intensity_maximum']
        
#         for col in self._columns:
#             setattr(self, col, np.empty((0,)))
        
#         if len(kwargs.keys()) > 0:
#             self.set(**kwargs)
        
#         self.data = self._update_data()
#         self.score = 0
    
#     def __str__(self):
#         return DataFrame(self._update_data(), columns=self._columns).to_string()
    
#     def __len__(self):
#         return len(self._update_data())
        
#     def _update_data(self):
#         self.data = np.array([getattr(self, attr) for attr in self._columns]).T
#         return self.data
    
#     def set(self, **kwargs):
#         try:
#             row = kwargs.pop('row')
#             if len(row) != len(self._columns):
#                 print(f"If a row is specified, an array ({len(self._columns)},) is expected with entries:")
#                 print(*[col + '\n' for col in self._columns])
#                 return
#             else:
#                 for i, col in enumerate(self._columns):
#                     setattr(self, col, np.append(getattr(self, col), row[i]))
#         except KeyError:
#             for col in self._columns:
#                 setattr(self, col, np.append(getattr(self, col), kwargs.pop(col, None)))
                
#     def scan_positions(self, start_point: tuple, end_point: tuple, steps: tuple):
#         pass
    
#     def peak_positions(self):
#         return np.stack((self.x_position, self.y_position)).T
    
#     def savetxt(self, filename: str):
#         pad = 2 # this is because the header starts with '# '
#         header = ''
#         fmts   = [] 
#         for col in self._columns:
#             header += f'{col} '
#             fmts.append(f'%{len(col)}.2f')
        
#         # modify first formatter to shift first columns $pad caracters to the left
#         fmts[0] = f'%{len(self._columns[0]) + pad}.2f'
            
#         np.savetxt(filename, self._update_data(), header = header, fmt = fmts)
        
#     def loadtxt(self, filename: str):
#         arr = np.loadtxt(filename)
#         if arr.shape[1] != len(self._columns):
#             raise(ValueError, f'Expected {len(self._columns)} columns, got {arr.shape[1]}.')
        
#         for row in self.data:
#             self.set(row = row)
        
#         self.data = arr
    
#     def loadarray(self, arr: np.ndarray):
#         if arr.shape[1] != len(self._columns):
#             raise(ValueError, f'Expected {len(self._columns)} columns, got {arr.shape[1]}.')
#         for row in arr:
#             self.set(row = row)
            
#     def plot(self, sample_x: np.ndarray, sample_y: np.ndarray, attribute: str = 'intensity', ax = None, **kwargs):
#         if sample_x.shape != sample_y.shape:
#             raise(ValueError, f'sample_x shape {sample_x.shape} is different than sample_y shape {sample_y.shape}')
        
#         if attribute not in self._columns:
#             raise(AttributeError, f'SpotFamily does not have attribute {attribute}')
            
#         data_shape = sample_x.shape
#         values = np.full(data_shape, np.NaN)
        
#         for index, image_number in enumerate(self.image_number):
#             i = int(image_number // data_shape[0])
#             j = int(image_number  % data_shape[1])
#             values[i,j] = getattr(self, attribute)[index]
        
#         if ax is None:
#             ax = plt.gca()
#         # pop colorbar kwarg before pcolormesh, because pcolormesh doesn't know it
#         colorbar = kwargs.pop('colorbar', True)
        
#         image = ax.pcolormesh(sample_x, sample_y, values, **kwargs)
#         ax.set_xlabel('sample position [µm]')
#         ax.set_ylabel('sample position [µm]')
#         ax.set_aspect('equal')
#         if colorbar:
#             draw_colorbar(image, ax)
                
#     #TODO create a function to remove the row
    
# class Dataset:
#     def __init__(self, start_point: tuple, end_point: tuple, step_size: tuple):
#         self.start_point = start_point
#         self.end_point   = end_point
#         self.step_size   = step_size
#         self.scan_points = generate_mesh(start_point, end_point, step_size)
#         self.length      = len(self.scan_points)
#         self.scan_shape  = tuple([int((end_point[i] - start_point[i])/step_size[i]) + 1 for i in range(2)])
#         self.grain_list  = []
#         self.grain_indices_in_image = []
#         self.spots = {}
        
#     def add_grain(self, grain: SpotFamily):
#         self.grain_list.append(grain)
        
#     def to_image_number(self, i: int, j: int):
#         """From scan position indices (i,j) to flattened image number"""
#         # index in self.scan_points
#         col = (i - self.start_point[0]) / self.step_size[0]
#         row = (j - self.start_point[1]) / self.step_size[1]
#         return int(row * self.scan_shape[0] + col)
    
#     def to_scan_position(self, image_number: int):
#         """From flattened image number to scan position (i,j)"""
#         return tuple(self.scan_points[image_number])
        
#     def grains_in_scan_position(self, i: int, j: int):
#         """returns the grains in self.grain_list that belong to image (i,j)"""
#         grains = []
#         for grain_index in self.grain_indices_in_image[self.to_image_number(i,j)]:
#             grains.append(self.grain_list[grain_index])
#         return grains
    
#     def grains_in_image_number(self, image_number: int):
#         """returns the grains in self.grain_list that belong to image image_number"""
#         grains = []
#         for grain_index in self.grain_indices_in_image[image_number]:
#             grains.append(self.grain_list[grain_index])
#         return grains
    
#     def gather_spots(self, default = None):
#         for image_number in range(self.length):
#             if default is not None:
#                 result = default
#             else:
#                 result = np.empty((0,2))
                
#             try:
#                 for grain in self.grains_in_image_number(image_number):
#                     result = np.vstack((result, grain.spots))
#             except IndexError:
#                 pass
            
#             self.spots[f"image {image_number}"] = result
            
#     def spots_in_image(self, image_number: int):
#         return self.spots[f"image {image_number}"]
    
#     def savetxt(self, path: str, suffix: str = 'img_'):
#         for i in range(self.length):
#             filename = f"{path}{suffix}{i:0>4d}.txt"
#             np.savetxt(filename, self.spots[f"image {i}"], 
#                        fmt=["%12.2f", "%10.2f"], header="x_position, y_position")  

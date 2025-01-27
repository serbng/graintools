from pandas import DataFrame
import numpy as np
from file_parsing import DatFileSeries
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

def track_peak(dfs, peak_position: tuple, boxsizes: tuple):
    peak_x, peak_y = peak_position[0], peak_position[1]
    boxsize_x, boxsize_y = boxsizes[0], boxsizes[1]
    
    mask = {'x_position': lambda x: np.logical_and(np.greater(x, peak_x - boxsize_x/2),
                                                   np.less(   x, peak_x + boxsize_x/2)),
            'y_position': lambda x: np.logical_and(np.greater(x, peak_y - boxsize_y/2), 
                                                   np.less(   x, peak_y + boxsize_y/2))}
    
    nb_attributes = dfs.datlist[0].data_asarray.shape[1]
    
    peaks = np.empty((0,nb_attributes + 1))
    
    for i, datfile in enumerate(dfs.datlist):
        #filtering
        matching_indices = np.full((datfile.number_spots,), True)
        for attribute, rule in mask.items():
            matching_indices = np.logical_and(matching_indices,
                                              rule(getattr(datfile, attribute)))
        
        # If nothing matches    
        if not any(matching_indices):
            continue
        
        result = datfile.data_asarray[matching_indices]
        
        distance_x = np.abs(result[:, 0] - peak_x)
        distance_y = np.abs(result[:, 1] - peak_y)
        
        result = result[np.argmin(distance_x + distance_y), :]
        peaks = np.vstack((peaks, np.append(i, result)))
        
    return peaks

class SpotFamily:
    def __init__(self, **kwargs):
        self._columns = ['image_number',
                         'x_position',
                         'y_position',
                         'intensity',
                         'intensity_sub',
                         'fwhm_major_axis',
                         'fwhm_minor_axis',
                         'inclination',
                         'x_deviation',
                         'y_deviation',
                         'intensity_background',
                         'intensity_maximum']
        
        for col in self._columns:
            setattr(self, col, np.empty((0,)))
        
        if len(kwargs.keys()) > 0:
            self.set(**kwargs)
        
        self.data = self._update_data()
        self.score = 0
    
    def __str__(self):
        return DataFrame(self._update_data(), columns=self._columns).to_string()
        
    def _update_data(self):
        self.data = np.array([getattr(self, attr) for attr in self._columns]).T
        return self.data
    
    def set(self, **kwargs):
        try:
            row = kwargs.pop('row')
            if len(row) != len(self._columns):
                print(f"If a row is specified, an array ({len(self._columns)},) is expected with entries:")
                print(*[col + '\n' for col in self._columns])
                return
            else:
                for i, col in enumerate(self._columns):
                    setattr(self, col, np.append(getattr(self, col), row[i]))
        except KeyError:
            for col in self._columns:
                setattr(self, col, np.append(getattr(self, col), kwargs.pop(col, None)))
                
    def scan_positions(self, start_point: tuple, end_point: tuple, steps: tuple):
        pass
    
    def peak_positions(self):
        return np.stack((self.x_position, self.y_position)).T
    
    def savetxt(self, filename: str):
        pad = 2 # this is because the header starts with '# '
        header = ''
        fmts   = [] 
        for col in self._columns:
            header += f'{col} '
            fmts.append(f'%{len(col)}.2f')
        
        # modify first formatter to shift first columns $pad caracters to the left
        fmts[0] = f'%{len(self._columns[0]) + pad}.2f'
            
        np.savetxt(filename, self._update_data(), header = header, fmt = fmts)
        
    def loadtxt(self, filename: str):
        arr = np.loadtxt(filename)
        if arr.shape[1] != len(self._columns):
            raise(ValueError, f'Expected {len(self._columns)} columns, got {arr.shape[1]}.')
        
        for row in self.data:
            self.set(row = row)
        
        self.data = arr
    
    def loadarray(self, arr: np.ndarray):
        if arr.shape[1] != len(self._columns):
            raise(ValueError, f'Expected {len(self._columns)} columns, got {arr.shape[1]}.')
        for row in arr:
            self.set(row = row)
            
    def plot(self, sample_x: np.ndarray, sample_y: np.ndarray, attribute: str = 'intensity', ax = None, **kwargs):
        if sample_x.shape != sample_y.shape:
            raise(ValueError, f'sample_x shape {sample_x.shape} is different than sample_y shape {sample_y.shape}')
        
        if attribute not in self._columns:
            raise(AttributeError, f'SpotFamily does not have attribute {attribute}')
            
        data_shape = sample_x.shape
        values = np.full(data_shape, np.NaN)
        
        for index, image_number in enumerate(self.image_number):
            i = int(image_number // data_shape[0])
            j = int(image_number  % data_shape[1])
            values[i,j] = getattr(self, attribute)[index]
        
        if ax is None:
            ax = plt.gca()            
        image = ax.pcolormesh(sample_x, sample_y, values, **kwargs)
        ax.set_xlabel('sample position [µm]')
        ax.set_ylabel('sample position [µm]')
        ax.set_aspect('equal')
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes('right', '5%', pad = 0.1)
        plt.colorbar(image, cax = cbar_ax, orientation = 'vertical')
                
    #TODO create a function to remove the row
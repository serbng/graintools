from pandas import DataFrame

class SpotFamily:
    def __init__(self, **kwargs):
        self._columns = ['x_position',
                         'y_position',
                         'intensity',
                         'intensity_sub',
                         'fwhm_major_axis',
                         'fwhm_minor_axis',
                         'inclination',
                         'x_deviation',
                         'y_deviation',
                         'intensity_background',
                         'intensity_maximum',
                         'image']
        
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
            if len(row) != 12:
                print("If a row is specified, an array (12,) is expected with entries:")
                print(*[col + '\n' for col in self._columns])
            else:
                for i, col in enumerate(self._columns):
                    setattr(self, col, np.append(getattr(self, col), row[i]))
        except KeyError:
            for col in self._columns:
                setattr(self, col, np.append(getattr(self, col), kwargs.pop(col, None)))
                
    def scan_positions(self, start_point, end_point, steps):
        pass
    
    def position(self):
        return np.stack((self.x_position, self.y_position)).T
                
    #TODO create a function to remove the row
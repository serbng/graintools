import numpy as np
import os
import multiprocessing
import itertools
import time
from tqdm import tqdm
from configtools import _tqdm_kwargs
from numpy.linalg import norm

def get_nbdigits_filename(nb_files: int) -> int:
    res_divis = nb_files
    remainder = 0
    nb_digits = 1

    while res_divis > 9:
        res_divis = nb_files // (10 ** nb_digits)
        remainder = nb_files %  (10 ** nb_digits)
        nb_digits += 1

    if res_divis == 1 and remainder == 0: ## i.e., if nb_files is 10^x no need for the extra digit
        return nb_digits - 1
    else:
        return nb_digits
    
######################################################################
  
def clean_string(string: str, substrings: list):
    for substring in substrings:
        string = string.replace(substring, "")
    return string

character_list = ["[", "]", "\n", "#"]

def remove_newline(string: str):
    return string.replace("\n", "")

######################################################################
#                      PARSE A SINGLE DAT FILE                       #
######################################################################

class DatFile:
    def __init__(self, filename: str, **kwargs):
        
        try:
            self.filename = filename
            self.data_asarray = np.loadtxt(filename, skiprows=1, **kwargs)
            self.number_spots = self.data_asarray.shape[0]
            self.number_cols  = self.data_asarray.shape[1]
            
            self._all_columns = ["x_position",
                                "y_position",
                                "intensity",
                                "intensity_sub",
                                "fwhm_major_axis",
                                "fwhm_minor_axis",
                                "inclination",
                                "x_deviation",
                                "y_deviation",
                                "intensity_background",
                                "intensity_maximum"]
            
            # Out of all the available columns, the file had only the first
            # self.number_cols
            self._columns = self._all_columns[:self.number_cols]
            self._set_attributes()
            
        except IOError:
            print(f"Can't find the file \n{filename}")
    
    def _set_attributes(self):
        for attribute, data in zip(self._columns, self.data_asarray.T):
            setattr(self, attribute, data)
    
    def savetxt(self, filename: str):
        pad = 2 # this is because the header starts with '# '
        header  = f'File created at {time.asctime()} with file_parsing.py\n'
        header += f'Comments: nb of peaks {self.data_asarray.shape[0]}\n'
        fmts   = [] 
        for column_number in range(self.data_asarray.shape[1]):
            column = self._columns[column_number]
            header += f'{column} '
            fmts.append(f'%{len(column)}.2f')
        
        # modify first formatter to shift first columns $pad caracters to the left
        fmts[0] = f'%{len(self._columns[0]) + pad}.2f'
            
        np.savetxt(filename, self.data_asarray, header = header, fmt = fmts)
    
    def filterby(self, mask, return_fit_params=False, inplace=False):
        """Filter the peaks according to a given rule(s). Only the peaks that match all the filters are returned.

        Parameters
        ----------
        mask  dict: Contains (attribute_name [str], rule [func]) as (key, value) pairs. 
                    The function needs to be applicable element-wise to numpy arrays and to return booleans.
                    Examples:
                    >>> df = DatFile(filepath)
                    >>> mask = {'intensity': lambda x: x > 10000} 
                    >>> df.filterby(mask)
                    
                    will return only the peaks with a fitted intensity larger than 10k.

                    >>> df = DatFile(filepath)
                    >>> def is_in_box(x, cen, side):
                    ...     return (x > cen - side/2) & (x < cen + side/2)
                    >>> mask = {'x_position': lambda x: is_in_box(x, 1000, 10),
                    ...         'y_position': lambda x: is_in_box(x, 1000, 10)}
                    >>> df.filterby(mask)
                              
                    will return the spots whose position is within a square centered at pixel (1000, 1000) with side 10
                       
                    If no key matches an attribute AttributeError is raised.
                    If there is at least one key that matches an attribute, the others are ignored and the filtering is performed.
                    
        return_fit_params  bool: If False, only the peak positions are returned.
        inplace            bool: If True the class will be overwritten with the filtered values, even if none are found.
        
        Return value
        ----------
        If overwrite is False, returns a pandas.DataFrame, eventually empty.
        if overwrite is True, nothing is returned.
        """
        # Sir, if dictionary is empty, that's a no no
        if len(mask) < 1:
            raise(ValueError, 'mask dictionary must contain at least one entry')
        
        # If the filters don't match the attributes or, that's also a no no
        if len(set(list(mask.keys())) & set(self._columns)) == 0:
            raise(AttributeError, 'No attributes match your filters')
            
        # If an item in mask is not present in self._columns warn the user and remove it
        elif not all([mask in self._columns for mask in mask.keys()]):
            print("Warning, not all input filters match an attribute.")
            unused_masks = list(set(mask.keys() - set(self._columns)))
            for to_remove in unused_masks:
                print(f'Ignoring {to_remove}')
                del mask[to_remove]
        
        # Initializing array with True
        matching_indices = np.ones(self.number_spots, dtype=bool)
        for attr, rule in mask.items():
            matching_indices &= rule(getattr(self, attr))

        # If matching_indices is full of False, i.e. if nothing matches
        # write proper result and exit
        if not any(matching_indices):
            if inplace:
                for attribute in self._columns:
                    setattr(self, attribute, np.NaN)
                return
            else:
                shape = (self.number_cols,) if return_fit_params else (2,)
                return np.full(shape, np.NaN)
        
        # If I want to overwrite the attributes I take a shorter route
        if inplace:
            self.data_asarray = self.data_asarray[matching_indices, :]
            self.number_spots = self.data_asarray.shape[0]
            for attribute in self._columns:
                setattr(self, attribute, getattr(self, attribute)[matching_indices])
            return
        
        # otherwise go all the way and return proper result
        filtered = {}
        for attribute in self._columns:
            filtered[attribute] = getattr(self, attribute)[matching_indices]
        
        if return_fit_params:
            return np.vstack(tuple([attribute for attribute in filtered.values()])).T
        else:
            return np.vstack((filtered['x_position'], filtered['y_position'])).T
             
######################################################################
#                      PARSE DAT FILE SERIES                         #
######################################################################

def _parse_datfile(folderpath: str,
                          file_index: int, 
                          nbdigits_filename: int,
                          file_prefix: str = 'img_', 
                          file_suffix: str = '.dat'):
    
                filename = f"{file_prefix}{file_index:0>{nbdigits_filename}d}{file_suffix}" 
                return DatFile(os.path.join(folderpath, filename))

class DatFileSeries:
    def __init__(self, folderpath: str, 
                       file_indices: tuple, 
                       nbdigits_filename: int = 4,
                       file_prefix: str = 'img_', 
                       file_suffix: str = '.dat',
                       use_multiprocessing: bool = True):
        
        nb_files = file_indices[1] - file_indices[0]
        if nb_files <= 0:
            raise(ValueError,'File indices should be in increasing order')
            
        else:
            self.folderpath   = folderpath
            self.file_indices = file_indices
            self.nb_files     = nb_files
            
            # Parse folder of dat files 
            # The result is a list of DatFile objects in the attribute self.datlist            
            self._parse_folder(folderpath, 
                               file_indices, 
                               nbdigits_filename,
                               file_prefix, 
                               file_suffix,
                               use_multiprocessing)
            
            # Get maximum number of spots in the dat file
            # This is useful to build each matrix with the peak property for all dat
            # files, since every one of them will have a slightly different number
            number_spots_list = [datfile.number_spots for datfile in self.datlist]
            self.number_spots_max = max(number_spots_list)
            
            # Build attributes based on the single dat files
            #self._inherit_attributes()
    
    def _parse_folder(self, folderpath: str, 
                        file_indices: tuple, 
                        nbdigits_filename: int,
                        file_prefix: str, 
                        file_suffix: str,
                        use_multiprocessing: bool):
        
        ###################################
        ##### MULTIPROCESSING VERSION #####
        ###################################
        
        if use_multiprocessing:
            nb_cpus = multiprocessing.cpu_count()
            print(f"Using {nb_cpus} cpus.")
            
            _parse_args = zip(itertools.repeat(folderpath),
                                      range(*file_indices),
                                      itertools.repeat(nbdigits_filename),
                                      itertools.repeat(file_prefix),
                                      itertools.repeat(file_suffix))
            
            with multiprocessing.Pool(nb_cpus) as pool:
                self.datlist = pool.starmap(_parse_datfile,
                                            tqdm(_parse_args, 
                                                 total = len(range(*file_indices)),
                                                 desc  = 'Parsing dat files',
                                                 **_tqdm_kwargs),
                                            chunksize = 1)
                
            if not multiprocessing.active_children():
                print("Done!")
                
        ###################################
        ####### SINGLE CORE VERSION #######
        ###################################
            
        else:
            print("Using a single cpu.")
            datfile_list = []

            for file_index in tqdm(range(*file_indices), 
                                   desc  = 'Parsing dat files',
                                   **_tqdm_kwargs):
                datfile_object = _parse_datfile(folderpath,
                                                file_index,
                                                nbdigits_filename,
                                                file_prefix,
                                                file_suffix)
                
                datfile_list.append(datfile_object)
            
            self.datlist = datfile_list
        
    def _exclude_attributes(self, attributes: list, exclusions: list):
        for excluded_attribute in exclusions:
            try:
                attributes.remove(excluded_attribute)
            except ValueError:
                pass # This means that the string was not in the list which
                     # can happen if fitfile obj didn't ready anything
        return attributes    
        
    def _inherit_attributes(self):
        """Look through the attributes of class DatFile and create corresponding attributes for DatFileSeries containing the values of given fitfile attribute for each parsed datfile"""
        # List of attributes from a datfile loaded on the DatFileSeries class
        # Value chosen to be in the center of the scan
        datfile_attr_list = list(vars(self.datlist[self.nb_files//2]).keys())
        # Remove attributes that are not needed for fitfileseries
        attributes = self._exclude_attributes(datfile_attr_list, ['timestamp',
                                                                  'software'])
        for attr in attributes:
            setattr(self, attr, self._collect_attribute(attr))
            
    def _collect_attribute(self, attr: str):
        # To get the type of the data in the attribute
        try:
            attr_value = getattr(self.datlist[self.nb_files//2], attr)
        except AttributeError:
            raise(AttributeError, f"Can't get the attribute {attr} from the datfiles")
        
        if isinstance(attr_value, (int, float, str)):
            values = []
            for datfile in self.datlist:
                values.append(getattr(datfile, attr))
                
        elif isinstance(attr_value, np.ndarray):
            # Initialize empty array with maximum size possible to host all peaks data
            values = np.zeros((self.nb_files, self.number_spots_max))
            # Iterate over datfile objects to get the value and pad it
            for i, datfile in enumerate(self.datlist):
                attr_value = getattr(datfile, attr)
                pad_width  = self.number_spots_max - len(attr_value)
                values[i]  = np.pad(attr_value, (0, pad_width), constant_values = np.NaN)
        else:
            raise(ValueError, f"Unexpected type ({type(attr_value)}) of attribute {attr}")
        
        return values
                    
    def track(self, position: tuple, radius: float):
        # Initialization: for each file an array np.array([x_position, y_position])
        neighbours = np.full((self.nb_files, 2), np.NaN)
        position   = np.array(position) 
        
        for dat_number, datfile in tqdm(enumerate(self.datlist),
                                        total = self.nb_files,
                                        desc  = 'Progress',
                                        **_tqdm_kwargs):
            
            # matrix with x_position, y_position as columns
            spots = np.vstack((datfile.x_position, datfile.y_position)).T    
            
            # Go through the spots and determine all the spots that fit the
            # criterion. Then keep only the closest one
            track_record = {}
            for spot in spots: #this will take a row at a time. neat! 
                distance = norm(spot - position)
                if distance < radius:
                    track_record[distance] = spot
                    
            try:
                closest = min(track_record.keys())
                neighbours[dat_number] = track_record[closest]
            except ValueError: # Happens when the dictionary is still empty
                pass           # i.e. when no peak match has been found
                 
        return neighbours
    

    
######################################################################
#                      PARSE A SINGLE FIT FILE                       #
######################################################################

class FitFile:
    """Object containing the properties of a fit file

    Attributes
    ----------
    filename : str
        path to the parsed .fit file
    corfile  : str
        path to the .cor file containing the data used for indexing 
    UB: np.ndarray
        Orientation matrix of the crystal. Shape (3,3)
    B0: np.ndarray
        fill_docstring
    UBB0: np.ndarray
        fill_docstring
    element: str
        Name of the material whose lattice parameters are used for indexing
    euler_angles: np.ndarray
        fill_docstring
   
    GrainIndex: str
        fill_docstring
    mean_pixel_deviation: float
        fill_docstring
    number_indexed_spots: int
        fill_docstring
    indexed_hkls: list[str] | should this be kept?
        fill_docstring      |
    
    new_lattice_parameters: np.ndarray
        fill_docstring
        
    a_prime: np.ndarray
        fill_docstring
    b_prime: np.ndarray
        fill_docstring
    c_prime: np.ndarray
        fill_docstring
    astar_prime: np.ndarray
        fill_docstring
    bstar_prime: np.ndarray
        fill_docstring
    cstar_prime: np.ndarray
        fill_docstring
    boa: np.float64
        Lattice parameter ratio b/a
    coa: np.float64
        Lattice parameter ratio c/a

    deviatoric_strain_sample_frame: np.ndarray
        fill_docstring
    deviatoric_strain_crystal_frame: np.ndarray
        fill_docstring
    
    peak: dict
        keys   -> miller indices (e.g. '0 0 6', or '-1 0 11')
        values -> spot_index intensity h k l 2theta Chi Xexp Yexp Energy GrainIndex PixDev
    
    software: str
        fill_docstring
    timestamp: str
        fill_docstring
    CCDdict: dict
        fill_docstring
    Functions:
    """
    
    def __init__(self, filename: str, verbose: bool = False):
        self.filename = filename
        
        try:
            with open(filename, "r") as file:
                self._read_file_header(file)
                self._read_file_body(file)
                self._compute_reciprocal_space()
        except IOError:
            if verbose:
                print(f"Can't find the file \n{filename}")
        
    def _read_file_header(self, file):
        # Sample header
        # ------------------------------------------------------------------------------------
        #Strain and Orientation Refinement from experimental file: /gpfs/jazzy/data/bm32/inhouse/STAFF/SERGIOB/20240702 - ihma513 (SiC)/sample1_tip/corfiles/img_0000.cor
        #File created at Mon Sep  2 14:51:41 2024 with indexingSpotsSet.py
        #Number of indexed spots: 185
        #Element
        #4H-SiC
        #grainIndex
        #G_0
        #Mean Deviation(pixel): 0.174
        
        line = remove_newline(file.readline())
        self.corfile = line.split(": ")[-1]
        
        line = remove_newline(file.readline())
        self.timestamp, self.software = line.lstrip("#File created at ").split(" with ")

    def _read_file_body(self, file):
        """Compare each read line to the dictionary and call the corresponding function to parse it"""
        # Dictionary whose keys are the file entries, and the values are the functions to read them
        file_entries = self._file_entries()
        
        line = file.readline()
        line = clean_string(line, ["\n", "#"])
        
        while line != "\n" and line != "":
            
            try:
                file_entries[line](file, line)
                
                line = file.readline()
                line = clean_string(line, ["\n", "#"])
                
            except KeyError:
                # for entries that have both text and data in the same line
                try:
                    line_beginning = line.split(":")[0]
                    file_entries[line_beginning](file, line)
                    
                    line = file.readline()
                    line = clean_string(line, ["\n", "#"])
                
                # if this doesn't work either, rip    
                except KeyError:
                    print(f"Could not read line: \n{line}")
                    
                    # moving on
                    line = file.readline()
                    line = clean_string(line, ["\n", "#"])
                    
    def _file_entries(self):
        return {# key: file entry to read
                # value: function to read such entry
        "Number of indexed spots": self._number_indexed_spots,
        "Element": self._element,
        "grainIndex": self._grain_index,
        "Mean Deviation(pixel)": self._mean_pixel_deviation,
        "spot_index intensity h k l 2theta Chi Xexp Yexp Energy GrainIndex PixDev": self._peaks_data,
        "spot_index Intensity h k l pixDev energy(keV) Xexp Yexp 2theta_exp chi_exp Xtheo Ytheo 2theta_theo chi_theo Qx Qy Qz grainindex": self._peaks_data,
        "UB matrix in q= (UB) B0 G* ": self._UB,
        "B0 matrix in q= UB (B0) G*": self._B0,
        "UBB0 matrix in q= (UB B0) G* i.e. recip. basis vectors are columns in LT frame: astar = UBB0[:,0], bstar = UBB0[:,1], cstar = UBB0[:,2]. (abcstar as columns on xyzlab1, xlab1 = ui, ui = unit vector along incident beam)": self._UBB0,
        "Euler angles phi theta psi (deg)": self._euler_angles,
        "deviatoric strain in direct crystal frame (10-3 unit)": self._deviatoric_strain_crystal_frame,
        "deviatoric strain in sample2 frame (10-3 unit)": self._deviatoric_strain_sample_frame,
        "new lattice parameters": self._new_lattice_parameters,
        "CCDLabel": self._camera_dict,
        }
    
    def _number_indexed_spots(self, file, line):
        # Sample entry:
        # "#Number of indexed spots: 185"
        self.number_indexed_spots = int(line.split()[-1])
    
    def _element(self, file, line):
        # Sample entry:
        # "#Element"
        # "#4H-SiC"
        line = clean_string(file.readline(), character_list)
        self.element = line
        
    def _grain_index(self, file, line):
        line = clean_string(file.readline(), character_list)
        # throw it in the trash because I don't really want it
    
    def _mean_pixel_deviation(self, file, line):
        # Sample entry:
        # "#Mean Deviation(pixel): 0.174"
        self.mean_pixel_deviation = float(line.split()[-1])
        
    def _peaks_data(self, file, line):
        # sample entry:
        # "##spot_index intensity h k l 2theta Chi Xexp Yexp Energy GrainIndex PixDev"
        # "0.000000 61195.040000 0.000000 0.000000 6.000000 85.780427 0.861945 1023.590000 1196.750000 5.431640 0.000000 0.086716"
        self.peak = {}
        
        for peak_number in range(self.number_indexed_spots):
            line = file.readline().split()
            
            value   = [float(element) for element in line]
            h, k, l = [int(value[i]) for i in range(2,5)]
            key = f"{h} {k} {l}"
            
            self.peak[key] = np.array(value)
            
        self.indexed_hkls_list = list(self.peak.keys())
    
    def _UB(self, file, line):
        # sample entry:
        #
        # "#UB matrix in q= (UB) B0 G*"
        # "#[[-0.639212335 -0.35898807  -0.68001994 ]"
        # "# [ 0.480559684 -0.876755415  0.011069849]"
        # "# [-0.600391523 -0.319949054  0.73197225 ]]"
        
        UB  = []
        
        for line_number in range(3):
            # line is of type list[str]
            line = clean_string(file.readline(), character_list).split()
            # append the type-corrected list of elements
            UB.append([float(elem) for elem in line])
        
        self.UB = np.array(UB)
        
    def _B0(self, file, line):
        # sample entry:
        #
        # "#B0 matrix in q= UB (B0) G*"
        # "#[[ 0.37575676  0.18787838 -0.        ]"
        # "# [ 0.          0.3254149  -0.        ]"
        # "# [ 0.          0.          0.09947279]]"
        
        B0 = []
        
        for line_number in range(3):
            # line is of type list[str]
            line = clean_string(file.readline(), character_list).split()
            # append the type-corrected list of elements
            B0.append([float(elem) for elem in line])
        
        self.B0 = np.array(B0)
    
    def _UBB0(self, file, line):
        # sample entry:
        # 
        # "#UBB0 matrix in q= (UB B0) G* i.e. recip. basis vectors are columns in LT frame: astar = UBB0[:,0], bstar = UBB0[:,1], cstar = UBB0[:,2]. (abcstar as columns on xyzlab1, xlab1 = ui, ui = unit vector along incident beam) "
        # "#[[-0.24018836 -0.23691425 -0.06764348]"
        # "#[ 0.18057355 -0.1950225   0.00110115]"
        # "#[-0.22560118 -0.21691678  0.07281133]]"
        
        UBB0  = []
        
        for line_number in range(3):
            # line is of type list[str]
            line = clean_string(file.readline(), character_list).split()
            # append the type-corrected list of elements
            UBB0.append([float(elem) for elem in line])
        
        self.UBB0 = np.array(UBB0)
    
    def _euler_angles(self, file, line):
        # sample entry:
        #
        # "#Euler angles phi theta psi (deg)"
        # "#[298.044  42.864  89.072]"
        
        line = clean_string(file.readline(), character_list).split()
        
        self.euler_angles = np.array([float(element) for element in line])
    
    def _deviatoric_strain_crystal_frame(self, file, line):
        # sample entry:
        # 
        # "#deviatoric strain in direct crystal frame (10-3 unit)"
        # "#[[-0.18 -0.07 -0.17]"
        # "# [-0.07 -0.36 -0.23]"
        # "# [-0.17 -0.23  0.54]]"
        
        dev_crystal  = []
        
        for line_number in range(3):
            # line is of type list[str]
            line = clean_string(file.readline(), character_list).split()
            # append the type-corrected list of elements
            dev_crystal.append([float(elem) * 1e-3 for elem in line])
        
        self.deviatoric_strain_crystal_frame = np.array(dev_crystal)
    
    def _deviatoric_strain_sample_frame(self, file, line):
        # sample entry:
        # 
        # "#deviatoric strain in sample2 frame (10-3 unit)"
        # "#[[-0.32 -0.11  0.21]"
        # "# [-0.11 -0.24  0.17]"
        # "# [ 0.21  0.17  0.56]]"
        
        dev_sample  = []
        
        for line_number in range(3):
            # line is of type list[str]
            line = clean_string(file.readline(), character_list).split()
            # append the type-corrected list of elements
            dev_sample.append([float(elem) * 1e-3 for elem in line])
        
        self.deviatoric_strain_sample_frame = np.array(dev_sample)
        
    def _new_lattice_parameters(self, file, line):
        # sample entry:
        # "#new lattice parameters"
        # "#[  3.073       3.0727618  10.0603084  90.0125899  90.0198677 120.0106641]"
        line = clean_string(file.readline(), character_list).split()
        
        self.new_lattice_parameters = np.array([float(element) for element in line])
        
    def _camera_dict(self, file, line):
        # sample entry:
        #
        # "#CCDLabel"
        # "#sCMOS"
        # "#DetectorParameters"
        # "#[77.98, 1039.97, 1126.52, 0.433, 0.33]"
        # "#pixelsize"
        # "#0.0734"
        # "#Frame dimensions"
        # "#[2018.0, 2016.0]"
        
        camera_dict = {}
        
        line = clean_string(file.readline(), character_list)
        camera_dict["CCDLabel"] = line
        
        file.readline() # catch "DetectorParameters" string
        line = clean_string(file.readline(), character_list).split(", ")
        camera_dict["DetectorParameters"] = np.array([float(element) for element in line])
        
        file.readline() # catch "pixelsize" string
        line = clean_string(file.readline(), character_list)
        camera_dict["pixelsize"] = float(line)
        
        file.readline() # catch "Frame dimensions" string
        line = clean_string(file.readline(), character_list).split(", ")
        camera_dict["framedim"] = (line[0], line[1])
        
        self.CCDdict = camera_dict
            
    def _compute_reciprocal_space(self):
        # some extra calculations to get the direct and reciprocal lattice basis vector
        # NOTE: the scale of the lattice basis vector is UNKNOWN !!!
        #       they are given here with a arbitrary scale factor
        if not hasattr(self, "UBB0"):
            self.UBB0 = np.dot(self.UB, self.B0)
            
        try:
            self.astar_prime = self.UBB0[:, 0]
            self.bstar_prime = self.UBB0[:, 1]
            self.cstar_prime = self.UBB0[:, 2]

            self.a_prime = np.cross(self.bstar_prime, self.cstar_prime) / np.dot(self.astar_prime, np.cross(self.bstar_prime, self.cstar_prime))
            self.b_prime = np.cross(self.cstar_prime, self.astar_prime) / np.dot(self.bstar_prime, np.cross(self.cstar_prime, self.astar_prime))
            self.c_prime = np.cross(self.astar_prime, self.bstar_prime) / np.dot(self.cstar_prime, np.cross(self.astar_prime, self.bstar_prime))

            self.boa = np.linalg.linalg.norm(self.b_prime) / np.linalg.linalg.norm(self.a_prime)
            self.coa = np.linalg.linalg.norm(self.c_prime) / np.linalg.linalg.norm(self.a_prime)
        except ValueError:
            print("could not compute the reciprocal space from the UBB0")

    def print_indexed_hkls(self, nb_cols: int = 6):

        for element_number, indices in enumerate(self.indexed_hkls_list):
            #sample line: '0 0 -6'
            #split line to get h, k and l -> convert string to int
            h, k, l = [int(index) for index in indices.split()]
            
            print(f"[{h:3d}, {k:3d}, {l:3d}] ", end = "")
            if element_number % (nb_cols - 1) == 0:
                print()
           
######################################################################
#                      PARSE FIT FILE SERIES                         #
######################################################################

def _parse_fitfile(folderpath: str,
                   file_index: int, 
                   nbdigits_filename: int,
                   file_prefix: str = 'img_', 
                   file_suffix: str = '_g0.fit'):
    
                filename = f"{file_prefix}{file_index:0>{nbdigits_filename}d}{file_suffix}" 
                return FitFile(os.path.join(folderpath, filename), verbose = False)

class FitFileSeries:
    
    def __init__(self, folderpath: str, 
                       file_indices: tuple, 
                       nbdigits_filename: int = 4,
                       file_prefix: str = 'img_', 
                       file_suffix: str = '_g0.fit',
                       use_multiprocessing: bool = True):
        
        nb_files = file_indices[1] - file_indices[0]
        if nb_files <= 0:
            raise(ValueError,'File indices should be in increasing order')
            
        else:
            self.folderpath   = folderpath
            self.file_indices = file_indices
            self.nb_files     = nb_files
            
            # Parse folder of fit files 
            # The result is a list of Fitfile objects in the attribute self.fitlist            
            self._parse_folder(folderpath, 
                               file_indices, 
                               nbdigits_filename,
                               file_prefix, 
                               file_suffix,
                               use_multiprocessing)
            
            # Build attributes based on the single fit files
            self._inherit_attributes()
    
    def _parse_folder(self, folderpath: str, 
                            file_indices: tuple, 
                            nbdigits_filename: int,
                            file_prefix: str, 
                            file_suffix: str,
                            use_multiprocessing: bool):
        
        ###################################
        ##### MULTIPROCESSING VERSION #####
        ###################################
        
        if use_multiprocessing:
            nb_cpus = multiprocessing.cpu_count()
            print(f"Using {nb_cpus} cpus.")
            
            _parse_args = zip(itertools.repeat(folderpath),
                                      range(*file_indices),
                                      itertools.repeat(nbdigits_filename),
                                      itertools.repeat(file_prefix),
                                      itertools.repeat(file_suffix))
            
            with multiprocessing.Pool(nb_cpus) as pool:
                self.fitlist = pool.starmap(_parse_fitfile,
                                            tqdm(_parse_args, 
                                                 total = len(range(*file_indices)),
                                                 desc  = 'Parsing fit files',
                                                 **_tqdm_kwargs),
                                            chunksize = 1)
                
            if not multiprocessing.active_children():
                print("Done!")
                
        ###################################
        ####### SINGLE CORE VERSION #######
        ###################################
            
        else:
            print("Using a single cpu.")
            fitfile_list = []

            for file_index in tqdm(range(*file_indices), 
                                   desc  = 'Parsing fit files',
                                   **_tqdm_kwargs):
                fitfile = _parse_fitfile(folderpath,
                                         file_index,
                                         nbdigits_filename,
                                         file_prefix,
                                         file_suffix)
                
                fitfile_list.append(fitfile)
            
            self.fitlist = fitfile_list

    def _inherit_attributes(self):
        """Look through the attributes of class fitfile and create corresponding attributes for fitfileseries containing the values of given fitfile attribute for each parsed fitfile"""
        # List of attributes from a fitfile loaded on the fitfileseries class
        # Value chosen to be in the center of the scan
        fitfile_attr_list = list(vars(self.fitlist[self.nb_files//2]).keys())
        # Remove attributes that are not needed for fitfileseries
        attributes = self._exclude_attributes(fitfile_attr_list, ['corfile',
                                                                  'timestamp',
                                                                  'software',
                                                                  'element'])
        for attr in attributes:
            setattr(self, attr, self._collect_attribute(attr))
        
    def _collect_attribute(self, attr: str) -> list:
        """Shape is (nb_files, *data_shape). Examples:
        euler_angles                   : shape = (nb_files, 3,  )
        deviatoric_strain_crystal_frame: shape = (nb_files, 3, 3)
        mean_pixel_deviation           : shape = (nb_files, 1,  )
        """
        # Type and shape of the data in the attribute
        try:
            attr_value = getattr(self.fitlist[self.nb_files//2], attr)
        except AttributeError:
            raise(AttributeError, f"Can't get the attribute {attr} from the fitfiles")
        
        # Set proper container for the values of the attribute depending
        # On the type    
        if isinstance(attr_value, (str, dict, list)):
            # Container is a list full of None
            values = [None] * self.nb_files
        elif isinstance(attr_value, (int, float, np.float64, np.ndarray)):
            # Container is a np.ndarray
            try:
                attr_shape = attr_value.shape
            except AttributeError:
                # attr_value is a scalar, which does not have the shape attr
                attr_shape = (1,)
                
            values = np.full((self.nb_files, *attr_shape), np.NaN)
        
        for file_number in range(self.nb_files): 
            try: 
                values[file_number] = getattr(self.fitlist[file_number], attr)
            except AttributeError:
                pass # If attribute is not found, default value is good
            
        return values
        
    def _exclude_attributes(self, attributes: list, exclusions: list):
        for excluded_attribute in exclusions:
            try:
                attributes.remove(excluded_attribute)
            except ValueError:
                pass # This means that the string was not in the list which
                     # can happen if fitfile obj didn't ready anything
        return attributes

    def _peak_property(self, miller_index: str, position: int):
        peak_property = np.full(self.nb_files, np.NaN)
        for file_index in range(self.nb_files):
            try:
                peak_property[file_index] = (self.fitlist[file_index]).peak[miller_index][position]
            except (AttributeError, KeyError):
                pass
        return peak_property
   
    # ----- class functions to access the spot parameters for  given miller indices -----
    
    def x_position(self, miller_index: str) -> np.ndarray:        
        return self._peak_property(miller_index, 7)
    
    def y_position(self, miller_index: str) -> np.ndarray:        
        return self._peak_property(miller_index, 8)
    
    def ttheta(self, miller_index: str) -> np.ndarray:
        return self._peak_property(miller_index, 5)
    
    def chi(self, miller_index: str) -> np.ndarray:       
        return self._peak_property(miller_index, 6)
    
    def pixel_deviation(self, miller_index: str) -> np.ndarray:         
        return self._peak_property(miller_index, 11)
    
    def intensity(self, miller_index: str) -> np.ndarray:      
        return self._peak_property(miller_index, 1)
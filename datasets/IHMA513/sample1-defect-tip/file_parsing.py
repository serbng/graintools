import numpy as np
import os, multiprocessing, itertools
from tqdm.autonotebook import tqdm
from numpy.linalg import norm

######################################################################
#   GETTING THE MOTOR POSITIONS FROM THE HEADER OF THE .TIF IMAGES   #
######################################################################
#
#                    --- DEPRECATED ---
#                --- USE THE .H5 FILE INSTEAD ---
#
# Compared to using the .h5 file, get_motor_fileseries will open all
# the images, meaning that it will be much slower.
# 
# A minimal working example on how to use in an equivalent way the h5
# file is:
#
# import h5py
# with h5py.File(path_to_h5) as f:
#     xech = f['1.1/measurement/xech'][:]
#     yech = f['1.1/measurement/yech'][:]

from PIL import Image
from PIL.ExifTags import TAGS

def get_motor(ExpFolder: str, image_index: int, nbdigits_filename: int) -> np.ndarray:
    fileimg_temp = f'img_{image_index:0>{nbdigits_filename}d}.tif'
    fileimg_temp_abs = os.path.join(ExpFolder,fileimg_temp)
    
    EXIF = Image.open(fileimg_temp_abs).getexif()
    
    # 0x010E is the HEX value for the ImageDescription tag
    ech_pos = (EXIF.get(0x010E))
    
    # split and evaluate ech_pos (whose type is a string) to get xech and yech
    xech = float(ech_pos.split(' ')[0].split('=')[1])
    yech = float(ech_pos.split(' ')[1].split('=')[1])
    
    return np.array([xech, yech])

def get_motor_fileseries(ExpFolder: str, nb_rows: int, nb_cols: int, nbdigits_filename: int) -> np.ndarray:
    
    nb_files = nb_rows * nb_cols
    nb_cpus  = multiprocessing.cpu_count()
    
    print(f"Using {nb_cpus} cpus.")
        
    with multiprocessing.Pool(nb_cpus) as pool:
        absolute_position = pool.starmap(lambda x: get_motor(ExpFolder, x, nbdigits_filename),
                                        tqdm(range(0, nb_files), total = nb_files, desc = 'Fetching motor positions'),
                                        chunksize = 1)

    if not multiprocessing.active_children():
        print('Done!')

    absolute_position = np.array(absolute_position)

    absolute_xech = absolute_position[:,0].reshape(nb_rows, nb_cols)
    absolute_yech = absolute_position[:,1].reshape(nb_rows, nb_cols)

    relative_xech = ((absolute_xech - absolute_xech[0,0]) * 1e3)
    relative_yech = ((absolute_yech - absolute_yech[0,0]) * 1e3)

    return relative_xech, relative_yech

######################################################################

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
    def __init__(self, filename: str):
        
        try:
            with open(filename, 'r') as file:
                self.filename = filename
                
                # List of lines in the file
                lines = file.readlines()
                
                # Read footer first to get the number of spots
                # self.number_spots
                # self.timestamp
                # self.software
                self._read_file_footer(lines)
                
                # Build attributes for peaks data
                self._read_peaks_data(lines)
        except IOError:
            print(f"Can't find the file \n{filename}")
    
    def _headers_to_attrs(self):
        # Correspondance between columns header and attributes
        return {'peak_X': 'x_position',
                'peak_Y': 'y_position',
                'peak_Itot': 'intensity',
                'peak_Isub': 'intensity_sub',
                'peak_fwaxmaj': 'fwhm_major_axis',
                'peak_fwaxmin': 'fwhm_minor_axis',
                'peak_inclination': 'inclination',
                'Xdev': 'x_deviation',
                'Ydev': 'y_deviation',
                'peak_bkg': 'intensity_background',
                'Ipixmax':  'intensity_maximum'}
    
    def _check_header(self, line):
        # Line should contain the header of the dat file
        # Sample entry
        #
        # peak_X peak_Y peak_Itot peak_Isub peak_fwaxmaj peak_fwaxmin peak_inclination Xdev Ydev peak_bkg Ipixmax
        #
        # Check that all the headers are present in the keys of _headers()
        headers = list(self._headers_to_attrs().keys())
        if not headers == line.split():
            raise(ValueError, 'Unexpected peak header structure')
        
    def _read_peaks_data(self, file_lines: list):
        # List of headers from self._headers_to_attrs() dictionary
        headers = list(self._headers_to_attrs().keys())
        
        # Initialize dictionary entries with the keys and NaN arrays
        # with proper length
        peaks_data = {}
        for header in headers:
            peaks_data[header] = np.full(self.number_spots, np.NaN)
        
        # Get start and end line number where the peak data starts
        # This covers for changes in the dat file if there will be a header
        for line_number, line in enumerate(file_lines):
            if line.startswith("peak_X"):
                self._check_header(line)
                start_line_number = line_number + 1
                break
        end_line_number = start_line_number + self.number_spots
        
        # Iterate over the lines that have the peaks data and get the values        
        for line_number in range(start_line_number, end_line_number):
            # Single line data
            data = [float(value) for value in file_lines[line_number].split()]
            data_position = line_number - start_line_number
            # Set data in dictionary
            for header, datum in zip(headers, data):
                peaks_data[header][data_position] = datum
        
        # Set attributes
        for header, attr in self._headers_to_attrs().items():
            setattr(self, attr, peaks_data[header])
        
    def _read_file_footer(self, file_lines: list):
        # sample last line:
        #
        # '# Comments: nb of peaks 3060'
        last_line = clean_string(file_lines[-1], character_list).split()
        self.number_spots = int(last_line[-1])
        # sample second last line:
        #
        # '# File created at Mon Oct 14 10:20:13 2024 with IOLaueTools.py\n'
        second_last_line = clean_string(file_lines[-2], character_list).split(" with ")
        self.timestamp = second_last_line[0].split(" File created at ")[-1]
        self.software  = second_last_line[1]
        
    def filterby(self, 
                 attr: str = '', 
                 rule = lambda x: x,
                 filter_dict: dict = {},
                 return_fit_params: bool = False,
                 overwrite: bool = False):
        """Filter the peaks according to a given rule

        Args:
            attr (str): name of the attribute to filter by
            rule (function): Function that specifies the criterion of the filtering. Should return a boolean!
            filter_dict (dict): alternatively a dictionary can be specified where the key is the attribute and the value the rule to follow. If it is specified, attr and rule are ignored.
            return_fit_params (bool, optional): whether to return all the dat file columns or just the positions of the peaks. Defaults to False.
            overwrite (bool, optional): whether to overwrite the values of the attributes with the new ones. If False, the values that match the filtering rule are returned. Defaults to False.
        """
        attributes = list(self._headers_to_attrs().values())
        
        # If the dictionary is specified
        if len(filter_dict) > 0:
            matching_indices = np.full((self.number_spots,), True)
            for attr, rule in filter_dict.items():
                matching_indices = np.logical_and(matching_indices,
                                                  rule(getattr(self, attr)))
        # else, I'm checking only one condition
        else: 
            matching_indices = rule(getattr(self, attr))
        
        # If matching_indices is full of False, i.e. nothing matches
        # write proper result and exit
        if not any(matching_indices):
            if overwrite:
                for attribute in attributes:
                    setattr(self, attribute, np.NaN)
                return
            else:
                shape = (11,) if return_fit_params else (2,)
                return np.full(shape, np.NaN)
        
        # If I want to overwrite the attributes I take a shorter route
        if overwrite:
            for attribute in attributes:
                setattr(self, attribute, getattr(self, attribute)[matching_indices])
            self.number_spots = len(self.x_position)
            return
        
        # otherwise go all the way and return proper result
        filtered = {}
        for attribute in attributes:
            filtered[attribute] = getattr(self, attribute)[matching_indices]
        
        if return_fit_params:
            return np.vstack(tuple([attribute for attribute in filtered.values()])).T
        else:
            return np.vstack((filtered['x_position'], 
                              filtered['y_position'])).T
        
    def data_asarray(self):
        rows = [getattr(self, attr) for attr in self._headers_to_attrs().values()]
        return np.vstack(tuple(rows)).T

                   
######################################################################
#                      PARSE DAT FILE SERIES                         #
######################################################################

def create_datfile_object(folderpath: str,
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
            
            datfile_object_args = zip(itertools.repeat(folderpath),
                                      range(*file_indices),
                                      itertools.repeat(nbdigits_filename),
                                      itertools.repeat(file_prefix),
                                      itertools.repeat(file_suffix))
            
            with multiprocessing.Pool(nb_cpus) as pool:
                self.datlist = pool.starmap(create_datfile_object,
                                            tqdm(datfile_object_args, 
                                                 total = len(range(*file_indices)),
                                                 desc  = 'Parsing dat files'),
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
                                   desc  = 'Parsing dat files'):
                datfile_object = create_datfile_object(folderpath,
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
        """Look through the attributes of class DatFile and create corresponding attributes for FitFileSeries containing the values of given fitfile attribute for each parsed fitfile"""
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
                    
    def track_spot_around(self, position: tuple, radius: float, verbose: bool = False):
        # Initialization: for each file an array np.array([x_position, y_position])
        neighbours = np.full((self.nb_files, 2), np.NaN)

        position = np.array(position)
    
        for dat_number, datfile in tqdm(enumerate(self.datlist),
                                        total = self.nb_files,
                                        desc  = 'Progress'):
            
            # matrix with x_position, y_position as columns
            spots = np.array([datfile.x_position, datfile.y_position]).T    
            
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
                               # i.e. when no peak match has been found
                if verbose:
                    print(f"Found no match in file {datfile.filename}")
                 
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
    
    def __init__(self, filename: str):
        self.filename = filename
        
        try:
            with open(filename, "r") as file:
                self._read_file_header(file)
                self._read_file_body(file)
                self._compute_reciprocal_space()
        except IOError:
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

def create_fitfile_object(folderpath: str,
                          file_index: int, 
                          nbdigits_filename: int,
                          file_prefix: str = 'img_', 
                          file_suffix: str = '_g0.fit'):
    
                filename = f"{file_prefix}{file_index:0>{nbdigits_filename}d}{file_suffix}" 
                return FitFile(os.path.join(folderpath, filename))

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
            
            fitfile_object_args = zip(itertools.repeat(folderpath),
                                      range(*file_indices),
                                      itertools.repeat(nbdigits_filename),
                                      itertools.repeat(file_prefix),
                                      itertools.repeat(file_suffix))
            
            with multiprocessing.Pool(nb_cpus) as pool:
                self.fitlist = pool.starmap(create_fitfile_object,
                                            tqdm(fitfile_object_args, 
                                                 total = len(range(*file_indices)),
                                                 desc  = 'Parsing fit files'),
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
                                   desc  = 'Parsing fit files'):
                fitfile_object = create_fitfile_object(folderpath,
                                                       file_index,
                                                       nbdigits_filename,
                                                       file_prefix,
                                                       file_suffix)
                
                fitfile_list.append(fitfile_object)
            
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
        
        for file_number in range(0, self.nb_files): 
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
            except KeyError:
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
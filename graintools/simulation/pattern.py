import numpy as np
import pandas as pd

from LaueTools.CrystalParameters import Prepare_Grain
from LaueTools.lauecore import SimulateLaue_full_np
from LaueTools.dict_LaueTools import dict_CCD, dict_Materials


def simulate_pattern(material, orientation, calibration_parameters, **kwargs):
    """_summary_

    Parameters
    ----------
        material                [str]: _description_
        orientation      [np.ndarray]: _description_
        calibration_parameters [list]: _description_

    Returns
    ----------
        result [np.ndarray]: array (N,4) containing x, y, 2theta, chi
        
    Keyword arguments
    ----------
        Emin               [float]: 
        Emax               [float]: 
        material_dictionary [dict]: 
        camera_label         [str]: 
        detector_diameter  [float]: 
    """
    # Simulation parameters
    Emin = kwargs.pop("Emin",  5)
    Emax = kwargs.pop("Emax", 25)
    material_dictionary = kwargs.pop("material_dictionary", dict_Materials)
    simulation_parameters = Prepare_Grain(material, orientation, dictmaterials=material_dictionary)
    
    # Camera-related parameters
    camera_label      = kwargs.pop("camera_label", "sCMOS")
    detector_diameter = kwargs.pop("detector_diameter", 148.1212) * 1.75 # Detector diameter is not present in
    pixel_size        = dict_CCD[camera_label][1]                        # the dict_CCD["sCMOS"] for some reason
    frame_shape       = dict_CCD[camera_label][0]
    
    # Actual simulation
    result = SimulateLaue_full_np(simulation_parameters, Emin, Emax, calibration_parameters, # mandatory positional arguments
                                  detectordiameter = detector_diameter,
                                  pixelsize        = pixel_size,
                                  dim              = frame_shape,
                                  dictmaterials    = material_dictionary,
                                  kf_direction     = 'Z>0', # default value
                                  removeharmonics  = 0)     # default value
    
    # Some simulated reflection fall outside of the detector, remove them
    x, y = result[3], result[4]
    to_keep  = np.ones(len(x), dtype=bool)
    to_keep &= (x > 0) & (x < frame_shape[1])
    to_keep &= (y > 0) & (y < frame_shape[0])
    
    for value in result:
        value = value[to_keep]
    
    # Preparing dataframe
    simulation_result = {
        "h": result[2][:,0],
        "k": result[2][:,1],
        "l": result[2][:,2],
        "2θ": result[0],
        "χ": result[1],
        "X": result[3],
        "Y": result[4],
        "Energy": result[5]
    }
    
    return pd.DataFrame.from_dict(simulation_result).convert_dtypes()
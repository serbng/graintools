# TODO: add function to get scan points from h5
# TODO: add function to get fluorescence
# TODO: add function to

import h5py

def _title(h5file_obj):
    return h5file_obj["title"]

def _scan_info(h5file_obj):
    title = _title(h5file_obj)
    title_sections = title.split()
    scan_type   = title_sections[0]
    slow_axis   = title_sections[1]
    motor1_ipos = float(title_sections[2])
    motor1_fpos = float(title_sections[3])
    motor1_npoints = int(title_sections[4])
    fast_axis   = title_sections[5]
    motor2_ipos = float(title_sections[6])
    motor2_fpos = float(title_sections[7])
    motor2_npoints = int(title_sections[8])
    count_time = title_sections[9]

def scan_positions(h5path, scan_number=1, relative=True):
    """Get the motor positions

    Args:
        h5path (_type_): _description_
        relative (bool, optional): _description_. Defaults to True.
    """
    with h5py.File(h5path) as h5file:
        scan  = h5file[f"{scan_number}.1"]
        title = _title(scan)
        
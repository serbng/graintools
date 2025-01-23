import numpy as np
from numpy.linalg import norm
import sys, os
from tqdm.autonotebook import tqdm
import multiprocessing
import itertools

sys.path.append("/Users/sergio/Library/CloudStorage/ProtonDrive-sergio.bongiorno@protonmail.com-folder/PhD")
from fileparsing import DatFileSeries


def track_spot_around(dfs: DatFileSeries, position: tuple, radius: float, verbose: bool = False):
    # Initialization: for each file an array np.array([x_position, y_position])
    neighbours = np.zeros((dfs.nb_files, 2), dtype = np.uint16)

    position = np.array(position, dtype = np.uint16)

    for dat_number, datfile in enumerate(dfs.datlist):
        # matrix with x_position, y_position as columns
        spots = np.array([datfile.x_position, 
                          datfile.y_position], dtype = np.uint16).T    
        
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

if __name__ == '__main__':
    working_dir  = os.getcwd()
    track_record = np.loadtxt(os.path.join(working_dir, 
                                           'track_records', 
                                           'track_record_40k_cropped.txt'),
                              delimiter = ',',
                              dtype = np.uint16)

    folderpathdat = os.path.join(working_dir, 'datfiles_10x10um')
    dfs = DatFileSeries(folderpathdat, (0,400), 4)
    
    tracking_args = zip(itertools.repeat(dfs),
                        track_record,
                        itertools.repeat(10))
    
    nb_cpus = multiprocessing.cpu_count()
    print(f'Using {nb_cpus} cpus')
    with multiprocessing.Pool(nb_cpus) as pool:
        big_list = pool.starmap(track_spot_around,
                                tqdm(tracking_args,
                                     total = track_record.shape[0],
                                     desc  = 'Peak number',
                                     ncols = 80),
                                chunksize = 1)
 
    if not multiprocessing.active_children():
        print('Done!')
        
    print('Building array...')
    big_list = np.array(big_list)
    
    print('Saving to file...')
    # write readable file
    # from: https://stackoverflow.com/questions/3685265/how-to-write-a-multidimensional-array-to-a-text-file
    with open('big_list.txt', 'w') as output_file:
        output_file.write(f'# Data shape: {big_list.shape}\n')
        output_file.write(f"# To read the data: numpy.loadtxt(path/to/file).reshape({big_list.shape})\n")
        
        for peak_number, neighbours in enumerate(big_list):
            output_file.write(f'# Data for peak {track_record[peak_number]}')
            np.savetxt(output_file, neighbours, 
                       fmt = '%5d', 
                       delimiter = ' ')
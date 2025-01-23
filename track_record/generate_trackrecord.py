import sys, os
from tqdm.autonotebook import tqdm
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import norm
from time import time

sys.path.append("/Users/sergio/Library/CloudStorage/ProtonDrive-sergio.bongiorno@protonmail.com-folder/PhD")
from fileparsing import DatFile, DatFileSeries

# def build_track_record(dfs: DatFileSeries, dtol: float = 1):
#     spot_list = np.array([dfs.datlist[0].x_position,
#                           dfs.datlist[0].y_position]).T
    
#     for df in dfs.datlist[1:]:
#         print(f"Current file: {df.filename.split('/')[-1]}        Cumulative number of spots: {spot_list.shape}      ", end="\r")
#         new_spots = np.array([df.x_position,
#                               df.y_position]).T
#         to_add = []
#         for new_spot in new_spots:
#             #distance = norm(spot_list - np.full(spot_list.shape, new_spot), axis = 1)
#             distance = np.abs(spot_list - np.full(spot_list.shape, new_spot))
#             if not any(distance < dtol):
#                 to_add.append(new_spot)
#         if to_add != []:
#             spot_list = np.append(spot_list, np.array(to_add), axis = 0)
#     return spot_list

# def build_track_record_set(dfs: DatFileSeries, dtol: float = 1):
#     initial_spots = np.array([dfs.datlist[0].x_position,
#                               dfs.datlist[0].y_position]).T
    
#     old_set = set([tuple(spot) for spot in initial_spots])
    
#     for df in dfs.datlist[1:]:
        
#         print(f"Current file: {df.filename.split('/')[-1]}        Cumulative number of spots: {len(old_set): }", end="\r")
        
#         new_spots = np.array([df.x_position,
#                               df.y_position]).T
        
#         new_set = set([tuple(spot) for spot in new_spots])
#         old_set = old_set | new_set

#     print()
                
#     return np.array([x for x in old_set])

def build_track_record_set_uint(dfs: DatFileSeries):
    print("\nBuilding track record...")
    print("-------------------------")
    t1 = time()
    initial_spots = (np.array([dfs.datlist[0].x_position,
                               dfs.datlist[0].y_position]).T).astype(np.uint16)
    
    old_set = set([tuple(spot) for spot in initial_spots])
    
    for df in dfs.datlist[1:]:
        
        print(f"Current file: {df.filename.split('/')[-1]}        Cumulative number of spots: {len(old_set): }", end="\r")
        
        new_spots = (np.array([df.x_position,
                               df.y_position]).T).astype(np.uint16)
        
        new_set = set([tuple(spot) for spot in new_spots])
        old_set = old_set | new_set
    print()
                
    track_record = np.array([x for x in old_set])
    dt = time() - t1
    print(f"Done!\nIt took {dt:1f} s.")
    
    print(f"\nSaving to file: {filename}...")
    np.savetxt(filename, track_record, 
               fmt = '%5d', 
               delimiter = ',',
               header    = 'x_position, yposition\n',
               comments  = f'# List of all peaks with intensity > {intensity_threshold}\n')
    
    return track_record

def visualize(track_record: np.ndarray, **kwargs):
    framesize = (1008, 1009)
    canvas = np.zeros(framesize, dtype = np.uint16)
    for spot in track_record:
        canvas[tuple(spot)] = 1
    
    fig, ax = plt.subplots()
    ax.imshow(canvas.T, cmap = 'binary')
    ax.set_aspect('equal')

if __name__ == '__main__':
    print('** Build track record from a folder of dat files **')
    working_dir   = os.getcwd()
    folderpathdir = os.path.join(working_dir, 'datfiles')
    print(f'Chosen folder: \n{folderpathdir}')

    file_range = input('File index range (comma separated): ')
    file_range = tuple([int(elem) for elem in file_range.split(',')])
    nbdigits_filename = 4
    
    intensity_threshold = int(input('Intensity threshold: '))

    print("\nLoading dat files...")
    dfs = DatFileSeries(folderpathdir, file_range, nbdigits_filename)

    print("\nFiltering by intensity...")
    spots_removed = 0
    for df in dfs.datlist:
        nb_spots0 = df.number_spots
        df.filterby('intensity', lambda x: x > intensity_threshold, overwrite = True)
        nb_spots1 = df.number_spots
        
        spots_removed += nb_spots0 - nb_spots1
    print(f"Done!\nRemoved an average of {(spots_removed/dfs.nb_files):.1f} with intensity lower than {intensity_threshold}")
    
    t1 = time()
    filename = 'track_record_resample5.txt'
    #filename = f'track_record_{int(intensity_threshold/1000):2d}k.txt'
    track_record = build_track_record_set_uint(dfs)
    t2 = time() - t1
    h = t2 // 3600
    m = t2 %  3600
    s = t2 - h*3600 - m*60
    print(f"It took {h}h {m}m {s}s to generate the file")
    
    print("Plotting...")
    fig, ax = plt.subplots()
    ax.imshow(track_record, cmap = 'binary')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    plt.savefig('track_record_figure.png')
    plt.show()
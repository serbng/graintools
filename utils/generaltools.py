import numpy as np
import os, sys, shutil

_tqdm_kwargs = {"ascii": False,
                "bar_format": "{desc: <20}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                "ncols": 80}

class HidePrint:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

def clean_string(string: str, substrings: list):
    for substring in substrings:
        string = string.replace(substring, "")
    return string

def remove_newline(string: str):
    return string.replace("\n", "")

def tabular_data(headers: list, 
                 items: list, 
                 data: np.ndarray, 
                 width: int = None) -> str:
    """Returns a properly formatted string that contains
    ------------------------------------------------------------------
    |            | headers[0] | headers[1] |     ...    | headers[m] |
    ------------------------------------------------------------------
    |  items[0]  |  data[0,0] |  data[0,1] |     ...    |  data[0,m] |
    ------------------------------------------------------------------
    |  items[1]  |  data[1,0] |  data[1,1] |     ...    |  data[1,m] |
    ------------------------------------------------------------------
    |     ...    |     ...    |     ...    |     ...    |     ...    |
    ------------------------------------------------------------------
    |  items[n]  |  data[n,0] |  data[n,1] |     ...    |  data[n,m] |
    ------------------------------------------------------------------

    Parameters
    ----------
    headers list[str]  : List with the names of the columns of the table
    items   list[str]  : List with the names of the rows    of the table
    data    np.ndarray : Array of shape (len(items), len(headers))
    width   int        : Desired width of the cell of the table. If the 
                         width specified is smaller than the minimum cell
                         width necessary for correct display, this value
                         is overwritten.
    """
    
    # Check if the table can be printed in the first place
    rows = len(items)
    cols = len(headers)
    if data.shape != (rows, cols):
        raise(ValueError, f'data shape {data.shape} incompatible with headers {cols} x items {rows}')
    
    # Find the minimum cell width for correct display
    min_width = max(max([len(header) for header in headers]), 
                    max([len(item) for item in items]))
    
    if width is None or width < min_width:
        width = min_width
    
    # The width of a column is width + 2 ' ' + 1 '|' character. 
    # The total number of columns is given by the headers + 1
    # to display the items
    # At the end add 1 character for the final '|'.
    horizontal_line = "-"*((width + 3)*(cols + 1) + 1) + "\n"
    
    # Format header row with the titles of the columns
    header_string   = f"| {'':^{width}} "
    for header in headers:
        header_string += f"| {header:^{width}} "
    header_string += "|\n"
    
    # Start building the entire string
    to_print = horizontal_line + header_string + horizontal_line 
    
    for i, row in enumerate(items):
        row_string = f"| {row:^{width}} "
        
        for j in range(cols):
            row_string += f"| {data[i,j]:{width}.2f} "
            
        row_string += "|\n"
        to_print += row_string + horizontal_line
    
    return to_print

def grid_chunks(num_rows, num_cols, chunk_size):
    """
    Suddivide una griglia di dimensioni num_rows x num_cols
    in sotto-griglie (chunk) di dimensione chunk_size x chunk_size (circa).
    Restituisce una lista di "chunk", dove ciascun chunk è 
    una lista di indici lineari (r * num_cols + c) 
    corrispondenti alle celle (r, c) del sotto-blocco.
    
    Esempio: chunk_size=10 -> blocchi 10x10,
    l'ultimo blocco può essere più piccolo se 81 non è un multiplo di 10.
    """
    chunks = []
    for r_start in range(0, num_rows, chunk_size):
        r_end = min(r_start + chunk_size, num_rows)
        for c_start in range(0, num_cols, chunk_size):
            c_end = min(c_start + chunk_size, num_cols)
            
            # Costruiamo la lista di indici "lineari" di questo sotto-blocco
            subgrid_indices = []
            for r in range(r_start, r_end):
                for c in range(c_start, c_end):
                    idx = r * num_cols + c
                    subgrid_indices.append(idx)
            
            chunks.append(subgrid_indices)
    
    return chunks

def linear_chunks(total, chunk_size):
    indices = list(range(total))
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = indices[start:end]
        chunks.append(chunk)
    return chunks


def mesh_points(start: tuple, end: tuple, step: tuple):
    xpoints = ((end[0] - start[0]) / step[0] + 1) * 1j
    ypoints = ((end[1] - start[1]) / step[1] + 1) * 1j
    
    return np.mgrid[start[0]:end[0]:xpoints,
                    start[1]:end[1]:ypoints].reshape(2,-1, order = 'F').T


# ----------------------------------------------------------------------

def convertidx_position_to_file(position_index: list, scan_shape: tuple):
    #position index should be an array
    # [[10, 10], [10,11], [10,12], ... ,[11,10], ...]
    file_index = []
    for index in position_index:
        file_index.append(index[0] * scan_shape[0] + index[1])
    return file_index

def copy_and_rename(fileabspath, destination_folder, new_name):
    shutil.copy(fileabspath, destination_folder)
    old_name = os.path.join(destination_folder, fileabspath.split('/')[-1])
    new_name = os.path.join(destination_folder, new_name)
    shutil.move(old_name, new_name)
    

if __name__ == '__main__':
    position_indices = []
    # portion of the scan 10 by 10 at the center of image
    for x in range(30,50):
        for y in range(30,50):
            position_indices.append((x,y))
    
    file_indices = convertidx_position_to_file(position_indices, (81,81))
    
    source_folder      = os.path.join(os.getcwd(), 'datfiles')
    destination_folder = os.path.join(os.getcwd(), 'datfiles_10x10um')
    os.mkdir(destination_folder)
    
    for new_index, curr_index in enumerate(file_indices):
        filename     = f'img_{curr_index:0>4d}.dat'
        fileabspath  = os.path.join(source_folder, filename)
        new_filename = f'img_{new_index:0>4d}.dat'
        copy_and_rename(fileabspath, destination_folder, new_filename)
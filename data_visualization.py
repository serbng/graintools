import numpy as np
import h5py
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import curve_fit
import file_parsing

def __gaussian__(x, A, mu, sigma):
    return A * np.exp(- (x - mu)**2 / (2 * sigma**2))

#        --- USE THE .H5 FILE TO READ MOTOR POSITIONS ---
#
# A minimal working example on how to use in an equivalent way the h5
# file is:
#
# import h5py
# with h5py.File('path/to/h5') as f:
#    xech = f['scan_nb/measurement/xech'][:]
#    yech = f['scan_nb/measurement/yech'][:]
#    
#    xech = ((xech - xech[0]) * 1e3).reshape(nb_rows,nb_cols)
#    yech = ((yech - yech[0]) * 1e3).reshape(nb_rows,nb_cols)

def format_table(headers: list, items: list, data: np.ndarray, width: int = None):
    """Returns a properly formatted string that, when printed, displays a table with the specified headers, rows and filled with data."""
    rows = len(items)
    cols = len(headers)
    if data.shape != (rows, cols):
        raise(ValueError, f'data shape {data.shape} incompatible with headers {cols} x items {rows}')
    
    # minimum header width for correct display
    min_width = max([len(header) for header in headers])
    if width is None or width < min_width:
        width = min_width
    
    # the width of a column is width + 2 white spaces + 1 '|' character. At the end add 1 character for the final '|'
    horizontal_line = "-"*((width + 3)*(cols + 1) + 1) + "\n"
    
    # Format row with the titles of the columns
    header_string   = f"| {'':^{width}} "
    for header in headers:
        header_string += f"| {header:^{width}} "
    header_string += "|\n"
    
    # Start building the entire string
    to_print = horizontal_line +  header_string + horizontal_line 
    
    for i, row in enumerate(items):
        row_string = f"| {row:^{width}} "
        for j in range(cols):
            row_string += f"| {data[i,j]:{width}.2f} "
        row_string += "|\n"
        to_print += row_string + horizontal_line
    
    return to_print

"""
List of helper functions
getmotors -> from h5<
"""



"""
List of functions for data visualization
- PlotImage                : plot data in .tif file
- PlotPeakPos              : scatter plot of data in .dat or .cor file 
- PlotIndexedPeakPos       : scatter data in .fit file (indexed peaks position)
- PlotIndexedPeakPosWlabels: scatter data in .fit file (indexed peaks position) with hkl
- PeakShiftMap             : 2D plot of X and Y position of a reflection with given 'h k l'
- EulerAngles              : 
- EulerAngles2D            : 
- PlotStrainMap            : plot the 6 strain components for a scan
"""

def display_image(image_path: str, ROI: tuple = None, **kwargs) -> None:
    """Plot an image.
    
    Parameters
    ----------
    image_path: full path to the image
    ROI (tuple): specifies a subset of pixels inside the image to plot. The format is
                 (x_position, y_position, x_boxsize, y_boxsize)
    
    Keyword arguments
    ----------
    kwargs: passed to the plotting function (matplotlib.pyplot.imshow)
    """
    image_data = np.asarray(Image.open(image_path).getdata())
    
    if ROI is not None:
        xindex1 = ROI[0] - (ROI[2] // 2)
        xindex2 = ROI[0] + (ROI[2] // 2)
        yindex1 = ROI[1] - (ROI[3] // 2)
        yindex2 = ROI[1] + (ROI[3] // 2)
                
        imdata = imdata[xindex1:xindex2, yindex1:yindex2]
    
    ax = plt.gca()
    image = ax.imshow(imdata, **kwargs)
    divider = make_axes_locatable(ax)
    cbar_ax = divider.append_axes('right', '5%', pad = 0.1)
    plt.colorbar(image, cax = cbar_ax, orientation = 'vertical')
    ax.set_title(image_path.split('/')[-1])
    ax.set_xlabel('X pixel')
    ax.set_ylabel('Y pixel')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    

def plot_pattern(data_source, **kwargs) -> tuple:
    """Plot Laue pattern peak positions
    
    Parameters
    ----------
    data_source: can either be full path to text file containing data of a Laue pattern or numpy.array (n, 2) 
    """
    if isinstance(data_source, str):
        data = file_parsing.DatFile(data_source)
        data_toplot = np.vstack((data.x_position, data.y_position)).T
    elif isinstance(data_source, np.ndarray):
        data_toplot = data_source
    else:
        raise(ValueError, f'Unrecognized data_source type. Type must be str or numpy.array, given {type(data_source)}')
        
    ax = plt.gca()
    ax.scatter(data_toplot[:,0], data_toplot[:,1], **kwargs)
    ax.set_xlabel('X pixel')
    ax.set_ylabel('Y pixel')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    print(f'Number of spots: {data_toplot.shape[0]}')

def plot_indexed_pattern(peaks: dict, fontsize: int = 6, **kwargs):
    ax = plt.gca()
    
    for key in peaks.keys():
        idx_posx = float(peaks[key][7])
        idx_posy = float(peaks[key][8])
        
        ax.scatter(idx_posx, idx_posy, **kwargs)
        
        #TO DO: IMPROVE THE DECISION BASED ON THE FRAMESIZE FROM CCDlabel IN DICTLAUETOOLS
        bottom_left_quadrant  = idx_posx <  1024 and idx_posy >= 1024
        bottom_right_quadrant = idx_posx >= 1024 and idx_posy >= 1024
        top_left_quadrant     = idx_posx <  1024 and idx_posy <  1024
        top_right_quadrant    = idx_posx >= 1024 and idx_posy <  1024
        
        xshift, yshift = 0, 0
        
        if bottom_left_quadrant:
            ha, va = 'right', 'bottom'
            xshift = -5
            yshift = -5
        elif bottom_right_quadrant:
            ha, va = 'left', 'bottom'
            xshift =  5
            yshift = -5
        elif top_left_quadrant:
            ha, va = 'right', 'top'
            xshift = -5
            yshift = +5
        elif top_right_quadrant:
            ha, va = 'left', 'top'
            xshift =  5
            yshift = +5
        
        ax.text(idx_posx + xshift, idx_posy + yshift, f'[{key}]', ha = ha, va = va, fontsize = fontsize)
        #t.set_bbox(dict(facecolor='white', alpha=0, linewidth=0, boxstyle='square,pad=1'))
    ax.invert_yaxis()
    ax.set_aspect('equal')
    

def peak_shift(xech: np.ndarray, yech: np.ndarray, 
                 indexed_fileseries: file_parsing.FitFileSeries, 
                 miller_index: str, 
                 space: str = 'pixel',
                 rel_pos: bool = False,
                 size: tuple = (13, 5), **kwargs) -> tuple:

    fig, ax = plt.subplots(1,2)
    
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    if space == 'pixel':
        data0 = indexed_fileseries.Xpos(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        data1 = indexed_fileseries.Ypos(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        
        title0, title1 = 'X pixel', 'Y pixel'
        
    elif space == 'twothetachi':
        data0 = indexed_fileseries.chi(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        data1 = indexed_fileseries.twotheta(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        
        title0, title1 = 'chi', '2theta'
    else:
        raise NameError("Invalid plot type. Accepted type arguments for 'space' are either 'pixel' or 'twothetachi'")
        
    if rel_pos:
        data0 -= np.nanmean(data0)
        data1 -= np.nanmean(data1)
        
    for axis, data, title in zip(ax, [data0, data1], [title0, title1]):
        im = axis.pcolormesh(xech, yech, data, **kwargs)
        axis.set_xlabel('Position [µm]')
        axis.set_ylabel('Position [µm]')
        axis.set_aspect('equal')
        axis.set_title(title)
        
        # create axis just for colorbar to give it the same height of the plot 
        cbarax = fig.add_axes([axis.get_position().x1 + 0.01, axis.get_position().y0, 0.025, axis.get_position().height])
        fig.colorbar(im, cax=cbarax)

    fig.suptitle(f'Peak shift map of the [{miller_index}] spot')
    
    return fig, ax

def PeakIntensityMap(xech: np.ndarray, yech: np.ndarray, 
                 indexed_fileseries: file_parsing.FitFileSeries, 
                 miller_index: str, 
                 size: tuple = None, **kwargs) -> tuple:
    
    fig, ax = plt.subplots()
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    data = indexed_fileseries.intensity(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    
    im = ax.pcolormesh(xech, yech, data, **kwargs)
    ax.set_xlabel('Position [µm]')
    ax.set_ylabel('Position [µm]')
    ax.set_aspect('equal')
    ax.set_title(f'Intensity map of the [{miller_index}] peak')
    
    # create axis just for colorbar to give it the same height of the plot 
    cbarax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.025, ax.get_position().height])
    fig.colorbar(im, cax=cbarax)
    
    
def EulerAngles(indexed_fileseries: file_parsing.FitFileSeries, size: tuple = (21,6), **kwargs) -> tuple:
    fig, ax = plt.subplots(1,3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    phi   = indexed_fileseries.EulerAngles[:,0]
    theta = indexed_fileseries.EulerAngles[:,1]
    psi   = indexed_fileseries.EulerAngles[:,2]
    
    titles = ['Phi', 'Theta', 'Psi']
    
    for axis, data, title in zip(ax, [phi, theta, psi], titles):
        axis.scatter(np.arange(0, indexed_fileseries.nb_files), data, **kwargs)
        axis.set_xlabel('Image index')
        axis.set_ylabel(title)
    
    fig.suptitle('Euler Angles')
    
    return fig, ax

def EulerAngles2D(xech: np.ndarray, yech: np.ndarray, 
                  indexed_fileseries: file_parsing.FitFileSeries, 
                  size: tuple = (10,6), **kwargs) -> None:
    
    fig, ax = plt.subplots(1,3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    phi   = indexed_fileseries.EulerAngles[:,0].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    theta = indexed_fileseries.EulerAngles[:,1].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    psi   = indexed_fileseries.EulerAngles[:,2].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    
    titles = ['Phi', 'Theta', 'Psi']
    
    for axis, data, title in zip(ax, [phi, theta, psi], titles):
        im = axis.pcolormesh(xech, yech, data, **kwargs)
        axis.set_xlabel('Position [µm]')
        axis.set_ylabel('Position [µm]')
        axis.set_aspect('equal')
        axis.set_title(title)
        
        # create axis just for colorbar to give it the same height of the plot 
        #cbarax = fig.add_axes([axis.get_position().x1 + 0.01, axis.get_position().y0, 0.025, axis.get_position().height])
        fig.colorbar(im)#, cax=cbarax)
    
    fig.suptitle('Euler Angles')
    


def strain_map(sample_x: np.ndarray, 
               sample_y: np.ndarray, 
               strain_tensors: np.ndarray,
               axes = None,
               multiplier: float = 1e4, 
               scale: str = 'default', **kwargs):
    
    normalized_strain = strain_tensors * multiplier
    voigt_indices     = [(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)]
    strain_components = [normalized_strain[:, index[0], index[1]] for index in voigt_indices]
    titles = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    
    # Data to print
    indices = [0, 4, 8, 1, 2, 5]
    means    = np.nanmean(normalized_strain, axis = 0).flatten()[indices]
    std_devs = np.nanstd( normalized_strain, axis = 0).flatten()[indices]
    maxima   = np.nanmax( normalized_strain, axis = 0).flatten()[indices]
    minima   = np.nanmin( normalized_strain, axis = 0).flatten()[indices]
    
    # Print table with strain component ranges
    table_col  = ['µ', 'σ', 'µ - 3σ', 'µ + 3σ', 'Minimum', 'Maximum']
    table_row  = ['ε_xx', 'ε_yy', 'ε_zz', 'ε_xy', 'ε_xz', 'ε_yz']
    table_data = np.vstack((means, 
                           std_devs, 
                           means - 3*std_devs,
                           means + 3*std_devs,
                           minima,
                           maxima)).T
    
    print(format_table(table_col, table_row, table_data))
    
    if scale == 'default':
        plotvmax = np.repeat(None, 6)
        plotvmin = plotvmax
    
    elif scale.startswith('mean') and scale.endswith('sigma'):
        std_mul  = float(scale.split('mean')[-1].split('sigma')[0]) 
        plotvmax = [means[i] + std_mul*std_devs[i] for i in range(6)]
        plotvmin = [means[i] - std_mul*std_devs[i] for i in range(6)]
        
    elif scale == 'uniform':
        plotvmax = np.abs([minima.min(), maxima.max()]).max()
        plotvmin = - plotvmax

        plotvmin = np.repeat(plotvmin, 6)
        plotvmax = np.repeat(plotvmax, 6)
    
    elif scale == 'other':
        try:
            plotvmin = np.repeat(kwargs.pop('vmin'), 6)
            plotvmax = np.repeat(kwargs.pop('vmax'), 6)
        except KeyError:
            raise KeyError("If you select scale = 'other' you must specify vmin and vmax")
    
    else:
        raise Exception("scale must be in the list ['default', 'meanNsigma', 'uniform', 'other']")
    
    if axes is None:
        fig, axes = plt.subplots(2, 3, figsize = (13,6))
    
    for axidx, data, title, plotmin, plotmax in zip(np.ndindex(axes.shape), 
                                                    strain_components, 
                                                    titles, 
                                                    plotvmin, 
                                                    plotvmax):
        
        image = axes[axidx].pcolormesh(sample_x, sample_y, data.reshape(sample_x.shape), vmin = plotmin, vmax = plotmax, **kwargs)
        divider = make_axes_locatable(axes[axidx])
        cbar_ax = divider.append_axes('right', '5%', pad = 0.1)
        plt.colorbar(image, cax = cbar_ax, orientation = 'vertical')
        if axidx[1] == 0:
            axes[axidx].set_ylabel('Position [µm]')
        if axidx[0] == axes.shape[0] - 1:
            axes[axidx].set_xlabel('Position [µm]')
        axes[axidx].set_title(title)
        axes[axidx].set_aspect('equal')

    
    

def StrainMapHistogram(indexed_fileseries: file_parsing.FitFileSeries, 
                       multiplier: float = 1e4, 
                       size: tuple = (18,10),
                       fit: bool = False, **kwargs) -> tuple:
    
    exx = (indexed_fileseries.exx).reshape(indexed_fileseries.nb_files) * multiplier
    eyy = (indexed_fileseries.eyy).reshape(indexed_fileseries.nb_files) * multiplier
    ezz = (indexed_fileseries.ezz).reshape(indexed_fileseries.nb_files) * multiplier
    exy = (indexed_fileseries.exy).reshape(indexed_fileseries.nb_files) * multiplier
    exz = (indexed_fileseries.exz).reshape(indexed_fileseries.nb_files) * multiplier
    eyz = (indexed_fileseries.eyz).reshape(indexed_fileseries.nb_files) * multiplier
    
    strain  = [exx, eyy, ezz, exy, exz, eyz]
    xlabels = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    
    fig, ax = plt.subplots(2, 3)
    fig.subplots_adjust(hspace = 0.25, wspace = 0.2)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    for axidx, data, xlabel in zip(np.ndindex(ax.shape), strain, xlabels):
        counts, bins, patches = ax[axidx].hist(data, **kwargs)
        
        if fit:       
            # Compute the bins centers. Used when evaluating the fitting function (__gaussian__)
            bin_centers = bins[:-1] + np.diff(bins)/2
            # Compute the fit_params [A, mu, sigma], returned covariance is trashed   
            fit_params, _ = curve_fit(__gaussian__, bin_centers, counts, p0 = (50, 0, 2))
            
            # Plot result
            xlims = ax[axidx].get_xlim()
            xvals = np.linspace(xlims[0], xlims[1], 200)
            
            ax[axidx].plot(xvals, __gaussian__(xvals, *fit_params), color = 'red', linewidth = 2)
            ax[axidx].set_title(f'A = {fit_params[0]:.3f}, μ = {fit_params[1]:.3f}, σ = {fit_params[2]:.3f}')
    
        ax[axidx].set_xlabel(xlabel)
        ax[axidx].set_ylabel('Counts')
        ax[axidx].xaxis.label.set_size(14)
        

    return fig, ax

def LatticeParamsMap(xech: np.ndarray, yech: np.ndarray, indexed_fileseries: file_parsing.FitFileSeries, 
              scale: str = 'default', size = (21,10), **kwargs) -> tuple:
    
    a = indexed_fileseries.a_prime
    b = indexed_fileseries.a_prime
    c = indexed_fileseries.a_prime
    alpha = indexed_fileseries.a_prime
    beta  = indexed_fileseries.a_prime
    gamma = indexed_fileseries.a_prime
    
    if scale == 'default':
        plotvmin = np.repeat(None, 6)
        plotvmax = np.repeat(None, 6)
    
    elif scale == 'mean3sigma':
        plotvmin = np.array([np.nanmean(exx) - 3*np.nanstd(exx),
                             np.nanmean(eyy) - 3*np.nanstd(eyy),
                             np.nanmean(ezz) - 3*np.nanstd(ezz),
                             np.nanmean(exy) - 3*np.nanstd(exy),
                             np.nanmean(exz) - 3*np.nanstd(exz),
                             np.nanmean(eyz) - 3*np.nanstd(eyz)])
        
        plotvmax = np.array([np.nanmean(exx) + 3*np.nanstd(exx),
                             np.nanmean(eyy) + 3*np.nanstd(eyy),
                             np.nanmean(ezz) + 3*np.nanstd(ezz),
                             np.nanmean(exy) + 3*np.nanstd(exy),
                             np.nanmean(exz) + 3*np.nanstd(exz),
                             np.nanmean(eyz) + 3*np.nanstd(eyz)])
        
    elif scale == 'uniform':
        plotvmin = np.nanmin([np.nanmin(exx), np.nanmin(eyy), np.nanmin(ezz), np.nanmin(exy), np.nanmin(exz), np.nanmin(eyz)])
        plotvmax = np.nanmax([np.nanmax(exx), np.nanmax(eyy), np.nanmax(ezz), np.nanmax(exy), np.nanmax(exz), np.nanmax(eyz)])
        
        plotvmax = np.max([np.abs(plotvmin), np.abs(plotvmax)])
        plotvmin = - plotvmax
        
        plotvmin = np.repeat(plotvmin, 6)
        plotvmax = np.repeat(plotvmax, 6)
    
    elif scale == 'other':
        try:
            plotvmin = kwargs.pop('vmin')
            plotvmax = kwargs.pop('vmax')
            
            plotvmin = np.repeat(plotvmin, 6)
            plotvmax = np.repeat(plotvmax, 6)
        except KeyError:
            raise KeyError("If you select scale = 'other' you must specify vmin and vmax")
    
    else:
        raise Exception("scale must be in the list ['default', 'mean3sigma', 'uniform', 'other']")
    
    titles = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    strain = [exx, eyy, ezz, exy, exz, eyz]
    
    fig, ax = plt.subplots(2, 3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    for axidx, data, title, plotmin, plotmax in zip(np.ndindex(ax.shape), strain, titles, plotvmin, plotvmax):
        im = ax[axidx].pcolormesh(xech, yech, data, vmin = plotmin, vmax = plotmax, **kwargs)
        ax[axidx].set_xlabel('Position [µm]')
        ax[axidx].set_ylabel('Position [µm]')
        ax[axidx].set_title(title)
        ax[axidx].set_aspect('equal')
        ax[axidx].title.set_size(16)

        plt.colorbar(im)
    
    return fig, ax
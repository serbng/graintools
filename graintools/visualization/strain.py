import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from graintools.visualization._utils import draw_colorbar
from graintools.classes import FitFileSeries
from graintools.utils.text import tabular_data

def __gaussian__(x, A, mu, sigma):
    return A * np.exp(- (x - mu)**2 / (2 * sigma**2))

def strain_map(sample_x: np.ndarray, 
               sample_y: np.ndarray, 
               ffs: FitFileSeries,
               multiplier:  float = 1e4, 
               scale:         str = 'default',
               reshape_order: str = 'C',
               summary:      bool = False,
               **kwargs):
    """Plot the six strain components εxx, εyy, εzz, εxy, εxz, εyz.
    
    Parameters
    ----------
    sample_x        np.ndarray: 2D mesh of the x positions of the xech motor
    sample_x        np.ndarray: 2D mesh of the x positions of the yech motor
    ffs          FitFileSeries: Objected containing the information of a folder of parsed .fit files
    multiplier           float: Value multiplied to each strain component. Defaults to 1e4
    scale                  str: Must be in {'default', 'mean3sigma', 'uniform', 'other'}.
                                * 'default'    lets matplotlib lets matplotlib decide the scales for
                                               each plot: each plot will have a colorbar between its
                                               minimum and maximum value.
                                * 'mean3sigma' each plot will have a colorbar between mean - 3sigma
                                               and mean + 3sigma.
                                               The value 3 can be substituted with any value and is
                                               parsed as a float. Example 'mean4.5sigma' will work.
                                * 'uniform'    The same colorbar will be applied to all components.
                                               the limits are between +- max(np.abs(components)).
                                * 'other'      Custom values for the colorbar limits will be applied
                                               to all plots. vmin and vmax kwargs must be provided.
    reshape_order          str: Must be in {'C', 'F', 'A'}. Refer to numpy.reshape documentation. 
                                Defaults to 'C'.
                                Notes:
                                The data extracted from the FitFileSeries object is reshaped to
                                match the sample_x shape. This variable is passed to numpy.reshape
                                to specify how to reshape it.
                                https://numpy.org/doc/stable/reference/generated/numpy.reshape.html
    summary               bool: Print a table summarizing some notable values for each component.
                                (Mean, STD, Mean+3*STD, Mean-3*STD, Max, Min)
                                
    Keyword arguments
    ----------
    kwargs: passed to matplotlib.pyplot.pcolormesh        
    """
    
    fig, axes = plt.subplots(2,3, figsize = (11, 6))
    
    normalized_strain = ffs.deviatoric_strain_crystal_frame * multiplier
    voigt_indices     = [(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)]
    strain_components = [normalized_strain[:, index[0], index[1]] for index in voigt_indices]
    titles = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    
    # indices of the xx, yy, zz, xy, xz, yz components in the flattened matrix
    indices = [0, 4, 8, 1, 2, 5]
    means    = np.nanmean(normalized_strain, axis = 0).flatten()[indices]
    std_devs = np.nanstd( normalized_strain, axis = 0).flatten()[indices]
    maxima   = np.nanmax( normalized_strain, axis = 0).flatten()[indices]
    minima   = np.nanmin( normalized_strain, axis = 0).flatten()[indices]
    
    if summary:
        # Print table with strain components ranges
        table_col  = ['µ', 'σ', 'µ - 3σ', 'µ + 3σ', 'Minimum', 'Maximum']
        table_row  = ['ε_xx', 'ε_yy', 'ε_zz', 'ε_xy', 'ε_xz', 'ε_yz']
        table_data = np.vstack((means, 
                               std_devs, 
                               means - 3*std_devs,
                               means + 3*std_devs,
                               minima,
                               maxima)).T

        print(tabular_data(table_col, table_row, table_data))
    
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
    
    for axidx, data, title, plotmin, plotmax in zip(np.ndindex(axes.shape), 
                                                    strain_components, 
                                                    titles, 
                                                    plotvmin, 
                                                    plotvmax):
        
        image = axes[axidx].pcolormesh(sample_x, 
                                       sample_y, 
                                       data.reshape(sample_x.shape, order = reshape_order), 
                                       vmin = plotmin, vmax = plotmax, **kwargs)
        
        draw_colorbar(image, axes[axidx])
        if axidx[1] == 0:
            axes[axidx].set_ylabel('Position [µm]')
        if axidx[0] == axes.shape[0] - 1:
            axes[axidx].set_xlabel('Position [µm]')
        axes[axidx].set_title(title)
        axes[axidx].set_aspect('equal')
        
    fig.tight_layout()
    

def strain_histogram(ffs: FitFileSeries, 
                     multiplier: float = 1e4,
                     fit: bool = False, **kwargs):
    """Plot the histogram of the six strain components εxx, εyy, εzz, εxy, εxz, εyz.
    
    Parameters
    ----------
    ffs          FitFileSeries: Objected containing the information of a folder of parsed .fit files
    multiplier           float: Value multiplied to each strain component. Defaults to 1e4
    fit                   bool: Fit the histogram with a gaussian. The fit parameters will be printed
                                as the title of each subplot.
    
    Keyword arguments
    ----------
    kwargs: passed to matplotlib.pyplot.hist   
    """
    
    normalized_strain = ffs.deviatoric_strain_crystal_frame * multiplier
    voigt_indices     = [(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)]
    strain_components = [normalized_strain[:, index[0], index[1]] for index in voigt_indices]
    
    xlabels = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    
    fig, axes = plt.subplots(2, 3, figsize = (11, 7))
    
    for axidx, data, xlabel in zip(np.ndindex(axes.shape), 
                                   strain_components, 
                                   xlabels):
        
        counts, bins, patches = axes[axidx].hist(data, **kwargs)
        
        if fit:       
            # Compute the bins centers. Used when evaluating the fitting function (__gaussian__)
            bin_centers = bins[:-1] + np.diff(bins)/2
            # Compute the fit_params [A, mu, sigma], returned covariance is trashed   
            fit_params, _ = curve_fit(__gaussian__, bin_centers, counts, p0 = (50, 0, 2))
            
            # Plot result
            xlims = axes[axidx].get_xlim()
            xvals = np.linspace(xlims[0], xlims[1], 200)
            
            axes[axidx].plot(xvals, __gaussian__(xvals, *fit_params), color = 'red', linewidth = 2)
            axes[axidx].set_title(f'A = {fit_params[0]:.1f}, μ = {fit_params[1]:.2f}, σ = {fit_params[2]:.2f}')
    
        axes[axidx].set_xlabel(xlabel)
        if axidx[1] == 0:
            axes[axidx].set_ylabel('Counts')
        
    fig.tight_layout()
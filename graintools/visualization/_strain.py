import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.optimize import curve_fit
from graintools.classes import FitFileSeries
from graintools.utils import tabular_data
from graintools.visualization import (draw_colorbar, 
                                      cbarticks_zero_centered, 
                                      cbarticks_scientific)

def __gaussian__(x, A, mu, sigma):
    return A * np.exp(- (x - mu)**2 / (2 * sigma**2))

def strain_map(sample_x: np.ndarray, 
               sample_y: np.ndarray, 
               ffs: FitFileSeries,
               multiplier:  float = 1e4, 
               scale:         str = 'default',
               reshape_order: str = 'C',
               summary:      bool = False,
               cbar_norm:     bool = False,
               **kwargs):
    """Plot the six strain components εxx, εyy, εzz, εxy, εxz, εyz.
    
    Parameters
    ----------
    sample_x        np.ndarray: 2D mesh of the x positions in the sample space
    sample_x        np.ndarray: 2D mesh of the y positions in the sample space
    tensors         np.ndarray: 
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
    **kwargs : dict - passed to matplotlib.pyplot.pcolormesh

        Additional keyword arguments:
        

        - cbar_width : str, optional
            Defines the size of the colorbar as a percentage of the plot. Example: `cbar_width='20%'`. Default is '10%'.
        - cbar_norm : bool, optional
            If True, centers the colorbar values at 0. Default is False
        - nrows : int, optional
            Number of rows in the subplot grid. Default is 2.
        - ncols : int, optional
            Number of columns in the subplot grid. Default is 3.


    Returns:
    --------
    tuple
        (fig, ax) matplotlib figure and axis objects.
            
    """

    cbar_width = kwargs.pop('cbar_width', '10%')
    nrows = kwargs.pop('nrows', 2)
    ncols = kwargs.pop('ncols', 3)

    fig, axes = plt.subplots(nrows, ncols, figsize = (11,6))
    
    normalized_strain = ffs.deviatoric_strain_crystal_frame * multiplier
    voigt_indices     = [(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)]
    strain_components = [normalized_strain[:, index[0], index[1]] for index in voigt_indices]
    titles = ['ε$_{xx}$', 'ε$_{yy}$', 'ε$_{zz}$', 'ε$_{xy}$', 'ε$_{xz}$', 'ε$_{yz}$']
    
    
    if summary:
         # indices of the xx, yy, zz, xy, xz, yz components in the flattened matrix
        indices = [0, 4, 8, 1, 2, 5]
        means    = np.nanmean(normalized_strain, axis = 0).flatten()[indices]
        std_devs = np.nanstd( normalized_strain, axis = 0).flatten()[indices]
        maxima   = np.nanmax( normalized_strain, axis = 0).flatten()[indices]
        minima   = np.nanmin( normalized_strain, axis = 0).flatten()[indices]
        # Print table with strain components ranges
        table_cols = ['µ', 'σ', 'µ - 3σ', 'µ + 3σ', 'Minimum', 'Maximum']
        table_rows = ['ε_xx', 'ε_yy', 'ε_zz', 'ε_xy', 'ε_xz', 'ε_yz']
        table_data = np.vstack((means, 
                               std_devs, 
                               means - 3*std_devs,
                               means + 3*std_devs,
                               minima,
                               maxima)).T

        print(tabular_data(table_cols, table_rows, table_data))
        
    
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
        
        norm, cbar_ticks = cbarticks_zero_centered(vmin=plotmin, vmax=plotmax) if cbar_norm else (None, None)
        #cbar_ticks = np.fix([plotmin,plotmin/2,0,plotmax/2,plotmax]) if cbar_norm else None
       
        
        image = axes[axidx].pcolormesh(sample_x, 
                                       sample_y, 
                                       data.reshape(sample_x.shape, order = reshape_order), 
                                       vmin=None if cbar_norm else plotmin, 
                                       vmax=None if cbar_norm else plotmax,
                                       norm = norm,
                                       **kwargs)
        
        draw_colorbar(image, width=cbar_width, ticks=cbar_ticks)

        # Set axis labels on the perimiter
        if axidx[1] == 0:
            axes[axidx].set_ylabel('Position [µm]')
        if axidx[0] == axes.shape[0] - 1:
            axes[axidx].set_xlabel('Position [µm]')
        axes[axidx].set_title(title)
        axes[axidx].set_aspect('equal')
        
    fig.tight_layout()

    return fig, axes

def strain4map(sample_x: np.ndarray, 
               sample_y: np.ndarray, 
               ffs: FitFileSeries,
               multiplier: float = 1e4, 
               scale: str = 'default',
               reshape_order: str = 'C',
               summary: bool = False,
               cbar_norm: bool = False,
               **kwargs):
    """Plot four strain components: (εxx+εyy)/2, εzz, εxy, (εxz+εyz)/2.
    
    Parameters
    ----------
    sample_x        np.ndarray: 2D mesh of the x positions of the xech motor
    sample_y        np.ndarray: 2D mesh of the y positions of the yech motor
    ffs          FitFileSeries: Object containing the information of a folder of parsed .fit files
    multiplier           float: Value multiplied to each strain component. Defaults to 1e4
    scale                  str: Defines the colorbar scale. Options: 'default', 'meanNsigma', 'uniform', 'other'.
    reshape_order          str: Defines the reshape order for the data array. Defaults to 'C'.
    summary               bool: If True, prints a summary table with statistical values.
    cbar_norm             bool: If True, centers the colorbar at 0.
    
    Keyword arguments
    ----------
    **kwargs : dict - passed to matplotlib.pyplot.pcolormesh
    
        Additional options:
        - cbar_width : str, optional
            Defines the colorbar size as a percentage of the plot. Default is '10%'.
    
    Returns:
    --------
    tuple
        (fig, axes) matplotlib figure and axis objects.
    """
    
    cbar_width = kwargs.pop('cbar_width', '10')

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))  # 2x2 grid for four components
    
    normalized_strain = ffs.deviatoric_strain_crystal_frame * multiplier
    
    # Extracting strain components
    ε_xx = normalized_strain[:, 0, 0]
    ε_yy = normalized_strain[:, 1, 1]
    ε_zz = normalized_strain[:, 2, 2]
    ε_xy = normalized_strain[:, 0, 1]
    ε_xz = normalized_strain[:, 0, 2]
    ε_yz = normalized_strain[:, 1, 2]
    
    # Computing the required strain components
    strain_components = [
        (ε_xx + ε_yy) / 2,   # Mean in-plane strain
        ε_zz,                # Out-of-plane strain
        ε_xy,                # Shear component
        (ε_xz + ε_yz) / 2    # Mean out-of-plane shear
    ]
    
    titles = [r'$(\varepsilon_{xx} + \varepsilon_{yy})/2$', r'$\varepsilon_{zz}$', r'$\varepsilon_{xy}$', r'$(\varepsilon_{xz} + \varepsilon_{yz})/2$']
    

    means = np.nanmean(strain_components, axis=1)
    std_devs = np.nanstd(strain_components, axis=1)
    maxima = np.nanmax(strain_components, axis=1)
    minima = np.nanmin(strain_components, axis=1)

    if summary:
        table_col = ['µ', 'σ', 'µ - 3σ', 'µ + 3σ', 'Min', 'Max']
        table_row = ['(εxx+εyy)/2', 'εzz', 'εxy', '(εxz+εyz)/2']
        table_data = np.vstack((means, 
                                std_devs, 
                                means - 3 * std_devs,
                                means + 3 * std_devs,
                                minima,
                                maxima)).T

        print(tabular_data(table_col, table_row, table_data))

    # Define color scale ranges
    if scale == 'default':
        plotvmax = [None] * 4
        plotvmin = [None] * 4
    
    elif scale.startswith('mean') and scale.endswith('sigma'):
        std_mul = float(scale.split('mean')[-1].split('sigma')[0]) 
        plotvmax = [means[i] + std_mul * std_devs[i] for i in range(4)]
        plotvmin = [means[i] - std_mul * std_devs[i] for i in range(4)]
        
    elif scale == 'uniform':
        plotvmax = np.abs([minima.min(), maxima.max()]).max()
        plotvmin = -plotvmax

        plotvmin = [plotvmin] * 4
        plotvmax = [plotvmax] * 4
    
    elif scale == 'other':
        try:
            plotvmin = [kwargs.pop('vmin')] * 4
            plotvmax = [kwargs.pop('vmax')] * 4
        except KeyError:
            raise KeyError("If you select scale = 'other', you must specify vmin and vmax")
    
    else:
        raise ValueError("scale must be in the list ['default', 'meanNsigma', 'uniform', 'other']")

    # Plot each strain component
    for axidx, data, title, plotmin, plotmax in zip(np.ndindex(axes.shape), 
                                                    strain_components, 
                                                    titles, 
                                                    plotvmin, 
                                                    plotvmax):

        norm = TwoSlopeNorm(vmin=plotmin, vcenter=0, vmax=plotmax) if cbar_norm else None
        cbar_ticks = np.round([plotmin+0.1, plotmin/2, 0, plotmax/2, plotmax-0.1], 1) if cbar_norm else None
        
        image = axes[axidx].pcolormesh(sample_x, 
                                       sample_y, 
                                       data.reshape(sample_x.shape, order=reshape_order), 
                                       vmin=None if cbar_norm else plotmin, 
                                       vmax=None if cbar_norm else plotmax,
                                       norm=norm,
                                       **kwargs)
        
        draw_colorbar(image, cbar_width, ticks=cbar_ticks)

        if axidx[1] == 0:
            axes[axidx].set_ylabel('Position [µm]')
        if axidx[0] == axes.shape[0] - 1:
            axes[axidx].set_xlabel('Position [µm]')
        axes[axidx].set_title(title)
        axes[axidx].set_aspect('equal')
        
    fig.tight_layout()

    return fig, axes
    
    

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


def plot_strain_for_slice(ffs: FitFileSeries, sample_x: np.ndarray, slice_range: tuple):
    """
    Plots the mean strain values (εzz and (εxx + εyy)/2) per column 
    for a given range of x positions.

    Parameters
    ----------
    ffs : FitFileSeries
        Object containing the information of a folder of parsed .fit files.
    sample_x : np.ndarray
        2D mesh of the x positions of the xech motor.
    slice_range : tuple
        Range of indices to slice the x positions and strain data.
    
    Returns
    -------
    fig, ax : matplotlib figure and axis objects.
    """
    
    normalized_strain = ffs.deviatoric_strain_crystal_frame 
    
    # Extracting strain components and reshaping
    ε_xx = normalized_strain[:, 0, 0].reshape(sample_x.shape, order='F')
    ε_yy = normalized_strain[:, 1, 1].reshape(sample_x.shape, order='F')
    ε_zz = normalized_strain[:, 2, 2].reshape(sample_x.shape, order='F')

    # Computing the required strain components
    mean_in_plane_strain = (ε_xx + ε_yy) / 2  # Mean in-plane strain
    strain_components = [mean_in_plane_strain, ε_zz]  # List of required strain components
    
    # Compute mean strain components per column
    strain_mean = [np.nanmean(component, axis=0) for component in strain_components]
    
    # Extract x positions and strain values for the given slice range
    x = sample_x[0, slice_range[0]:slice_range[1]]  # Taking first row since x positions are the same for each column
    epsilon_xx_yy_vals = strain_mean[0][slice_range[0]:slice_range[1]]
    epsilon_zz_vals = strain_mean[1][slice_range[0]:slice_range[1]]

    # Plot experimental strain values
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, epsilon_zz_vals * 100, label=r'Experimental $\epsilon_{zz}$', color='orange', linewidth=2)
    ax.scatter(x, epsilon_xx_yy_vals * 100, label=r'Experimental $(\epsilon_{xx} + \epsilon_{yy}) / 2$', color='purple', linewidth=2)

    # Print mean and standard deviation
    print(f'Mean εzz: {np.mean(epsilon_zz_vals * 1e4):.2f}')
    print(f'Std εzz: {np.std(epsilon_zz_vals * 100):.2f}')
    print(f'Mean (εxx + εyy)/2: {np.mean(epsilon_xx_yy_vals * 1e4):.2f}')
    print(f'Std (εxx + εyy)/2: {np.std(epsilon_xx_yy_vals * 100):.2f}')
    
    # Axis labels and formatting
    ax.set_xlabel('Position (µm)')
    ax.set_ylabel('Strain Shell Region (%)')
    ax.legend()
    ax.grid()
    
    plt.show()
    
    return fig, ax

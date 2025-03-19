from matplotlib.pyplot import colorbar
from mpl_toolkits.axes_grid1 import make_axes_locatable

def draw_colorbar(image, axis):
    """
    Make colorbars with the same width for a given image
    
    Parameters
    -----------
    image  [matplotlib.cm.ScalarMappable]: Ex.: AxesImage, ContourSet, QuadMesh... 
                                           Object returned by any matplotlib plotting function
                                           that supports a colorbar
    axis           [matplotlib.axes.Axes]: where the plot is located
    """
    divider = make_axes_locatable(axis)
    cbar_ax = divider.append_axes('right', '5%', pad = 0.1)
    colorbar(image, cax = cbar_ax, orientation = 'vertical')
import sys, os

_tqdm_kwargs = {"ascii": False,
                "bar_format": "{desc: <20}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                "ncols": 80}

def envsetup(location='remote'):
    esrf  = '/gpfs/jazzy/data/bm32/inhouse/STAFF/SERGIOB/phd/'
    local = '/Users/sergio/Documents/phd/'
    
    if location == 'remote':
        path = esrf
    elif location == 'local':
        path = local
        
    sys.path.append(path)
    
def plot_style(style):
    if style not in ["jupyter_dark", "jupyter_light", "default", "atom_dark", "jupyter_night"]:
        print("Don't know that style")
        return
    
    import matplotlib as mpl
    #mpl.rcParams["font.family"] = "monospace"
    #mpl.rcParams["font.monospace"] = ["FreeMono"]
    
    if style == "jupyter_dark":
        mpl.style.use('dark_background')
        mpl.rcParams['figure.facecolor'] = '#111111'
        mpl.rcParams['axes.facecolor']   = '#FFFFFF'

    elif style == "jupyter_night":
        mpl.style.use('dark_background')
        mpl.rcParams['figure.facecolor'] = '#04080C'
        mpl.rcParams['axes.facecolor']   = '#FFFFFF'
    
    elif style in ["jupyter_light", "default"]:
        mpl.style.use('default')
        
    elif style == "atom_dark":
        style_params = {
        'text.color':         '#ACB2BE',
        'xtick.color':        '#ACB2BE', # color of the ticks
        'xtick.labelcolor':   'inherit', # color of the tick labels or inherit from xtick.color
        'ytick.color':        '#ACB2BE', # color of the ticks
        'ytick.labelcolor':   'inherit', # color of the tick labels or inherit from xtick.color
        'axes.facecolor':     '#2D3139', # axes background color
        'axes.edgecolor':     '#ACB2BE', # axes edge color
        'axes.linewidth':     0.8      , # edge line width
        'axes.grid':          False    , # display grid or not
        'axes.grid.axis':     'both'   , # which axis the grid should apply to
        'axes.grid.which':    'major'  , # grid lines at {major, minor, both} ticks
        'axes.titlelocation': 'center' , # alignment of the title: {left, right, center}
        'axes.titlesize':     'large'  , # font size of the axes title
        'axes.titleweight':   'normal' , # font weight of title
        'axes.titlecolor':    '#ACB2BE', # color of the axes title, auto falls back to text.color as default value
        'axes.labelcolor':    '#ACB2BE',
        'figure.titlesize':   'large'  , # size of the figure title (``Figure.suptitle()``)
        'figure.titleweight': 'normal' , # weight of the figure title
        'figure.labelsize':   'large'  , # size of the figure label (``Figure.sup[x|y]label()``)
        'figure.labelweight': 'normal' , # weight of the figure label
        'figure.figsize':     (6.4, 4.8),# figure size in inches
        'figure.dpi':         100,       # figure dots per inch
        'figure.facecolor':   '#292C33', # figure face color
        'figure.edgecolor':   'white'  , # figure edge color
        'figure.frameon':     True       # enable figure frame
        }
        mpl.style.use(style_params)
        
def fetch_path(dataset, location):
    pass

def root_directory(location: str = 'remote'):
    if location == 'remote':
        return '/gpfs/jazzy/data/bm32/inhouse/STAFF/SERGIOB/github_repo'
    elif location == 'local':
        return '/Users/sergio/Documents/phd'
    else:
        raise(ValueError, "Don't know this location. Available options are 'remote' or 'local'.")
        
class HidePrint:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout
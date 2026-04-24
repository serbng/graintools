__author__ = "Sergio Bongiorno"
__version__ = "0.2"

from . import peaks, segmentation, utils

# simulation depends on lauetools, which prints config logs on import.
# Lazy-load it so that importing graintools doesn't trigger this.
def __getattr__(name):
    if name == "simulation":
        from . import simulation
        return simulation
    raise AttributeError(f"module 'graintools' has no attribute {name!r}")
"""MUZarr: open MUSE FITS datacubes as xarray Datasets via VirtualiZarr."""

from muzarr.accessor import MuzarrAccessor
from muzarr.open import open_cube, open_virtual_cube

__all__ = ["MuzarrAccessor", "open_cube", "open_virtual_cube", "__version__"]
__version__ = "0.1.0"

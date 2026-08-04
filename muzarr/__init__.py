"""MUZarr: open MUSE FITS datacubes as xarray Datasets via VirtualiZarr."""

from muzarr.accessor import MuzarrAccessor
from muzarr.align import remap_wavelength_mask, remap_wavelength_windows
from muzarr.exposures import ExposureCatalog, discover_cubes, open_exposures, peek_header
from muzarr.open import open_cube, open_virtual_cube

__all__ = [
    "ExposureCatalog",
    "MuzarrAccessor",
    "discover_cubes",
    "open_cube",
    "open_exposures",
    "open_virtual_cube",
    "peek_header",
    "remap_wavelength_mask",
    "remap_wavelength_windows",
    "__version__",
]
__version__ = "0.2.0"

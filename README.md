# MUZarr

Open [MUSE](https://www.eso.org/sci/facilities/develop/instruments/muse.html) FITS datacubes as [xarray](https://docs.xarray.dev/) Datasets, using [VirtualiZarr](https://virtualizarr.readthedocs.io/) under the hood.

MUZarr is a compact helper around VirtualiZarr’s FITS parser. It virtualizes the usual MUSE extensions (`DATA`, `STAT`, and optionally `DQ`), attaches wavelength coordinates from the FITS WCS, and exposes header information through Dataset attributes and a dedicated `ds.muzarr` accessor.

## Install

```bash
pip install -e ".[test]"
```

Core dependencies: `virtualizarr[fits]`, `xarray`, `zarr`, `astropy`, `obstore`.  
Optional: `dask` (chunked lazy arrays), `mpdaf` (comparison tests/benchmarks).

## Quick start

```python
import muzarr

ds = muzarr.open_cube("DATACUBE.fits")
print(ds)
print(ds.muzarr.summary())

# Header access
object_name = ds.muzarr.primary_header["OBJECT"]
bunit = ds.muzarr.data_header["BUNIT"]
exptime = ds.muzarr.get("EXPTIME")
wcs = ds.muzarr.wcs

# Simple operations with xarray
white = ds.flux.sum("wavelength", skipna=True)
spectrum = ds.flux.mean(("y", "x"), skipna=True)
band = ds.sel(wavelength=slice(6560, 6580)).flux.mean("wavelength")
```

By default MUZarr:

- includes `DATA` / `STAT` / `DQ` when present
- renames them to `flux` / `variance` / `dq`
- uses dimensions `(wavelength, y, x)`
- opens lazily via a VirtualiZarr `ManifestStore` (arrays are read on demand)

Use `load=True` to materialize arrays immediately, or `open_virtual_cube()` for a ManifestArray-only virtual Dataset.

## Header information

| Access | Meaning |
|---|---|
| `ds.attrs` | Primary-header keywords (plus internal `_muzarr` metadata) |
| `ds.flux.attrs` | DATA-extension keywords (WCS, `BUNIT`, …) |
| `ds.muzarr.primary_header` | `astropy.io.fits.Header` for the primary HDU |
| `ds.muzarr.data_header` | Header for the DATA extension |
| `ds.muzarr.stat_header` / `dq_header` | STAT / DQ headers when present |
| `ds.muzarr.header` | Merged primary + DATA header for convenient lookups |
| `ds.muzarr.wcs` | `astropy.wcs.WCS` from the DATA header |
| `ds.muzarr.summary()` | Short human-readable cube summary |

## Tests

```bash
pytest
```

The suite builds synthetic MUSE-like cubes (no large downloads required) and checks:

- opening / extension selection / renaming
- value parity with FITS and with MPDAF
- wavelength coordinates and WCS
- header/accessor behaviour
- white-light, mean spectrum, subcube, and spaxel operations

## Benchmarks vs MPDAF

```bash
pytest -m benchmark
# or
python3 scripts/run_benchmarks.py --shape 800 80 80
```

Benchmarks compare wall time and process RSS delta for open, white-light image, mean spectrum, subcube extraction, and single-spaxel spectrum. Example on a synthetic `(800, 80, 80)` float32 cube (~39 MiB on disk):

| Operation | Library | Time (ms) | RSS delta (MiB) |
|---|---|---:|---:|
| open | muzarr | 34 | 0.9 |
| open | mpdaf | 7 | 0.6 |
| white_light | muzarr | 52 | 85 |
| white_light | mpdaf | 60 | 83 |
| mean_spectrum | muzarr | 18 | 0.2 |
| mean_spectrum | mpdaf | 26 | 4.9 |
| subcube | muzarr | 8 | 0.1 |
| subcube | mpdaf | 2 | 0.0 |
| spaxel_spectrum | muzarr | 8 | 0.0 |
| spaxel_spectrum | mpdaf | 1 | 0.0 |

FITS image extensions are virtualized as a single chunk each, so MUZarr’s strengths are xarray/VirtualiZarr integration and lazy Dataset workflows rather than MPDAF-beating single-file micro-slices. Re-run the script on your hardware for local numbers.

## API

```python
muzarr.open_cube(
    path,
    *,
    extensions=None,     # default: DATA, STAT, DQ (if present)
    rename_vars=True,    # DATA→flux, STAT→variance, DQ→dq
    chunks="auto",       # Dask chunks from native layout; None disables
    load=False,          # True loads arrays into memory
    drop_variables=None,
)

muzarr.open_virtual_cube(path, ...)  # VirtualiZarr ManifestArray Dataset
```

## License

MIT

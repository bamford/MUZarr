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
- **chunks along wavelength** into contiguous full spatial planes (see below)

Use `load=True` to materialize arrays immediately, or `open_virtual_cube()` for a ManifestArray-only virtual Dataset.

### Why chunk a FITS datacube?

Kerchunk’s FITS parser records each image HDU as one Zarr chunk (the whole extension is one contiguous byte range). That is the wrong default for an IFS cube: narrow-band images and spectral work should not pull the entire `DATA` extension.

MUZarr therefore splits each virtualized array along the spectral axis. FITS cubes are uncompressed C-order `(z, y, x)`, so chunks of shape `(cz, ny, nx)` are still single contiguous byte ranges—no data is copied. Spatial sub-chunks would not be contiguous, so virtual chunking is spectral-only. Requested chunk sizes are snapped down to a divisor of the spectral length so every chunk has equal shape.

```python
ds = muzarr.open_cube("DATACUBE.fits")                 # auto spectral chunks
ds = muzarr.open_cube("DATACUBE.fits", chunks=64)      # 64 wavelength planes
ds = muzarr.open_cube("DATACUBE.fits", chunks=None)    # kerchunk single-chunk layout
```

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
pytest   # unit tests; realistic benchmarks are deselected by default
```

The suite builds synthetic MUSE-like cubes (no large downloads required) and checks:

- opening / extension selection / renaming
- value parity with FITS and with MPDAF
- wavelength coordinates and WCS
- header/accessor behaviour
- white-light, mean spectrum, subcube, and spaxel operations
- spectral ManifestStore chunking

## Benchmarks vs MPDAF

Benchmarks use a **typical reduced MUSE cube** shape `(3682, 308, 315)` (~1.4 GiB float32 per DATA/STAT extension, ~2.7 GiB FITS file).

```bash
pytest -m benchmark
# or
python3 scripts/run_benchmarks.py
```

Override with `--shape nz ny nx` or `MUZARR_BENCH_SHAPE=nz,ny,nx`.

Example on a synthetic `(3682, 308, 315)` float32 cube (**2.66 GiB** on disk; MUZarr spectral chunks of 14 wavelength planes):

| Operation | Library | Time (ms) | RSS delta (MiB) |
|---|---|---:|---:|
| open | muzarr | 37 | 0.9 |
| open | mpdaf | 7 | 0.6 |
| white_light | muzarr | 470 | 159 |
| white_light | mpdaf | 6477 | 5792 |
| mean_spectrum | muzarr | 498 | 14 |
| mean_spectrum | mpdaf | 2756 | 0\* |
| subcube | muzarr | 17 | 10 |
| subcube | mpdaf | 2 | 0\* |
| spaxel_spectrum | muzarr | 285 | 16 |
| spaxel_spectrum | mpdaf | 2 | 0\* |

\*Later MPDAF RSS deltas can read ~0 because the `Cube` already holds DATA/STAT in process memory after the first heavy op. MUZarr stays lazy; white-light is the clearest like-for-like memory comparison. Spaxel spectra are strided in C-order FITS, so MUZarr still touches every spectral chunk.

## API

```python
muzarr.open_cube(
    path,
    *,
    extensions=None,     # default: DATA, STAT, DQ (if present)
    rename_vars=True,    # DATA→flux, STAT→variance, DQ→dq
    chunks="auto",       # spectral virtual chunks; int / {"wavelength": n} / None
    load=False,          # True loads arrays into memory
    drop_variables=None,
)

muzarr.open_virtual_cube(path, ...)  # VirtualiZarr ManifestArray Dataset
```

## License

MIT

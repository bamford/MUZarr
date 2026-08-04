# Sky residual / multi-exposure FoV with MUZarr

This note sketches the Achlys-style workflow: lazy multi-exposure opens, FoV
images for masking, sky-spectrum percentiles, then one explicit dense hand-off
for NMF. Defaults stay lazy; only documented steps load full cubes.

## 1. Discover and peek (~30 exposures)

```python
import muzarr

with muzarr.open_exposures("/data/muse/raw", chunks="auto") as cat:
    for row in cat.summary():
        print(row["filename"], row.get("EXPTIME"), row.get("AIRMASS"), row.get("SEEING"))
```

`peek_header` / `cat.summary()` read primary (and shape) cards only — no DATA bytes.

## 2. Lazy open one cube; white-light + sky-line FoV

```python
    ds = cat[0]  # still lazy / spectrally chunked
    print(ds.muzarr.summary())

    white = ds.muzarr.mean_image()  # full spectral mean → 2D
    continuum = ds.muzarr.mean_image(wave_min=5100, wave_max=5200)

    # OH / sky-line set as wavelength windows or a boolean mask
    oh = ds.muzarr.band_image(windows=[(8340, 8350), (8790, 8800)])
```

These collapses read **only spectral chunks that intersect the selection**. Peak
RSS stays near one (or a few) spectral slabs of full spatial planes — not the
full cube.

## 3. Mask sources; sky spectrum percentiles

```python
    import numpy as np

    # sky_mask: True on sky spaxels (build however you like from `white`)
    sky_mask = white.values < np.nanpercentile(white.values, 40)

    sky = ds.muzarr.sky_spectrum(sky_mask, quantiles=(0.16, 0.5, 0.84))
    # sky dims: (quantile, wavelength) — computed chunk-by-chunk along λ
    median_sky = sky.sel(quantile=0.5)
```

## 4. Cross-cube spectral windows

```python
    ds_b = cat[1]
    mask_a = ds.muzarr.wavelength_mask_from_windows([(8340, 8350)])
    mask_b = ds_b.muzarr.remap_mask_from(ds, mask_a, method="nearest")
    oh_b = ds_b.muzarr.band_image(wavelength_mask=mask_b)
```

## 5. Prototyping with spectral thinning

```python
    proto = muzarr.open_cube(cat.paths[0], spectral_stride=4)
    # Manifest keeps every 4th plane only → cheaper FoV loops
```

## 6. Dense hand-off for sklearn / NMF (explicit)

```python
    # Intentional materialization — avoid casual `.values` in library code paths
    flux = ds.muzarr.to_numpy(variables=("flux",), apply_dq=True)
    # flux.shape == (nw, ny, nx); DQ!=0 → NaN

    # or both flux and variance:
    flux, var = ds.muzarr.to_numpy(
        variables=("flux", "variance"),
        dtype="float32",
        apply_dq=True,
    )
```

### What must stay chunked vs load

| Step | Stay lazy? | Notes |
|---|---|---|
| open / header peek | yes | ManifestStore only |
| mean_image / band_image | yes until `.values`/plot | reads selected λ chunks |
| sky_spectrum | yes until compute | per-λ spatial reduce |
| remap masks | yes | coords only |
| `to_numpy` / NMF | **no** | full selected variables in RAM |

DQ convention: `dq == 0` good; nonzero → NaN via `flux_masked` / `apply_dq=True`.

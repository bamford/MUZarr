"""Cross-cube spectral alignment helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike, NDArray


def wavelength_window_mask(
    wavelength: ArrayLike,
    windows: Sequence[tuple[float, float]],
) -> NDArray[np.bool_]:
    """Boolean mask selecting wavelengths that fall in any ``[lo, hi]`` window."""
    wave = np.asarray(wavelength, dtype=np.float64)
    mask = np.zeros(wave.shape, dtype=bool)
    for lo, hi in windows:
        left, right = (lo, hi) if lo <= hi else (hi, lo)
        mask |= (wave >= left) & (wave <= right)
    return mask


def remap_wavelength_mask(
    source_wavelength: ArrayLike,
    source_mask: ArrayLike,
    target_wavelength: ArrayLike,
    *,
    method: str = "nearest",
    max_distance: float | None = None,
) -> NDArray[np.bool_]:
    """Map a boolean spectral mask from one wavelength grid to another.

    Parameters
    ----------
    source_wavelength, target_wavelength:
        1D wavelength coordinates (same units).
    source_mask:
        Boolean mask on the source grid.
    method:
        ``"nearest"`` assigns each selected source sample to the nearest target
        sample. ``"interval"`` marks every target sample whose wavelength falls
        inside the span of contiguous True runs on the source grid.
    max_distance:
        Optional maximum ``|λ_source - λ_target|`` for ``"nearest"`` matches.
    """
    source = np.asarray(source_wavelength, dtype=np.float64)
    target = np.asarray(target_wavelength, dtype=np.float64)
    mask = np.asarray(source_mask, dtype=bool)
    if source.shape != mask.shape:
        raise ValueError("source_wavelength and source_mask must have the same shape")
    if source.ndim != 1 or target.ndim != 1:
        raise ValueError("wavelength arrays must be 1D")

    out = np.zeros(target.shape, dtype=bool)
    if not mask.any():
        return out

    if method == "nearest":
        selected = source[mask]
        # For each selected source λ, mark nearest target index.
        idx = np.searchsorted(target, selected)
        right = np.clip(idx, 0, target.size - 1)
        left = np.clip(idx - 1, 0, target.size - 1)
        choose_right = np.abs(target[right] - selected) < np.abs(target[left] - selected)
        nearest = np.where(choose_right, right, left)
        if max_distance is not None:
            keep = np.abs(target[nearest] - selected) <= max_distance
            nearest = nearest[keep]
        out[nearest] = True
        return out

    if method == "interval":
        # Contiguous True runs → inclusive wavelength windows on the target grid.
        padded = np.concatenate([[False], mask, [False]])
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        for start, stop in zip(edges[0::2], edges[1::2]):
            lo = source[start]
            hi = source[stop - 1]
            out |= wavelength_window_mask(target, [(lo, hi)])
        return out

    raise ValueError("method must be 'nearest' or 'interval'")


def remap_wavelength_windows(
    windows: Sequence[tuple[float, float]],
    target_wavelength: ArrayLike,
) -> NDArray[np.bool_]:
    """Boolean mask on ``target_wavelength`` for the given wavelength windows."""
    return wavelength_window_mask(target_wavelength, windows)


def as_wavelength_dataarray(wavelength: ArrayLike | xr.DataArray) -> xr.DataArray:
    """Normalize a wavelength-like object to a 1D DataArray."""
    if isinstance(wavelength, xr.DataArray):
        return wavelength
    values = np.asarray(wavelength)
    return xr.DataArray(values, dims=("wavelength",), name="wavelength")

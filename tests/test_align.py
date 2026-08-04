"""Tests for spectral remapping helpers."""

from __future__ import annotations

import numpy as np

from muzarr.align import remap_wavelength_mask, remap_wavelength_windows, wavelength_window_mask


def test_wavelength_window_mask() -> None:
    wave = np.arange(10.0)
    mask = wavelength_window_mask(wave, [(2.0, 4.0), (7.0, 8.5)])
    assert mask.tolist() == [False, False, True, True, True, False, False, True, True, False]


def test_remap_nearest() -> None:
    source = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    target = np.array([0.1, 1.1, 2.1, 3.1])
    mask = np.array([False, True, False, True, False])
    out = remap_wavelength_mask(source, mask, target, method="nearest")
    assert out.tolist() == [False, True, False, True]


def test_remap_interval() -> None:
    source = np.linspace(4750, 4800, 51)
    target = np.linspace(4750, 4800, 41)
    mask = (source >= 4760) & (source <= 4770)
    out = remap_wavelength_mask(source, mask, target, method="interval")
    assert out.any()
    assert out[np.argmin(np.abs(target - 4765))]


def test_remap_windows() -> None:
    target = np.arange(10.0)
    out = remap_wavelength_windows([(1.5, 3.5)], target)
    assert out.tolist() == [False, False, True, True, False, False, False, False, False, False]

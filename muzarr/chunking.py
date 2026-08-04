"""Chunk ManifestStores for MUSE datacubes.

Kerchunk's FITS parser records each image HDU as a single Zarr chunk spanning
the whole extension. That is a poor fit for IFS datacubes: common operations
(narrow-band images, spectral extraction) should read only a spectral subset.

FITS image data are stored uncompressed in C-order ``(z, y, x)``. Chunks of
shape ``(cz, ny, nx)`` are therefore contiguous byte ranges and can be
virtualized without copying. Spatial sub-chunks would not be single contiguous
ranges, so MUZarr chunks along wavelength only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from virtualizarr.manifests import ChunkManifest, ManifestArray, ManifestGroup, ManifestStore
from virtualizarr.manifests.utils import copy_and_replace_metadata

# Target payload size per spectral chunk when ``chunks="auto"``.
_AUTO_TARGET_BYTES = 8 * 1024 * 1024
_AUTO_MIN_WAVELENGTH = 16
_AUTO_MAX_WAVELENGTH = 256


def auto_wavelength_chunk_size(
    shape: tuple[int, ...],
    *,
    itemsize: int = 4,
    target_bytes: int = _AUTO_TARGET_BYTES,
) -> int:
    """Choose a spectral chunk length for a ``(z, y, x)`` cube.

    Aims for roughly ``target_bytes`` per chunk of full spatial planes, clamped
    to a practical range for MUSE-like cubes.
    """
    if len(shape) < 1:
        return 1
    nwave = int(shape[0])
    if nwave <= 1:
        return nwave

    if len(shape) >= 3:
        plane = int(shape[1]) * int(shape[2]) * int(itemsize)
    elif len(shape) == 2:
        plane = int(shape[1]) * int(itemsize)
    else:
        plane = int(itemsize)

    if plane <= 0:
        return nwave

    cz = max(1, int(target_bytes // plane))
    cz = min(_AUTO_MAX_WAVELENGTH, max(_AUTO_MIN_WAVELENGTH, cz))
    # Prefer multiple spectral chunks on long cubes even when planes are tiny.
    if nwave > 2 * _AUTO_MIN_WAVELENGTH:
        cz = min(cz, max(_AUTO_MIN_WAVELENGTH, nwave // 4))
    return min(nwave, cz)


def _plane_nbytes(array: ManifestArray) -> int:
    if array.ndim < 2:
        return int(np.dtype(array.dtype).itemsize)
    itemsize = int(np.dtype(array.dtype).itemsize)
    return int(np.prod(array.shape[1:], dtype=np.int64)) * itemsize


def _divisible_chunk_size(nwave: int, target: int) -> int:
    """Return a chunk size ``<= target`` that evenly divides ``nwave``.

    ManifestStore/Zarr decoding here expects every chunk payload to match the
    declared ``chunk_shape``, so a shorter final spectral chunk is avoided.
    """
    if target >= nwave:
        return nwave
    target = max(1, int(target))
    for size in range(target, 0, -1):
        if nwave % size == 0:
            return size
    return nwave


def rechunk_manifest_array(
    array: ManifestArray,
    *,
    wavelength_chunks: int,
) -> ManifestArray:
    """Split a single-chunk FITS ManifestArray into spectral chunks.

    Builds a new :class:`~virtualizarr.manifests.ChunkManifest` whose entries
    are contiguous byte ranges along axis 0.
    """
    if array.ndim == 0:
        return array

    nwave = int(array.shape[0])
    if wavelength_chunks <= 0:
        raise ValueError("wavelength_chunks must be positive")

    wavelength_chunks = _divisible_chunk_size(nwave, wavelength_chunks)
    if wavelength_chunks >= nwave:
        return array

    current = int(array.metadata.chunk_grid.chunk_shape[0])
    if current <= wavelength_chunks and current < nwave and nwave % current == 0:
        return array

    # Require a single source chunk so byte offsets are a trivial split.
    if len(array.manifest.dict()) != 1:
        parts = [
            array[start : start + wavelength_chunks, ...]
            for start in range(0, nwave, wavelength_chunks)
        ]
        return np.concatenate(parts, axis=0)

    entry = next(iter(array.manifest.dict().values()))
    path = entry["path"]
    base_offset = int(entry["offset"])
    total_length = int(entry["length"])
    plane = _plane_nbytes(array)
    expected = plane * nwave
    if total_length != expected:
        raise ValueError(
            f"Unexpected FITS payload length {total_length} for shape "
            f"{array.shape} (expected {expected})"
        )

    n_chunks = nwave // wavelength_chunks
    grid_shape = (n_chunks,) + (1,) * (array.ndim - 1)
    paths = np.empty(grid_shape, dtype=np.dtypes.StringDType())
    offsets = np.empty(grid_shape, dtype=np.uint64)
    lengths = np.empty(grid_shape, dtype=np.uint64)
    chunk_bytes = np.uint64(wavelength_chunks * plane)

    for index, start in enumerate(range(0, nwave, wavelength_chunks)):
        paths[index, ...] = path
        offsets[index, ...] = np.uint64(base_offset + start * plane)
        lengths[index, ...] = chunk_bytes

    manifest = ChunkManifest.from_arrays(
        paths=paths,
        offsets=offsets,
        lengths=lengths,
        validate_paths=False,
    )
    new_chunk_shape = [wavelength_chunks, *array.shape[1:]]
    metadata = copy_and_replace_metadata(
        array.metadata,
        new_chunks=new_chunk_shape,
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest)


def rechunk_manifest_store(
    store: ManifestStore,
    *,
    wavelength_chunks: int | None = None,
) -> ManifestStore:
    """Return a new ManifestStore with spectrally chunked arrays.

    Parameters
    ----------
    store:
        ManifestStore produced by VirtualiZarr's FITSParser.
    wavelength_chunks:
        Number of wavelength planes per chunk. ``None`` selects
        :func:`auto_wavelength_chunk_size` from the first 3D array.
    """
    arrays = dict(store._group.arrays)
    if not arrays:
        return store

    if wavelength_chunks is None:
        sample = next(iter(arrays.values()))
        wavelength_chunks = auto_wavelength_chunk_size(
            tuple(int(s) for s in sample.shape),
            itemsize=max(1, int(np.dtype(sample.dtype).itemsize)),
        )

    # Snap to a divisor of the spectral length so every chunk has equal shape.
    sample = next(iter(arrays.values()))
    wavelength_chunks = _divisible_chunk_size(int(sample.shape[0]), wavelength_chunks)

    chunked = {
        name: rechunk_manifest_array(array, wavelength_chunks=wavelength_chunks)
        for name, array in arrays.items()
    }
    attributes = dict(store._group.metadata.attributes)
    group = ManifestGroup(arrays=chunked, attributes=attributes)
    return ManifestStore(group=group, registry=store._registry)


def stride_manifest_array(
    array: ManifestArray,
    *,
    spectral_stride: int,
) -> ManifestArray:
    """Keep every ``spectral_stride``-th plane as its own virtual chunk.

    Each retained plane is a contiguous FITS byte range, so subsequent lazy
    reads touch only those planes (unlike client-side ``isel`` after a fat
    spectral chunk load).
    """
    if spectral_stride <= 1:
        return array
    if array.ndim == 0:
        return array

    nwave = int(array.shape[0])
    indices = list(range(0, nwave, spectral_stride))
    if not indices:
        return array
    if len(indices) == nwave and int(array.metadata.chunk_grid.chunk_shape[0]) == 1:
        return array

    # Prefer splitting from a single source chunk (original FITS extension).
    if len(array.manifest.dict()) == 1:
        entry = next(iter(array.manifest.dict().values()))
        path = entry["path"]
        base_offset = int(entry["offset"])
        plane = _plane_nbytes(array)
        n_keep = len(indices)
        grid_shape = (n_keep,) + (1,) * (array.ndim - 1)
        paths = np.empty(grid_shape, dtype=np.dtypes.StringDType())
        offsets = np.empty(grid_shape, dtype=np.uint64)
        lengths = np.empty(grid_shape, dtype=np.uint64)
        plane_bytes = np.uint64(plane)
        for out_i, src_i in enumerate(indices):
            paths[out_i, ...] = path
            offsets[out_i, ...] = np.uint64(base_offset + src_i * plane)
            lengths[out_i, ...] = plane_bytes
        manifest = ChunkManifest.from_arrays(
            paths=paths,
            offsets=offsets,
            lengths=lengths,
            validate_paths=False,
        )
        new_shape = [n_keep, *array.shape[1:]]
        metadata = copy_and_replace_metadata(
            array.metadata,
            new_shape=new_shape,
            new_chunks=[1, *array.shape[1:]],
        )
        return ManifestArray(metadata=metadata, chunkmanifest=manifest)

    # Already multi-chunk: concatenate single-plane ManifestArray views.
    parts = [array[i : i + 1, ...] for i in indices]
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=0)


def stride_manifest_store(
    store: ManifestStore,
    *,
    spectral_stride: int,
) -> ManifestStore:
    """Apply :func:`stride_manifest_array` to every array in ``store``."""
    if spectral_stride <= 1:
        return store
    arrays = {
        name: stride_manifest_array(array, spectral_stride=spectral_stride)
        for name, array in store._group.arrays.items()
    }
    attributes = dict(store._group.metadata.attributes)
    group = ManifestGroup(arrays=arrays, attributes=attributes)
    return ManifestStore(group=group, registry=store._registry)


def resolve_wavelength_chunks(
    chunks: Any,
    *,
    shape: tuple[int, int, int],
    itemsize: int = 4,
) -> int | None:
    """Interpret the user ``chunks`` argument as a spectral chunk length.

    Returns
    -------
    int | None
        Spectral chunk size to apply to the ManifestStore, or ``None`` if the
        kerchunk single-chunk layout should be left unchanged.
    """
    if chunks is None:
        return None
    if chunks == "auto":
        return auto_wavelength_chunk_size(shape, itemsize=itemsize)
    if isinstance(chunks, int):
        return int(chunks)
    if isinstance(chunks, dict):
        for key in ("wavelength", "z", 0):
            if key in chunks:
                return int(chunks[key])
        # Explicit spatial-only dict: do not alter virtual chunking.
        return None
    raise TypeError(
        "chunks must be 'auto', None, an int spectral size, "
        "or a dict with a 'wavelength' (or 'z') entry"
    )

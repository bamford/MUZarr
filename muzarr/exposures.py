"""Multi-exposure discovery and lightweight catalog helpers."""

from __future__ import annotations

import glob
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from astropy.io import fits

from muzarr.open import ChunksArg, open_cube

# Cheap header peek keywords commonly used for MUSE exposure catalogs.
DEFAULT_PEEK_KEYS = (
    "OBJECT",
    "EXPTIME",
    "AIRMASS",
    "SEEING",
    "DATE-OBS",
    "MJD-OBS",
    "RA",
    "DEC",
    "INSTRUME",
    "TELESCOP",
    "OBSERVER",
    "ORIGIN",
    "PIPEFILE",
    "HIERARCH ESO TEL AIRM START",
    "HIERARCH ESO TEL AMBI FWHM START",
    "HIERARCH ESO INS DROT POSANG",
)


def discover_cubes(
    paths_or_glob: str | Path | Sequence[str | Path],
    *,
    pattern: str = "*DATACUBE*.fits",
) -> list[Path]:
    """Resolve a list of cube paths from explicit paths and/or glob patterns.

    If a directory is given, ``pattern`` is applied inside it. String globs are
    expanded with :func:`glob.glob`.
    """
    if isinstance(paths_or_glob, (str, Path)):
        items: list[str | Path] = [paths_or_glob]
    else:
        items = list(paths_or_glob)

    found: list[Path] = []
    for item in items:
        path = Path(item).expanduser()
        if any(ch in str(item) for ch in "*?[]"):
            found.extend(Path(p).resolve() for p in sorted(glob.glob(str(item))))
            continue
        path = path.resolve()
        if path.is_dir():
            found.extend(sorted(path.glob(pattern)))
            continue
        if path.is_file():
            found.append(path)
            continue
        raise FileNotFoundError(path)

    # Stable unique list
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def peek_header(
    path: str | Path,
    keys: Iterable[str] = DEFAULT_PEEK_KEYS,
) -> dict[str, Any]:
    """Read selected primary-header keywords without opening array data.

    Also includes ``filename`` and basic DATA-extension shape cards when present
    (``NAXIS1/2/3``), still without touching pixel payloads.
    """
    path = Path(path).expanduser().resolve()
    key_set = set(keys)
    with fits.open(path, memmap=True) as hdul:
        primary = hdul[0].header
        out = {"filename": str(path)}
        for key in keys:
            if key in primary:
                out[key] = primary[key]
        # Common truncated aliases for long HIERARCH cards.
        if "AIRMASS" not in out and "HIERARCH ESO TEL AIRM START" in primary:
            out["AIRMASS"] = primary["HIERARCH ESO TEL AIRM START"]
        if "SEEING" not in out and "HIERARCH ESO TEL AMBI FWHM START" in primary:
            out["SEEING"] = primary["HIERARCH ESO TEL AMBI FWHM START"]

        data_hdu = None
        for hdu in hdul:
            if getattr(hdu, "name", "").upper() == "DATA":
                data_hdu = hdu
                break
        if data_hdu is None:
            for hdu in hdul:
                if getattr(hdu, "is_image", False) and hdu.header.get("NAXIS", 0) == 3:
                    data_hdu = hdu
                    break
        if data_hdu is not None:
            for axis in (1, 2, 3):
                card = f"NAXIS{axis}"
                if card in data_hdu.header:
                    out[card] = int(data_hdu.header[card])
            if "OBJECT" in key_set and "OBJECT" not in out and "OBJECT" in data_hdu.header:
                out["OBJECT"] = data_hdu.header["OBJECT"]
    return out


class ExposureCatalog:
    """Lazy multi-exposure catalog over MUSE DATACUBE FITS files.

    Opens cubes one-at-a-time with a shared chunk / stride policy. Header peeks
    never touch array payloads.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        chunks: ChunksArg = "auto",
        spectral_stride: int = 1,
        apply_dq: bool = False,
        open_kwargs: Mapping[str, Any] | None = None,
    ):
        self.paths = [Path(p).expanduser().resolve() for p in paths]
        if not self.paths:
            raise ValueError("No exposure paths provided")
        self.chunks = chunks
        self.spectral_stride = spectral_stride
        self.apply_dq = apply_dq
        self.open_kwargs = dict(open_kwargs or {})
        self._open: dict[Path, Any] = {}

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[Any]:
        for path in self.paths:
            yield self.open(path)

    def __enter__(self) -> "ExposureCatalog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __getitem__(self, index: int) -> Any:
        return self.open(self.paths[index])

    def peek(self, index: int | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        """Return cheap header summaries for one or all exposures."""
        if index is None:
            return [peek_header(path) for path in self.paths]
        return peek_header(self.paths[index])

    def summary(self) -> list[dict[str, Any]]:
        """Alias for :meth:`peek` over all exposures."""
        result = self.peek()
        assert isinstance(result, list)
        return result

    def open(self, path_or_index: str | Path | int):
        """Open one exposure as a MUZarr Dataset (cached while catalog is open)."""
        if isinstance(path_or_index, int):
            path = self.paths[path_or_index]
        else:
            path = Path(path_or_index).expanduser().resolve()
            if path not in self.paths:
                raise KeyError(path)

        if path in self._open:
            return self._open[path]

        kwargs = {
            "chunks": self.chunks,
            "spectral_stride": self.spectral_stride,
            "apply_dq": self.apply_dq,
            **self.open_kwargs,
        }
        ds = open_cube(path, **kwargs)
        self._open[path] = ds
        return ds

    def close(self) -> None:
        """Release cached Datasets (closes underlying Zarr/Manifest stores)."""
        for ds in self._open.values():
            close = getattr(ds, "close", None)
            if callable(close):
                close()
        self._open.clear()


def open_exposures(
    paths_or_glob: str | Path | Sequence[str | Path],
    *,
    pattern: str = "*DATACUBE*.fits",
    chunks: ChunksArg = "auto",
    spectral_stride: int = 1,
    apply_dq: bool = False,
    **open_kwargs: Any,
) -> ExposureCatalog:
    """Discover and wrap MUSE datacubes as a lazy :class:`ExposureCatalog`.

    Examples
    --------
    >>> with muzarr.open_exposures("/data/raw") as cat:
    ...     print(cat.summary())
    ...     ds0 = cat[0]
    ...     white = ds0.muzarr.mean_image()
    """
    paths = discover_cubes(paths_or_glob, pattern=pattern)
    if not paths:
        raise FileNotFoundError(
            f"No cubes matching {pattern!r} under {paths_or_glob!r}"
        )
    return ExposureCatalog(
        paths,
        chunks=chunks,
        spectral_stride=spectral_stride,
        apply_dq=apply_dq,
        open_kwargs=open_kwargs,
    )

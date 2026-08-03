"""FITS header utilities for MUSE datacubes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from astropy.io import fits


# Keywords that are structural / not useful as Dataset metadata.
_SKIP_PRIMARY_KEYS = {
    "SIMPLE",
    "BITPIX",
    "NAXIS",
    "EXTEND",
    "CHECKSUM",
    "DATASUM",
}

_SKIP_EXTENSION_KEYS = {
    "XTENSION",
    "BITPIX",
    "NAXIS",
    "NAXIS1",
    "NAXIS2",
    "NAXIS3",
    "PCOUNT",
    "GCOUNT",
    "EXTNAME",
    "CHECKSUM",
    "DATASUM",
}


def header_to_dict(header: fits.Header, *, skip: set[str] | None = None) -> dict[str, Any]:
    """Convert a FITS header to a JSON-serializable dict.

    Multi-valued ``COMMENT`` / ``HISTORY`` cards are collected into lists.
    """
    skip = skip or set()
    out: dict[str, Any] = {}
    comments: list[str] = []
    history: list[str] = []

    for card in header.cards:
        key = card.keyword
        if not key or key in skip:
            continue
        if key == "COMMENT":
            comments.append(str(card.value))
            continue
        if key == "HISTORY":
            history.append(str(card.value))
            continue
        value = card.value
        if isinstance(value, fits.Undefined):
            continue
        out[key] = value

    if comments:
        out["COMMENT"] = comments
    if history:
        out["HISTORY"] = history
    return out


def dict_to_header(attrs: Mapping[str, Any]) -> fits.Header:
    """Rebuild an :class:`~astropy.io.fits.Header` from a mapping of attrs."""
    header = fits.Header()
    for key, value in attrs.items():
        if key.startswith("_"):
            continue
        if key in {"COMMENT", "HISTORY"} and isinstance(value, (list, tuple)):
            for item in value:
                header.append((key, str(item)), end=True)
            continue
        try:
            header[key] = value
        except (ValueError, TypeError):
            header[key] = str(value)
    return header


def primary_attrs_from_header(header: fits.Header) -> dict[str, Any]:
    """Dataset-level attributes from a primary FITS header."""
    return header_to_dict(header, skip=_SKIP_PRIMARY_KEYS)


def extension_attrs_from_header(header: fits.Header) -> dict[str, Any]:
    """Variable-level attributes from a FITS image extension header."""
    return header_to_dict(header, skip=_SKIP_EXTENSION_KEYS)


def merge_headers(*headers: fits.Header | None) -> fits.Header:
    """Merge headers left-to-right; later headers override earlier ones."""
    merged = fits.Header()
    for header in headers:
        if header is None:
            continue
        for card in header.cards:
            if not card.keyword:
                continue
            if card.keyword in {"COMMENT", "HISTORY"}:
                merged.append((card.keyword, card.value), end=True)
            else:
                merged[card.keyword] = card.value
    return merged

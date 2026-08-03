"""Helpers for building ObjectStore registries used by VirtualiZarr."""

from __future__ import annotations

from pathlib import Path

from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore


def local_file_url(path: str | Path) -> str:
    """Return a ``file://`` URL for a local filesystem path."""
    return Path(path).expanduser().resolve().as_uri()


def local_registry(path: str | Path | None = None) -> ObjectStoreRegistry:
    """Create an :class:`ObjectStoreRegistry` that can resolve local files.

    A root ``LocalStore`` is registered under ``file:///`` so any absolute
    local path can be opened without callers managing store prefixes.
    """
    store = LocalStore(prefix="/")
    return ObjectStoreRegistry({"file:///": store})

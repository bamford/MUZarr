"""MUSE data-quality masking helpers.

MUSE pipeline cubes typically encode bad samples as non-zero DQ flags (and often
also as NaNs in DATA). MUZarr treats ``dq == 0`` as good and any non-zero DQ as
bad, matching the usual Euro3D / MUSE DRS convention used by Achlys-style
workflows.
"""

from __future__ import annotations

import xarray as xr

GOOD_DQ_VALUE = 0


def apply_dq_mask(
    flux: xr.DataArray,
    dq: xr.DataArray | None,
    *,
    good_value: int = GOOD_DQ_VALUE,
) -> xr.DataArray:
    """Return ``flux`` with samples where ``dq != good_value`` set to NaN.

    If ``dq`` is None, ``flux`` is returned unchanged (still lazy if it was).
    """
    if dq is None:
        return flux
    masked = flux.where(dq == good_value)
    masked.attrs = dict(flux.attrs)
    masked.attrs["dq_masked"] = True
    masked.attrs["dq_good_value"] = int(good_value)
    return masked

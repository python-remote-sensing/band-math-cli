"""Cloud and quality masking helpers.

Two mask sources are supported alongside per-band nodata:

* the Sentinel-2 L2A Scene Classification Layer (SCL), a categorical band where
  each pixel is labelled cloud, shadow, snow, water, vegetation and so on;
* an arbitrary boolean mask raster, where non-zero means "keep".
"""

from __future__ import annotations

import numpy as np

__all__ = ["DEFAULT_SCL_DROP", "SCL_CLASSES", "parse_scl_classes", "scl_valid_mask"]

#: Sentinel-2 L2A Scene Classification Layer class values and their names.
SCL_CLASSES: dict[int, str] = {
    0: "no_data",
    1: "saturated_or_defective",
    2: "cast_shadows",
    3: "cloud_shadows",
    4: "vegetation",
    5: "not_vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud_medium_probability",
    9: "cloud_high_probability",
    10: "thin_cirrus",
    11: "snow_or_ice",
}

_NAME_TO_VALUE: dict[str, int] = {name: value for value, name in SCL_CLASSES.items()}

#: Classes dropped by default: no-data, defective, both shadow classes, medium
#: and high probability cloud, thin cirrus and snow/ice.
DEFAULT_SCL_DROP: frozenset[int] = frozenset({0, 1, 2, 3, 8, 9, 10, 11})


class MaskError(ValueError):
    """Raised when a mask option cannot be interpreted."""


def parse_scl_classes(text: str) -> frozenset[int]:
    """Parse a comma-separated list of SCL class numbers or names.

    ``"3,8,9"`` and ``"cloud_shadows,cloud_medium_probability"`` are both valid.

    Raises:
        MaskError: If a token is neither a known class number nor a class name.
    """
    values: set[int] = set()
    for raw in text.split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if token.isdigit():
            value = int(token)
            if value not in SCL_CLASSES:
                raise MaskError(f"unknown SCL class {value}; valid values are 0-{max(SCL_CLASSES)}")
            values.add(value)
        elif token in _NAME_TO_VALUE:
            values.add(_NAME_TO_VALUE[token])
        else:
            names = ", ".join(sorted(_NAME_TO_VALUE))
            raise MaskError(f"unknown SCL class {raw.strip()!r}; valid names are: {names}")
    if not values:
        raise MaskError("no SCL classes given")
    return frozenset(values)


def scl_valid_mask(scl: np.ndarray, drop: frozenset[int]) -> np.ndarray:
    """Return a boolean array that is ``True`` where the SCL pixel is kept."""
    keep = np.ones(scl.shape, dtype=bool)
    for value in sorted(drop):
        keep &= scl != value
    return keep

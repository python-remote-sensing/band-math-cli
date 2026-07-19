"""band_math -- safe spectral index band math over raster bands.

Typical library use::

    from band_math import compute_index, INDEX_REGISTRY

    result = compute_index(
        {"red": "B04.tif", "nir": "B08.tif"},
        "ndvi.tif",
        index="ndvi",
        scale=0.0001,
        offset=-0.1,
    )
    print(result.stats.mean)
"""

from __future__ import annotations

from .bands import BandBindingError, BandSpec, BandStack, GridMismatchError, parse_band_spec
from .compute import (
    BandMathError,
    IndexResult,
    Stats,
    compute_array,
    compute_index,
    iter_windows,
)
from .expr import ExpressionError, expression_variables, parse_expression, safe_eval
from .indices import INDEX_REGISTRY, SpectralIndex, get_index
from .masking import DEFAULT_SCL_DROP, SCL_CLASSES, MaskError, parse_scl_classes, scl_valid_mask

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SCL_DROP",
    "INDEX_REGISTRY",
    "SCL_CLASSES",
    "BandBindingError",
    "BandMathError",
    "BandSpec",
    "BandStack",
    "ExpressionError",
    "GridMismatchError",
    "IndexResult",
    "MaskError",
    "SpectralIndex",
    "Stats",
    "__version__",
    "compute_array",
    "compute_index",
    "expression_variables",
    "get_index",
    "iter_windows",
    "parse_band_spec",
    "parse_expression",
    "parse_scl_classes",
    "safe_eval",
    "scl_valid_mask",
]

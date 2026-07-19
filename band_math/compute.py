"""Windowed spectral index computation and Cloud Optimized GeoTIFF output."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from .bands import BandBindingError, BandSpec, BandStack, parse_band_spec
from .expr import ExpressionError, evaluate, expression_variables, parse_expression
from .indices import SpectralIndex, get_index
from .masking import DEFAULT_SCL_DROP, scl_valid_mask

__all__ = [
    "DTYPE_DEFAULTS",
    "BandMathError",
    "IndexResult",
    "Stats",
    "compute_array",
    "compute_index",
    "iter_windows",
]

#: Output dtypes with their default nodata value and default storage scale.
DTYPE_DEFAULTS: dict[str, tuple[float, float]] = {
    "float32": (float("nan"), 1.0),
    "float64": (float("nan"), 1.0),
    "int16": (-32768.0, 10000.0),
    "int32": (-2147483648.0, 10000.0),
}

_PREDICTORS = {"deflate": True, "zstd": True, "lzw": True}


class BandMathError(RuntimeError):
    """Raised when a computation cannot be carried out as requested."""


@dataclass(frozen=True)
class Stats:
    """Summary statistics over the valid pixels of the output."""

    valid_pixels: int
    total_pixels: int
    min: float | None
    max: float | None
    mean: float | None
    std: float | None

    @property
    def valid_fraction(self) -> float:
        """Fraction of the raster that carries a real value."""
        return self.valid_pixels / self.total_pixels if self.total_pixels else 0.0


@dataclass(frozen=True)
class IndexResult:
    """What :func:`compute_index` produced."""

    path: str
    expression: str
    index: str | None
    bands: dict[str, str]
    width: int
    height: int
    crs: str | None
    dtype: str
    nodata: float | None
    scale: float
    offset: float
    compress: str
    blocksize: int
    overviews: list[int] = field(default_factory=list)
    stats: Stats | None = None

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable view of the result."""
        payload = asdict(self)
        if self.stats is not None:
            payload["stats"] = {**asdict(self.stats), "valid_fraction": self.stats.valid_fraction}
        if self.nodata is not None and math.isnan(self.nodata):
            payload["nodata"] = "nan"
        return payload


def iter_windows(width: int, height: int, chunk: int) -> Iterator[Window]:
    """Yield ``chunk`` x ``chunk`` windows tiling a ``width`` x ``height`` raster."""
    chunk = max(1, chunk)
    for row in range(0, height, chunk):
        rows = min(chunk, height - row)
        for col in range(0, width, chunk):
            cols = min(chunk, width - col)
            yield Window(col_off=col, row_off=row, width=cols, height=rows)


def compute_array(
    expression: str,
    bands: Mapping[str, np.ndarray],
    valid: Mapping[str, np.ndarray] | None = None,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an expression over in-memory arrays.

    Args:
        expression: Band-math expression, e.g. ``"(nir - red) / (nir + red)"``.
        bands: Mapping of band name to a 2-D numpy array.
        valid: Optional per-band boolean arrays; ``False`` marks nodata.
        scale: Multiplied into every band before evaluation.
        offset: Added to every band after scaling.

    Returns:
        ``(values, valid)`` as float64 and bool arrays.  Pixels that are
        invalid in any input, or where the expression produced a non-finite
        result (division by zero, ``sqrt`` of a negative number), are ``False``
        in the returned mask and ``nan`` in ``values``.
    """
    tree = parse_expression(expression)
    required = expression_variables(tree)
    missing = required - set(bands)
    if missing:
        raise ExpressionError(
            f"expression needs band(s) {', '.join(sorted(missing))} which were not provided"
        )

    scaled: dict[str, np.ndarray] = {}
    shape: tuple[int, ...] | None = None
    combined: np.ndarray | None = None
    for name in sorted(required):
        array = np.asarray(bands[name], dtype="float64")
        if shape is None:
            shape = array.shape
            combined = np.ones(shape, dtype=bool)
        elif array.shape != shape:
            raise BandMathError(f"band {name!r} has shape {array.shape}, expected {shape}")
        scaled[name] = array * scale + offset
        assert combined is not None
        if valid is not None and name in valid:
            combined &= np.asarray(valid[name], dtype=bool)

    assert combined is not None and shape is not None
    with np.errstate(all="ignore"):
        result = np.asarray(evaluate(tree, scaled), dtype="float64")
        if result.shape != shape:
            result = np.broadcast_to(result, shape).astype("float64")
        combined = combined & np.isfinite(result)
        values = np.where(combined, result, np.nan)
    return values, combined


def compute_index(
    bands: Sequence[str] | Sequence[BandSpec] | Mapping[str, str],
    output: str,
    *,
    index: str | None = None,
    expression: str | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
    scl: str | None = None,
    scl_drop: frozenset[int] = DEFAULT_SCL_DROP,
    mask: str | None = None,
    dtype: str = "float32",
    nodata: float | None = None,
    out_scale: float | None = None,
    clip_range: bool = False,
    drop_out_of_range: bool = False,
    compress: str = "deflate",
    blocksize: int = 512,
    chunk: int | None = None,
    overwrite: bool = False,
) -> IndexResult:
    """Compute a spectral index and write it as a Cloud Optimized GeoTIFF.

    Exactly one of ``index`` (a name from :data:`band_math.INDEX_REGISTRY`) or
    ``expression`` (a custom band-math expression) must be given.

    Args:
        bands: Band bindings -- ``["red=B04.tif", "nir=B08.tif:1"]``, a mapping
            of name to path, or :class:`~band_math.bands.BandSpec` objects.
        output: Destination COG path.
        index: Built-in index name.
        expression: Custom expression, evaluated by the safe evaluator.
        scale: Reflectance scale applied to every input band (Sentinel-2 L2A
            DN to reflectance is ``1/10000``).
        offset: Reflectance offset applied after ``scale`` (``-0.1`` for
            Sentinel-2 processing baseline 04.00 and later).
        scl: Optional path to a Sentinel-2 Scene Classification band.
        scl_drop: SCL class values to mask out.
        mask: Optional boolean mask raster; non-zero means keep.
        dtype: Output dtype, one of :data:`DTYPE_DEFAULTS`.
        nodata: Output nodata value; defaults per dtype.
        out_scale: Storage scale for integer dtypes (stored = value * out_scale).
        clip_range: Clamp results into the index's valid range.
        drop_out_of_range: Mark results outside the valid range as nodata.
        compress: COG compression (``deflate``, ``zstd``, ``lzw``, ``none``).
        blocksize: COG internal tile size.
        chunk: Processing window size; defaults to ``max(blocksize, 512)``.
        overwrite: Allow replacing an existing ``output``.

    Returns:
        An :class:`IndexResult` describing the file that was written.
    """
    definition, expression_text = _resolve_expression(index, expression)
    dtype = dtype.lower()
    if dtype not in DTYPE_DEFAULTS:
        raise BandMathError(
            f"unsupported dtype {dtype!r}; choose one of {', '.join(DTYPE_DEFAULTS)}"
        )
    if clip_range and drop_out_of_range:
        raise BandMathError("clip_range and drop_out_of_range are mutually exclusive")
    if (clip_range or drop_out_of_range) and definition is None:
        raise BandMathError(
            "a valid range is only known for built-in indices; "
            "range clipping cannot be applied to a custom --expr"
        )
    if os.path.exists(output) and not overwrite:
        raise BandMathError(f"{output} already exists; pass overwrite=True to replace it")

    default_nodata, default_scale = DTYPE_DEFAULTS[dtype]
    if nodata is None:
        nodata = default_nodata
    if out_scale is None:
        out_scale = default_scale
    if out_scale == 0:
        raise BandMathError("out_scale must be non-zero")
    is_integer = dtype.startswith(("int", "uint"))
    if is_integer and (nodata is None or math.isnan(nodata)):
        raise BandMathError(f"dtype {dtype} needs a finite nodata value")

    specs = _coerce_specs(bands)
    required = expression_variables(expression_text)
    bound = {spec.name for spec in specs}
    missing = required - bound
    if missing:
        raise BandMathError(
            f"expression needs band(s) {', '.join(sorted(missing))}; "
            f"bound band(s): {', '.join(sorted(bound)) or '<none>'}. "
            "Add --band <name>=<path>."
        )
    specs = [spec for spec in specs if spec.name in required]

    chunk = chunk or max(blocksize, 512)
    accumulator = _StatsAccumulator()
    tmpdir = tempfile.mkdtemp(prefix=".band-math-", dir=os.path.dirname(os.path.abspath(output)))
    tmp_path = os.path.join(tmpdir, "index.tif")

    try:
        with BandStack(specs) as stack:
            width, height = stack.width, stack.height
            profile = _output_profile(stack, dtype, nodata, blocksize, compress)
            with (
                _open_aux(scl, stack, "SCL") as scl_ds,
                _open_aux(mask, stack, "mask") as mask_ds,
                rasterio.open(tmp_path, "w", **profile) as dst,
            ):
                for window in iter_windows(width, height, chunk):
                    arrays: dict[str, np.ndarray] = {}
                    valids: dict[str, np.ndarray] = {}
                    for name in sorted(required):
                        arrays[name], valids[name] = stack.read(name, window)

                    values, valid = compute_array(
                        expression_text, arrays, valids, scale=scale, offset=offset
                    )

                    if scl_ds is not None:
                        valid &= scl_valid_mask(scl_ds.read(1, window=window), scl_drop)
                    if mask_ds is not None:
                        valid &= mask_ds.read(1, window=window) != 0

                    if definition is not None:
                        low, high = definition.valid_range
                        if clip_range:
                            values = np.clip(values, low, high)
                        elif drop_out_of_range:
                            with np.errstate(invalid="ignore"):
                                valid &= (values >= low) & (values <= high)

                    values = np.where(valid, values, np.nan)
                    accumulator.update(values[valid])
                    dst.write(
                        _encode(values, valid, dtype, nodata, out_scale, is_integer),
                        1,
                        window=window,
                    )

                dst.update_tags(
                    BAND_MATH_EXPRESSION=expression_text,
                    BAND_MATH_INDEX=definition.name if definition else "custom",
                )
                dst.set_band_description(1, definition.name if definition else "index")
                if is_integer:
                    dst.scales = (1.0 / out_scale,)

        _write_cog(tmp_path, output, compress, blocksize, dtype)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    with rasterio.open(output) as final:
        overviews = list(final.overviews(1))
        crs = str(final.crs) if final.crs else None

    return IndexResult(
        path=output,
        expression=expression_text,
        index=definition.name if definition else None,
        bands={spec.name: f"{spec.path}:{spec.band}" for spec in specs},
        width=width,
        height=height,
        crs=crs,
        dtype=dtype,
        nodata=nodata,
        scale=scale,
        offset=offset,
        compress=compress,
        blocksize=blocksize,
        overviews=overviews,
        stats=accumulator.result(width * height),
    )


def _resolve_expression(
    index: str | None, expression: str | None
) -> tuple[SpectralIndex | None, str]:
    if bool(index) == bool(expression):
        raise BandMathError("provide exactly one of index=... or expression=...")
    if index:
        try:
            definition = get_index(index)
        except KeyError as exc:
            raise BandMathError(str(exc).strip("'")) from None
        return definition, definition.expression
    assert expression is not None
    parse_expression(expression)
    return None, expression


def _coerce_specs(
    bands: Sequence[str] | Sequence[BandSpec] | Mapping[str, str],
) -> list[BandSpec]:
    if isinstance(bands, Mapping):
        return [parse_band_spec(f"{name}={path}") for name, path in bands.items()]
    specs: list[BandSpec] = []
    for item in bands:
        specs.append(item if isinstance(item, BandSpec) else parse_band_spec(item))
    if not specs:
        raise BandBindingError("no bands were bound; pass at least one name=path binding")
    return specs


def _output_profile(
    stack: BandStack, dtype: str, nodata: float | None, blocksize: int, compress: str
) -> dict[str, Any]:
    reference = stack.reference
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "width": stack.width,
        "height": stack.height,
        "count": 1,
        "dtype": dtype,
        "crs": reference.crs,
        "transform": reference.transform,
        "tiled": True,
        "blockxsize": blocksize,
        "blockysize": blocksize,
        "compress": compress,
    }
    if compress.lower() == "none":
        profile.pop("compress")
    if nodata is not None:
        profile["nodata"] = nodata
    return profile


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _open_aux(path: str | None, stack: BandStack, label: str) -> Any:
    if path is None:
        return _NullContext()
    try:
        dataset = rasterio.open(path)
    except RasterioIOError as exc:
        raise BandMathError(f"cannot open {label} raster {path}: {exc}") from None
    try:
        stack.check_aligned(dataset, label)
    except Exception:
        dataset.close()
        raise
    return dataset


def _encode(
    values: np.ndarray,
    valid: np.ndarray,
    dtype: str,
    nodata: float | None,
    out_scale: float,
    is_integer: bool,
) -> np.ndarray:
    """Convert float results to the output dtype, substituting nodata."""
    fill = 0.0 if nodata is None else nodata
    if is_integer:
        info = np.iinfo(dtype)
        with np.errstate(invalid="ignore"):
            stored = np.rint(np.where(valid, values * out_scale, fill))
        stored = np.clip(stored, info.min, info.max)
        stored = np.where(valid, stored, fill)
        return stored.astype(dtype)
    return np.where(valid, values, fill).astype(dtype)


def _write_cog(src_path: str, dst_path: str, compress: str, blocksize: int, dtype: str) -> None:
    """Copy a tiled GeoTIFF to a COG, letting GDAL build the overviews."""
    options: dict[str, Any] = {
        "driver": "COG",
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": "AVERAGE",
        "NUM_THREADS": "ALL_CPUS",
    }
    compress = compress.lower()
    options["COMPRESS"] = "NONE" if compress == "none" else compress.upper()
    if _PREDICTORS.get(compress):
        options["PREDICTOR"] = "YES" if dtype.startswith("float") else "STANDARD"
    if os.path.exists(dst_path):
        os.remove(dst_path)
    rasterio.shutil.copy(src_path, dst_path, **options)


class _StatsAccumulator:
    """Streaming min/max/mean/std over successive blocks of valid pixels."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def update(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        self.count += int(values.size)
        self.total += float(values.sum())
        self.total_sq += float(np.square(values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def result(self, total_pixels: int) -> Stats:
        if self.count == 0:
            return Stats(0, total_pixels, None, None, None, None)
        mean = self.total / self.count
        variance = max(self.total_sq / self.count - mean * mean, 0.0)
        return Stats(
            valid_pixels=self.count,
            total_pixels=total_pixels,
            min=self.minimum,
            max=self.maximum,
            mean=mean,
            std=math.sqrt(variance),
        )

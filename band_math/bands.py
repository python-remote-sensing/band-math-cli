"""Band binding: mapping expression variable names onto raster inputs.

A band can be bound either to a whole file (``red=B04.tif``, which uses band 1)
or to a specific band of a multi-band stack (``red=stack.tif:3``).  All inputs
are validated to share the same CRS, affine transform and pixel dimensions
before any arithmetic happens, because silently broadcasting mismatched grids
is how you end up with a plausible-looking but geographically wrong index.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import TracebackType

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

__all__ = [
    "BandBindingError",
    "BandSpec",
    "BandStack",
    "GridMismatchError",
    "parse_band_spec",
]


class GridMismatchError(ValueError):
    """Raised when input rasters do not share a common grid."""


class BandBindingError(ValueError):
    """Raised when a ``name=path[:band]`` binding is malformed or unreadable."""


@dataclass(frozen=True)
class BandSpec:
    """A single ``name=path[:band]`` binding."""

    name: str
    path: str
    band: int = 1

    def __str__(self) -> str:
        return f"{self.name}={self.path}:{self.band}"


def parse_band_spec(spec: str) -> BandSpec:
    """Parse a ``name=path`` or ``name=path:band`` binding.

    The band suffix is only recognised when the text after the final colon is
    a positive integer, so paths that legitimately contain a colon (such as
    ``/vsicurl/https://host/x.tif``) still parse correctly.

    Raises:
        BandBindingError: If the binding is malformed.
    """
    if "=" not in spec:
        raise BandBindingError(f"invalid band binding {spec!r}; expected name=path[:band]")
    name, _, target = spec.partition("=")
    name = name.strip()
    target = target.strip()
    if not name.isidentifier():
        raise BandBindingError(
            f"invalid band name {name!r}; must be a valid identifier such as 'nir'"
        )
    if not target:
        raise BandBindingError(f"band {name!r} has no path")

    band = 1
    head, sep, tail = target.rpartition(":")
    if sep and tail.isdigit() and head:
        band = int(tail)
        target = head
        if band < 1:
            raise BandBindingError(f"band index for {name!r} must be >= 1, got {band}")
    return BandSpec(name=name, path=target, band=band)


class BandStack:
    """Opens the rasters behind a set of :class:`BandSpec` bindings.

    Datasets are opened once per distinct path and shared between bindings, so
    ``--band red=stack.tif:3 --band nir=stack.tif:4`` costs a single handle.
    Use as a context manager.
    """

    def __init__(self, specs: list[BandSpec]) -> None:
        if not specs:
            raise BandBindingError("no bands were bound; pass at least one --band name=path")
        self.specs = specs
        self._datasets: dict[str, rasterio.DatasetReader] = {}
        self._by_name: dict[str, tuple[rasterio.DatasetReader, int]] = {}
        self._open()

    def _open(self) -> None:
        seen: dict[str, BandSpec] = {}
        for spec in self.specs:
            if spec.name in seen:
                self.close()
                raise BandBindingError(f"band {spec.name!r} is bound more than once")
            seen[spec.name] = spec
            dataset = self._datasets.get(spec.path)
            if dataset is None:
                if not spec.path.startswith("/vsi") and not os.path.exists(spec.path):
                    self.close()
                    raise BandBindingError(f"band {spec.name!r}: file not found: {spec.path}")
                try:
                    dataset = rasterio.open(spec.path)
                except RasterioIOError as exc:
                    self.close()
                    raise BandBindingError(
                        f"band {spec.name!r}: cannot open {spec.path}: {exc}"
                    ) from exc
                self._datasets[spec.path] = dataset
            if spec.band > dataset.count:
                self.close()
                raise BandBindingError(
                    f"band {spec.name!r}: {spec.path} has {dataset.count} band(s), "
                    f"requested band {spec.band}"
                )
            self._by_name[spec.name] = (dataset, spec.band)
        self._validate_grid()

    def _validate_grid(self) -> None:
        reference_spec = self.specs[0]
        reference = self._datasets[reference_spec.path]
        problems: list[str] = []
        for path, dataset in self._datasets.items():
            if path == reference_spec.path:
                continue
            if dataset.crs != reference.crs:
                problems.append(f"  {path}: CRS {dataset.crs} != {reference.crs}")
            if (dataset.width, dataset.height) != (reference.width, reference.height):
                problems.append(
                    f"  {path}: shape {dataset.height}x{dataset.width} != "
                    f"{reference.height}x{reference.width}"
                )
            elif not _transforms_match(dataset.transform, reference.transform):
                problems.append(
                    f"  {path}: transform {tuple(round(v, 6) for v in dataset.transform[:6])} != "
                    f"{tuple(round(v, 6) for v in reference.transform[:6])}"
                )
        if problems:
            self.close()
            raise GridMismatchError(
                "input rasters do not share a common grid (relative to "
                f"{reference_spec.path}):\n" + "\n".join(problems) + "\n"
                "Reproject or resample the inputs onto a single grid first."
            )

    def check_aligned(self, dataset: rasterio.DatasetReader, label: str) -> None:
        """Validate that an auxiliary raster shares the band grid.

        Raises:
            GridMismatchError: If the CRS, shape or transform differ.
        """
        reference = self._datasets[self.specs[0].path]
        if (
            dataset.crs != reference.crs
            or (dataset.width, dataset.height) != (reference.width, reference.height)
            or not _transforms_match(dataset.transform, reference.transform)
        ):
            raise GridMismatchError(
                f"{label} raster {dataset.name} is not on the same grid as the input bands "
                f"(expected {reference.height}x{reference.width} in {reference.crs})"
            )

    @property
    def names(self) -> list[str]:
        """Bound band names."""
        return [spec.name for spec in self.specs]

    @property
    def reference(self) -> rasterio.DatasetReader:
        """The dataset whose grid defines the output."""
        return self._datasets[self.specs[0].path]

    @property
    def width(self) -> int:
        """Output raster width in pixels."""
        return self.reference.width

    @property
    def height(self) -> int:
        """Output raster height in pixels."""
        return self.reference.height

    def nodata(self, name: str) -> float | None:
        """The declared nodata value for a bound band, if any."""
        dataset, band = self._by_name[name]
        return dataset.nodatavals[band - 1]

    def read(self, name: str, window: Window) -> tuple[np.ndarray, np.ndarray]:
        """Read one band for ``window``.

        Returns:
            ``(values, valid)`` where ``values`` is float64 and ``valid`` is a
            boolean array that is ``False`` wherever the source declares
            nodata or an internal mask marks the pixel invalid.
        """
        dataset, band = self._by_name[name]
        values = dataset.read(band, window=window).astype("float64")
        valid = dataset.read_masks(band, window=window) != 0
        return values, valid

    def close(self) -> None:
        """Close every open dataset."""
        for dataset in self._datasets.values():
            dataset.close()
        self._datasets.clear()
        self._by_name.clear()

    def __enter__(self) -> BandStack:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _transforms_match(a: object, b: object, tol: float = 1e-6) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(tuple(a)[:6], tuple(b)[:6], strict=True))  # type: ignore[arg-type]

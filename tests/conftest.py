"""Synthetic raster fixtures.

Everything the suite needs is generated on the fly with rasterio, so the tests
are hermetic: no network, no sample data checked into the repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SIZE = 64
CRS = "EPSG:32633"
TRANSFORM = from_origin(500000.0, 5000000.0, 10.0, 10.0)

#: Reflectance scale for the synthetic Sentinel-2-like DN values.
SCALE = 0.0001

#: Hand-picked DN values at pixel (0, 0) so index values there can be computed
#: by hand:  blue = 0.05, green = 0.08, red = 0.10, rededge = 0.20,
#: nir = 0.50, swir16 = 0.25, swir22 = 0.15.
ANCHOR = {
    "blue": 500,
    "green": 800,
    "red": 1000,
    "rededge": 2000,
    "nir": 5000,
    "swir16": 2500,
    "swir22": 1500,
}

BAND_ORDER = ("blue", "green", "red", "rededge", "nir", "swir16", "swir22")


def write_raster(
    path: Path,
    arrays: list[np.ndarray],
    *,
    crs: str = CRS,
    transform=TRANSFORM,
    nodata: float | None = None,
    dtype: str | None = None,
) -> Path:
    """Write a (multi-band) GeoTIFF and return its path."""
    stacked = np.asarray(arrays)
    profile = {
        "driver": "GTiff",
        "height": stacked.shape[1],
        "width": stacked.shape[2],
        "count": stacked.shape[0],
        "dtype": dtype or stacked.dtype.name,
        "crs": crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        for i, array in enumerate(stacked, start=1):
            dst.write(array.astype(profile["dtype"]), i)
    return path


@pytest.fixture
def dn_bands() -> dict[str, np.ndarray]:
    """Deterministic Sentinel-2-like DN arrays, one per band name."""
    rng = np.random.default_rng(20260719)
    ranges = {
        "blue": (300, 1500),
        "green": (400, 2000),
        "red": (200, 3000),
        "rededge": (800, 4000),
        "nir": (1000, 6000),
        "swir16": (500, 4000),
        "swir22": (300, 3000),
    }
    bands = {
        name: rng.integers(low, high, size=(SIZE, SIZE), dtype=np.int32).astype("uint16")
        for name, (low, high) in ranges.items()
    }
    for name, value in ANCHOR.items():
        bands[name][0, 0] = value
    # Deliberate nodata stripes (0 is the declared nodata value) so nodata
    # propagation has something to propagate.
    bands["red"][5, :] = 0
    bands["nir"][6, :] = 0
    return bands


@pytest.fixture
def single_band_files(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> dict[str, Path]:
    """One single-band GeoTIFF per band, nodata = 0."""
    paths = {}
    for name, array in dn_bands.items():
        paths[name] = write_raster(tmp_path / f"{name}.tif", [array], nodata=0)
    return paths


@pytest.fixture
def stack_file(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> Path:
    """A single 7-band stack in :data:`BAND_ORDER`, nodata = 0."""
    return write_raster(tmp_path / "stack.tif", [dn_bands[name] for name in BAND_ORDER], nodata=0)


@pytest.fixture
def scl_file(tmp_path: Path) -> Path:
    """An SCL band: row 0 is cloud_high_probability (9), row 1 is vegetation (4)."""
    scl = np.full((SIZE, SIZE), 4, dtype="uint8")
    scl[0, :] = 9
    scl[1, :] = 3  # cloud shadows
    scl[2, :] = 6  # water -- kept by default
    return write_raster(tmp_path / "scl.tif", [scl])


@pytest.fixture
def mask_file(tmp_path: Path) -> Path:
    """A boolean keep-mask: the left half of the raster is dropped."""
    mask = np.ones((SIZE, SIZE), dtype="uint8")
    mask[:, : SIZE // 2] = 0
    return write_raster(tmp_path / "mask.tif", [mask])


def read_band(path: Path | str, band: int = 1) -> np.ndarray:
    """Read one band as float64 with nodata replaced by NaN."""
    with rasterio.open(path) as src:
        values = src.read(band).astype("float64")
        valid = src.read_masks(band) != 0
    return np.where(valid, values, np.nan)

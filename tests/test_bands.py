"""Tests for band binding parsing and grid validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from band_math.bands import BandBindingError, BandSpec, BandStack, GridMismatchError
from band_math.bands import parse_band_spec as parse

from .conftest import SIZE, write_raster


def test_plain_binding_defaults_to_band_one() -> None:
    assert parse("red=B04.tif") == BandSpec("red", "B04.tif", 1)


def test_binding_with_band_index() -> None:
    assert parse("nir=stack.tif:4") == BandSpec("nir", "stack.tif", 4)


def test_absolute_path_with_band_index() -> None:
    assert parse("nir=/data/s2/stack.tif:8") == BandSpec("nir", "/data/s2/stack.tif", 8)


def test_url_path_keeps_its_colons() -> None:
    spec = parse("red=/vsicurl/https://example.com/scene.tif")
    assert spec.path == "/vsicurl/https://example.com/scene.tif"
    assert spec.band == 1


def test_url_path_with_explicit_band_index() -> None:
    spec = parse("red=/vsicurl/https://example.com/scene.tif:3")
    assert spec.path == "/vsicurl/https://example.com/scene.tif"
    assert spec.band == 3


@pytest.mark.parametrize("spec", ["B04.tif", "red", "=B04.tif", "red=", "2red=B04.tif"])
def test_malformed_bindings_are_rejected(spec: str) -> None:
    with pytest.raises(BandBindingError):
        parse(spec)


def test_missing_file_gives_a_clear_message(tmp_path: Path) -> None:
    with pytest.raises(BandBindingError, match="file not found"):
        BandStack([BandSpec("red", str(tmp_path / "nope.tif"))])


def test_band_index_beyond_band_count(single_band_files: dict[str, Path]) -> None:
    with pytest.raises(BandBindingError, match="has 1 band"):
        BandStack([BandSpec("red", str(single_band_files["red"]), 5)])


def test_duplicate_band_name_is_rejected(single_band_files: dict[str, Path]) -> None:
    path = str(single_band_files["red"])
    with pytest.raises(BandBindingError, match="bound more than once"):
        BandStack([BandSpec("red", path), BandSpec("red", path)])


def test_stack_shares_one_handle_per_path(stack_file: Path) -> None:
    specs = [BandSpec("red", str(stack_file), 3), BandSpec("nir", str(stack_file), 5)]
    with BandStack(specs) as stack:
        assert stack.width == SIZE
        assert stack.height == SIZE
        assert sorted(stack.names) == ["nir", "red"]
        assert stack.nodata("red") == 0


def test_crs_mismatch_is_reported(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> None:
    red = write_raster(tmp_path / "red.tif", [dn_bands["red"]])
    nir = write_raster(tmp_path / "nir.tif", [dn_bands["nir"]], crs="EPSG:4326")
    with pytest.raises(GridMismatchError, match="CRS"):
        BandStack([BandSpec("red", str(red)), BandSpec("nir", str(nir))])


def test_shape_mismatch_is_reported(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> None:
    red = write_raster(tmp_path / "red.tif", [dn_bands["red"]])
    nir = write_raster(tmp_path / "nir.tif", [dn_bands["nir"][: SIZE // 2]])
    with pytest.raises(GridMismatchError, match="shape"):
        BandStack([BandSpec("red", str(red)), BandSpec("nir", str(nir))])


def test_transform_mismatch_is_reported(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> None:
    red = write_raster(tmp_path / "red.tif", [dn_bands["red"]])
    nir = write_raster(
        tmp_path / "nir.tif",
        [dn_bands["nir"]],
        transform=from_origin(600000.0, 5000000.0, 10.0, 10.0),
    )
    with pytest.raises(GridMismatchError, match="transform"):
        BandStack([BandSpec("red", str(red)), BandSpec("nir", str(nir))])


def test_mismatch_message_suggests_a_fix(tmp_path: Path, dn_bands: dict[str, np.ndarray]) -> None:
    red = write_raster(tmp_path / "red.tif", [dn_bands["red"]])
    nir = write_raster(tmp_path / "nir.tif", [dn_bands["nir"]], crs="EPSG:4326")
    with pytest.raises(GridMismatchError, match="Reproject or resample"):
        BandStack([BandSpec("red", str(red)), BandSpec("nir", str(nir))])


def test_read_applies_the_source_nodata_mask(
    single_band_files: dict[str, Path], dn_bands: dict[str, np.ndarray]
) -> None:
    from rasterio.windows import Window

    with BandStack([BandSpec("red", str(single_band_files["red"]))]) as stack:
        values, valid = stack.read("red", Window(0, 0, SIZE, SIZE))
    expected_valid = dn_bands["red"] != 0
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_allclose(values, dn_bands["red"].astype("float64"))

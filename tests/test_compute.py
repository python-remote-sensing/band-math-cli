"""Tests for windowed index computation, masking and COG output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio

from band_math import BandMathError, compute_array, compute_index
from band_math.expr import ExpressionError
from band_math.masking import DEFAULT_SCL_DROP

from .conftest import ANCHOR, BAND_ORDER, SCALE, SIZE, read_band, write_raster


def _bindings(paths: dict[str, Path], *names: str) -> list[str]:
    return [f"{name}={paths[name]}" for name in names]


def test_ndvi_anchor_pixel_is_exact(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    values = read_band(out)
    # red = 0.10, nir = 0.50 -> (0.5 - 0.1) / 0.6
    assert values[0, 0] == pytest.approx(0.4 / 0.6, abs=1e-6)


def test_evi_anchor_pixel_is_exact(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "evi.tif"
    compute_index(
        _bindings(single_band_files, "blue", "red", "nir"),
        str(out),
        index="evi",
        scale=SCALE,
        blocksize=16,
        dtype="float64",
    )
    values = read_band(out)
    assert values[0, 0] == pytest.approx(2.5 * 0.4 / 1.725, abs=1e-9)


def test_whole_raster_matches_numpy(
    single_band_files: dict[str, Path], dn_bands: dict[str, np.ndarray], tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        dtype="float64",
        blocksize=16,
    )
    red = dn_bands["red"].astype("float64") * SCALE
    nir = dn_bands["nir"].astype("float64") * SCALE
    with np.errstate(all="ignore"):
        expected = (nir - red) / (nir + red)
    expected[dn_bands["red"] == 0] = np.nan
    expected[dn_bands["nir"] == 0] = np.nan
    np.testing.assert_allclose(read_band(out), expected, rtol=1e-12, equal_nan=True)


def test_nodata_propagates_from_every_input(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    values = read_band(out)
    assert np.isnan(values[5, :]).all(), "red nodata row must be masked"
    assert np.isnan(values[6, :]).all(), "nir nodata row must be masked"
    assert np.isfinite(values[7, :]).all()


def test_offset_is_applied_after_scale(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        offset=-0.1,
        dtype="float64",
        blocksize=16,
    )
    red = ANCHOR["red"] * SCALE - 0.1
    nir = ANCHOR["nir"] * SCALE - 0.1
    assert read_band(out)[0, 0] == pytest.approx((nir - red) / (nir + red), abs=1e-9)


def test_windowed_processing_matches_single_window(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    """Block size must not change a single output pixel."""
    args = {"index": "ndvi", "scale": SCALE, "dtype": "float64", "blocksize": 16}
    small = tmp_path / "chunked.tif"
    big = tmp_path / "whole.tif"
    compute_index(_bindings(single_band_files, "red", "nir"), str(small), chunk=16, **args)
    compute_index(_bindings(single_band_files, "red", "nir"), str(big), chunk=4096, **args)
    np.testing.assert_array_equal(read_band(small), read_band(big))


def test_stats_are_consistent_across_chunk_sizes(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    bindings = _bindings(single_band_files, "red", "nir")
    a = compute_index(
        bindings, str(tmp_path / "a.tif"), index="ndvi", scale=SCALE, chunk=16, blocksize=16
    )
    b = compute_index(
        bindings, str(tmp_path / "b.tif"), index="ndvi", scale=SCALE, chunk=4096, blocksize=16
    )
    assert a.stats is not None and b.stats is not None
    assert a.stats.valid_pixels == b.stats.valid_pixels
    assert a.stats.mean == pytest.approx(b.stats.mean, abs=1e-9)
    assert a.stats.min == pytest.approx(b.stats.min, abs=1e-9)
    assert a.stats.max == pytest.approx(b.stats.max, abs=1e-9)


def test_stats_ignore_masked_pixels(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    result = compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(tmp_path / "ndvi.tif"),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    assert result.stats is not None
    assert result.stats.total_pixels == SIZE * SIZE
    # Two full rows are nodata in the inputs.
    assert result.stats.valid_pixels == SIZE * SIZE - 2 * SIZE
    assert -1.0 <= result.stats.min <= result.stats.max <= 1.0


def test_output_is_a_valid_cog(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndvi.tif"
    result = compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    assert result.overviews, "a COG of this size must carry internal overviews"
    with rasterio.open(out) as src:
        assert src.profile["tiled"] is True
        assert src.profile["blockxsize"] == 16
        assert src.profile["blockysize"] == 16
        assert src.overviews(1) == result.overviews
        assert src.crs.to_string() == "EPSG:32633"
        assert src.tags()["BAND_MATH_INDEX"] == "ndvi"
        assert src.tags()["BAND_MATH_EXPRESSION"] == "(nir - red) / (nir + red)"
        assert src.descriptions[0] == "ndvi"


def test_multiband_stack_binding(stack_file: Path, tmp_path: Path) -> None:
    red_band = BAND_ORDER.index("red") + 1
    nir_band = BAND_ORDER.index("nir") + 1
    out = tmp_path / "ndvi.tif"
    compute_index(
        [f"red={stack_file}:{red_band}", f"nir={stack_file}:{nir_band}"],
        str(out),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    assert read_band(out)[0, 0] == pytest.approx(0.4 / 0.6, abs=1e-6)


def test_scl_masking_drops_clouds_and_shadows(
    single_band_files: dict[str, Path], scl_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        scl=str(scl_file),
        blocksize=16,
    )
    values = read_band(out)
    assert np.isnan(values[0, :]).all(), "cloud_high_probability row must be dropped"
    assert np.isnan(values[1, :]).all(), "cloud_shadows row must be dropped"
    assert np.isfinite(values[2, :]).all(), "water is kept by the default drop list"
    assert np.isfinite(values[3, :]).all()


def test_custom_scl_drop_list(
    single_band_files: dict[str, Path], scl_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        scl=str(scl_file),
        scl_drop=frozenset({6}),  # drop water only
        blocksize=16,
    )
    values = read_band(out)
    assert np.isfinite(values[0, :]).all()
    assert np.isnan(values[2, :]).all()


def test_default_scl_drop_list_contents() -> None:
    assert {3, 8, 9, 10} <= DEFAULT_SCL_DROP
    assert 4 not in DEFAULT_SCL_DROP


def test_boolean_mask_raster(
    single_band_files: dict[str, Path], mask_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        mask=str(mask_file),
        blocksize=16,
    )
    values = read_band(out)
    assert np.isnan(values[:, : SIZE // 2]).all()
    assert np.isfinite(values[7, SIZE // 2 :]).all()


def test_misaligned_scl_is_rejected(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    from band_math.bands import GridMismatchError

    bad_scl = write_raster(
        tmp_path / "bad_scl.tif", [np.zeros((SIZE // 2, SIZE // 2), dtype="uint8")]
    )
    with pytest.raises(GridMismatchError, match="SCL"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "ndvi.tif"),
            index="ndvi",
            scl=str(bad_scl),
        )


def test_int16_output_round_trips_through_the_storage_scale(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "ndvi_i16.tif"
    result = compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        dtype="int16",
        blocksize=16,
    )
    assert result.nodata == -32768
    with rasterio.open(out) as src:
        assert src.dtypes[0] == "int16"
        raw = src.read(1)
        valid = src.read_masks(1) != 0
    assert raw[0, 0] == round(0.4 / 0.6 * 10000)
    assert not valid[5, 0]
    assert raw[5, 0] == -32768


def test_custom_out_scale(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndvi_i16.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        dtype="int16",
        out_scale=1000.0,
        blocksize=16,
    )
    with rasterio.open(out) as src:
        assert src.read(1)[0, 0] == round(0.4 / 0.6 * 1000)


def test_custom_expression(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndmi.tif"
    compute_index(
        _bindings(single_band_files, "nir", "swir16"),
        str(out),
        expression="(nir - swir16) / (nir + swir16)",
        scale=SCALE,
        dtype="float64",
        blocksize=16,
    )
    nir, swir = ANCHOR["nir"] * SCALE, ANCHOR["swir16"] * SCALE
    assert read_band(out)[0, 0] == pytest.approx((nir - swir) / (nir + swir), abs=1e-9)


def test_malicious_expression_is_refused_before_any_io(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "evil.tif"
    with pytest.raises(ExpressionError):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(out),
            expression="__import__('os').listdir('.')",
        )
    assert not out.exists()


def test_missing_band_binding_is_reported(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(BandMathError, match="needs band\\(s\\) blue"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "evi.tif"),
            index="evi",
        )


def test_index_and_expression_are_mutually_exclusive(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(BandMathError, match="exactly one"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "x.tif"),
            index="ndvi",
            expression="nir - red",
        )


def test_existing_output_is_not_clobbered(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    out.write_bytes(b"not a tiff")
    with pytest.raises(BandMathError, match="already exists"):
        compute_index(_bindings(single_band_files, "red", "nir"), str(out), index="ndvi")
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        overwrite=True,
        blocksize=16,
    )
    assert out.stat().st_size > 100


def test_unknown_index_is_reported(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(BandMathError, match="unknown index"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "x.tif"),
            index="nvdi",
        )


def test_unsupported_dtype_is_reported(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(BandMathError, match="unsupported dtype"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "x.tif"),
            index="ndvi",
            dtype="complex64",
        )


def test_range_clipping_and_dropping(tmp_path: Path) -> None:
    """SAVI can exceed 1.0; clipping and dropping must both act on that."""
    nir = np.array([[0.9, 0.5]], dtype="float32")
    red = np.array([[0.0, 0.1]], dtype="float32")
    nir_path = write_raster(tmp_path / "nir.tif", [nir])
    red_path = write_raster(tmp_path / "red.tif", [red])
    bindings = [f"red={red_path}", f"nir={nir_path}"]

    plain = compute_index(
        bindings, str(tmp_path / "plain.tif"), expression="nir / red", dtype="float64"
    )
    assert plain.stats is not None
    # nir / 0 is non-finite and must have been masked, not written as inf.
    assert plain.stats.valid_pixels == 1

    clipped = compute_index(
        bindings,
        str(tmp_path / "clip.tif"),
        index="ndvi",
        clip_range=True,
        dtype="float64",
    )
    assert clipped.stats is not None
    assert clipped.stats.max <= 1.0


def test_clip_range_needs_a_builtin_index(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(BandMathError, match="valid range is only known"):
        compute_index(
            _bindings(single_band_files, "red", "nir"),
            str(tmp_path / "x.tif"),
            expression="nir - red",
            clip_range=True,
        )


def test_drop_out_of_range_masks_pixels(tmp_path: Path) -> None:
    nir = np.array([[0.9, 0.5]], dtype="float32")
    red = np.array([[0.1, 0.1]], dtype="float32")
    nir_path = write_raster(tmp_path / "nir.tif", [nir])
    red_path = write_raster(tmp_path / "red.tif", [red])
    result = compute_index(
        [f"red={red_path}", f"nir={nir_path}"],
        str(tmp_path / "savi.tif"),
        index="savi",
        drop_out_of_range=True,
        dtype="float64",
    )
    assert result.stats is not None
    assert result.stats.valid_pixels == 2  # SAVI range is (-1.5, 1.5)


def test_result_to_dict_is_json_serialisable(
    single_band_files: dict[str, Path], tmp_path: Path
) -> None:
    import json

    result = compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(tmp_path / "ndvi.tif"),
        index="ndvi",
        scale=SCALE,
        blocksize=16,
    )
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["index"] == "ndvi"
    assert payload["nodata"] == "nan"
    assert payload["stats"]["valid_pixels"] > 0
    assert 0.0 < payload["stats"]["valid_fraction"] <= 1.0


def test_compute_array_masks_shared_invalid_pixels() -> None:
    red = np.array([[0.1, 0.2]])
    nir = np.array([[0.5, 0.4]])
    valid = {"red": np.array([[True, False]])}
    values, mask = compute_array("(nir - red) / (nir + red)", {"red": red, "nir": nir}, valid)
    assert mask.tolist() == [[True, False]]
    assert values[0, 0] == pytest.approx(0.4 / 0.6)
    assert np.isnan(values[0, 1])


def test_compute_array_rejects_shape_mismatch() -> None:
    with pytest.raises(BandMathError, match="shape"):
        compute_array("nir - red", {"red": np.zeros((2, 2)), "nir": np.zeros((3, 3))})


def test_compute_array_rejects_missing_band() -> None:
    with pytest.raises(ExpressionError, match="not provided"):
        compute_array("nir - red", {"red": np.zeros((2, 2))})


@pytest.mark.parametrize("compress", ["deflate", "zstd", "lzw", "none"])
def test_compression_options(
    single_band_files: dict[str, Path], tmp_path: Path, compress: str
) -> None:
    out = tmp_path / f"{compress}.tif"
    compute_index(
        _bindings(single_band_files, "red", "nir"),
        str(out),
        index="ndvi",
        scale=SCALE,
        compress=compress,
        blocksize=16,
    )
    with rasterio.open(out) as src:
        assert src.profile["tiled"] is True
    assert read_band(out)[0, 0] == pytest.approx(0.4 / 0.6, abs=1e-6)

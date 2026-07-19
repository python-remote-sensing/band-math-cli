"""End-to-end tests for the command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from band_math.cli import EXIT_FAIL, EXIT_OK, EXIT_USAGE, main

from .conftest import SIZE, read_band, write_raster


def test_list_indices_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list-indices"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "ndvi" in out
    assert "Normalized Difference Vegetation Index" in out
    assert "(nir - red) / (nir + red)" in out
    assert "Rouse et al." in out
    assert "expression functions:" in out


def test_list_indices_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list-indices", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["evi"]["bands"] == ["blue", "nir", "red"]
    assert payload["evi"]["valid_range"] == [-1.0, 1.0]
    assert payload["ndvi"]["reference"]


def test_ndvi_end_to_end(
    single_band_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ndvi.tif"
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={single_band_files['red']}",
            "--band",
            f"nir={single_band_files['nir']}",
            "--scale",
            "0.0001",
            "--blocksize",
            "16",
            "-o",
            str(out),
        ]
    )
    assert code == EXIT_OK
    printed = capsys.readouterr().out
    assert f"wrote {out}" in printed
    assert "stats" in printed
    assert out.exists()
    assert read_band(out)[0, 0] == pytest.approx(0.4 / 0.6, abs=1e-6)


def test_json_summary(
    single_band_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ndvi.tif"
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={single_band_files['red']}",
            "--band",
            f"nir={single_band_files['nir']}",
            "--scale",
            "0.0001",
            "--blocksize",
            "16",
            "--json",
            "-o",
            str(out),
        ]
    )
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["index"] == "ndvi"
    assert payload["expression"] == "(nir - red) / (nir + red)"
    assert payload["width"] == SIZE
    assert payload["crs"] == "EPSG:32633"
    assert payload["overviews"]
    assert payload["stats"]["valid_pixels"] == SIZE * SIZE - 2 * SIZE
    assert -1.0 <= payload["stats"]["min"] <= payload["stats"]["max"] <= 1.0


def test_custom_expression_via_cli(single_band_files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ndmi.tif"
    code = main(
        [
            "--expr",
            "(nir - swir16) / (nir + swir16)",
            "--band",
            f"nir={single_band_files['nir']}",
            "--band",
            f"swir16={single_band_files['swir16']}",
            "--scale",
            "0.0001",
            "--blocksize",
            "16",
            "--quiet",
            "-o",
            str(out),
        ]
    )
    assert code == EXIT_OK
    assert read_band(out)[0, 0] == pytest.approx((0.5 - 0.25) / 0.75, abs=1e-6)


def test_scl_masking_via_cli(
    single_band_files: dict[str, Path], scl_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ndvi.tif"
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={single_band_files['red']}",
            "--band",
            f"nir={single_band_files['nir']}",
            "--scl",
            str(scl_file),
            "--scl-drop",
            "cloud_high_probability,water",
            "--scale",
            "0.0001",
            "--blocksize",
            "16",
            "--quiet",
            "-o",
            str(out),
        ]
    )
    assert code == EXIT_OK
    values = read_band(out)
    assert np.isnan(values[0, :]).all()
    assert np.isnan(values[2, :]).all()
    assert np.isfinite(values[1, :]).all()


def test_malicious_expression_exits_with_usage_error(
    single_band_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "evil.tif"
    code = main(
        [
            "--expr",
            "__import__('os').system('id')",
            "--band",
            f"red={single_band_files['red']}",
            "-o",
            str(out),
        ]
    )
    assert code == EXIT_USAGE
    assert "band-math:" in capsys.readouterr().err
    assert not out.exists()


def test_missing_file_exits_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={tmp_path / 'nope.tif'}",
            "--band",
            f"nir={tmp_path / 'nope2.tif'}",
            "-o",
            str(tmp_path / "out.tif"),
        ]
    )
    assert code == EXIT_USAGE
    assert "file not found" in capsys.readouterr().err


def test_grid_mismatch_exits_with_usage_error(
    tmp_path: Path, dn_bands: dict[str, np.ndarray], capsys: pytest.CaptureFixture[str]
) -> None:
    red = write_raster(tmp_path / "red.tif", [dn_bands["red"]])
    nir = write_raster(tmp_path / "nir.tif", [dn_bands["nir"]], crs="EPSG:4326")
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={red}",
            "--band",
            f"nir={nir}",
            "-o",
            str(tmp_path / "out.tif"),
        ]
    )
    assert code == EXIT_USAGE
    assert "do not share a common grid" in capsys.readouterr().err


def test_missing_band_exits_with_failure(
    single_band_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--index",
            "evi",
            "--band",
            f"red={single_band_files['red']}",
            "--band",
            f"nir={single_band_files['nir']}",
            "-o",
            str(tmp_path / "out.tif"),
        ]
    )
    assert code == EXIT_FAIL
    assert "blue" in capsys.readouterr().err


def test_bad_scl_class_name_exits_with_usage_error(
    single_band_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--index",
            "ndvi",
            "--band",
            f"red={single_band_files['red']}",
            "--band",
            f"nir={single_band_files['nir']}",
            "--scl-drop",
            "cumulonimbus",
            "-o",
            str(tmp_path / "out.tif"),
        ]
    )
    assert code == EXIT_USAGE
    assert "unknown SCL class" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--index", "ndvi"],
        ["--index", "ndvi", "--expr", "nir - red"],
        ["--index", "ndvi", "--band", "red=a.tif"],
        ["--index", "ndvi", "--band", "red=a.tif", "-o", "x.tif", "--blocksize", "17"],
        [
            "--index",
            "ndvi",
            "--band",
            "red=a.tif",
            "-o",
            "x.tif",
            "--clip-range",
            "--drop-out-of-range",
        ],
    ],
)
def test_argument_errors_exit_two(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == EXIT_USAGE


def test_bad_band_binding_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--index", "ndvi", "--band", "bad", "-o", str(tmp_path / "x.tif")])
    assert code == EXIT_USAGE
    assert "invalid band binding" in capsys.readouterr().err


def test_module_entry_point_is_importable() -> None:
    import band_math.__main__ as entry

    assert entry.main is main

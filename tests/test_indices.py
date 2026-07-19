"""Tests for the built-in index registry."""

from __future__ import annotations

import numpy as np
import pytest

from band_math import INDEX_REGISTRY, get_index, safe_eval
from band_math.expr import parse_expression

EXPECTED_BANDS = {
    "ndvi": ("nir", "red"),
    "ndwi": ("green", "nir"),
    "ndbi": ("nir", "swir16"),
    "evi": ("blue", "nir", "red"),
    "savi": ("nir", "red"),
    "ndre": ("nir", "rededge"),
    "nbr": ("nir", "swir22"),
    "msavi2": ("nir", "red"),
}


def test_registry_covers_the_documented_indices() -> None:
    assert set(EXPECTED_BANDS) <= set(INDEX_REGISTRY)
    assert len(INDEX_REGISTRY) >= 15


@pytest.mark.parametrize(("name", "bands"), sorted(EXPECTED_BANDS.items()))
def test_declared_bands_match_the_expression(name: str, bands: tuple[str, ...]) -> None:
    assert get_index(name).bands == bands


@pytest.mark.parametrize("name", sorted(INDEX_REGISTRY))
def test_every_expression_parses_and_has_metadata(name: str) -> None:
    index = INDEX_REGISTRY[name]
    parse_expression(index.expression)
    assert index.name == name
    assert index.long_name
    assert index.reference
    low, high = index.valid_range
    assert low < high


@pytest.mark.parametrize("name", sorted(INDEX_REGISTRY))
def test_every_index_evaluates_over_plausible_reflectance(name: str) -> None:
    """Every formula must produce a finite value inside its declared range."""
    reflectance = {
        "blue": np.array([0.05]),
        "green": np.array([0.08]),
        "red": np.array([0.10]),
        "rededge": np.array([0.20]),
        "nir": np.array([0.50]),
        "swir16": np.array([0.25]),
        "swir22": np.array([0.15]),
    }
    index = INDEX_REGISTRY[name]
    value = float(np.asarray(safe_eval(index.expression, reflectance)).ravel()[0])
    low, high = index.valid_range
    assert np.isfinite(value)
    assert low <= value <= high


def test_ndvi_value_is_exact() -> None:
    value = safe_eval(get_index("ndvi").expression, {"nir": 0.5, "red": 0.1})
    assert value == pytest.approx(0.4 / 0.6)


def test_evi_value_is_exact() -> None:
    value = safe_eval(get_index("evi").expression, {"nir": 0.5, "red": 0.1, "blue": 0.05})
    assert value == pytest.approx(2.5 * 0.4 / 1.725)


def test_savi_value_is_exact() -> None:
    value = safe_eval(get_index("savi").expression, {"nir": 0.5, "red": 0.1})
    assert value == pytest.approx((0.4 / 1.1) * 1.5)


def test_lookup_is_case_insensitive() -> None:
    assert get_index("NDVI") is get_index("ndvi")


def test_unknown_index_lists_the_alternatives() -> None:
    with pytest.raises(KeyError, match="available indices are"):
        get_index("nvdi")

"""Built-in spectral index registry.

Every entry carries the expression that is fed to the safe evaluator, the band
names it needs, the physically meaningful output range, and a literature
reference so results can be traced back to the paper that defined the index.

Band names follow a sensor-neutral convention:

======  =======================================  ===================  ===============
name    meaning                                  Sentinel-2 (L2A)     Landsat 8/9 OLI
======  =======================================  ===================  ===============
blue    blue                                     B02                  B2
green   green                                    B03                  B3
red     red                                      B04                  B4
rededge red edge 1 (~705 nm)                     B05                  --
nir     near infrared (broad)                    B08                  B5
nir08   narrow NIR (~865 nm)                     B8A                  B5
swir16  short-wave infrared (~1.6 um)            B11                  B6
swir22  short-wave infrared (~2.2 um)            B12                  B7
======  =======================================  ===================  ===============
"""

from __future__ import annotations

from dataclasses import dataclass

from .expr import expression_variables

__all__ = ["INDEX_REGISTRY", "SpectralIndex", "get_index"]


@dataclass(frozen=True)
class SpectralIndex:
    """A named spectral index definition.

    Attributes:
        name: Short lowercase identifier used on the command line.
        long_name: Human readable name.
        expression: Band-math expression evaluated by :mod:`band_math.expr`.
        valid_range: Physically meaningful ``(min, max)`` output range.
        reference: Literature citation for the formula.
        notes: Optional practical caveat.
    """

    name: str
    long_name: str
    expression: str
    valid_range: tuple[float, float]
    reference: str
    notes: str = ""

    @property
    def bands(self) -> tuple[str, ...]:
        """The band names this index requires, in alphabetical order."""
        return tuple(sorted(expression_variables(self.expression)))


def _registry() -> dict[str, SpectralIndex]:
    entries = [
        SpectralIndex(
            name="ndvi",
            long_name="Normalized Difference Vegetation Index",
            expression="(nir - red) / (nir + red)",
            valid_range=(-1.0, 1.0),
            reference="Rouse et al. (1974), NASA/GSFC Type III Final Report",
        ),
        SpectralIndex(
            name="gndvi",
            long_name="Green Normalized Difference Vegetation Index",
            expression="(nir - green) / (nir + green)",
            valid_range=(-1.0, 1.0),
            reference="Gitelson et al. (1996), Remote Sens. Environ. 58(3)",
        ),
        SpectralIndex(
            name="ndre",
            long_name="Normalized Difference Red Edge Index",
            expression="(nir - rededge) / (nir + rededge)",
            valid_range=(-1.0, 1.0),
            reference="Gitelson & Merzlyak (1994), J. Plant Physiol. 143(3)",
            notes="Saturates later than NDVI in dense canopies.",
        ),
        SpectralIndex(
            name="evi",
            long_name="Enhanced Vegetation Index",
            expression="2.5 * ((nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0))",
            valid_range=(-1.0, 1.0),
            reference="Huete et al. (2002), Remote Sens. Environ. 83(1-2)",
            notes="Requires surface reflectance in 0-1; DN input must be scaled first.",
        ),
        SpectralIndex(
            name="evi2",
            long_name="Two-band Enhanced Vegetation Index",
            expression="2.5 * ((nir - red) / (nir + 2.4 * red + 1.0))",
            valid_range=(-1.0, 1.0),
            reference="Jiang et al. (2008), Remote Sens. Environ. 112(10)",
        ),
        SpectralIndex(
            name="savi",
            long_name="Soil Adjusted Vegetation Index",
            expression="((nir - red) / (nir + red + 0.5)) * 1.5",
            valid_range=(-1.5, 1.5),
            reference="Huete (1988), Remote Sens. Environ. 25(3)",
            notes="Uses the canonical soil brightness factor L = 0.5.",
        ),
        SpectralIndex(
            name="osavi",
            long_name="Optimized Soil Adjusted Vegetation Index",
            expression="(nir - red) / (nir + red + 0.16)",
            valid_range=(-1.0, 1.0),
            reference="Rondeaux et al. (1996), Remote Sens. Environ. 55(2)",
        ),
        SpectralIndex(
            name="msavi2",
            long_name="Modified Soil Adjusted Vegetation Index 2",
            expression=(
                "(2.0 * nir + 1.0 - sqrt(power(2.0 * nir + 1.0, 2.0) - 8.0 * (nir - red))) / 2.0"
            ),
            valid_range=(-1.0, 1.0),
            reference="Qi et al. (1994), Remote Sens. Environ. 48(2)",
            notes="The discriminant can go negative over water; those pixels become nodata.",
        ),
        SpectralIndex(
            name="arvi",
            long_name="Atmospherically Resistant Vegetation Index",
            expression="(nir - (2.0 * red - blue)) / (nir + (2.0 * red - blue))",
            valid_range=(-1.0, 1.0),
            reference="Kaufman & Tanre (1992), IEEE Trans. Geosci. Remote Sens. 30(2)",
        ),
        SpectralIndex(
            name="ndwi",
            long_name="Normalized Difference Water Index (McFeeters)",
            expression="(green - nir) / (green + nir)",
            valid_range=(-1.0, 1.0),
            reference="McFeeters (1996), Int. J. Remote Sens. 17(7)",
        ),
        SpectralIndex(
            name="mndwi",
            long_name="Modified Normalized Difference Water Index",
            expression="(green - swir16) / (green + swir16)",
            valid_range=(-1.0, 1.0),
            reference="Xu (2006), Int. J. Remote Sens. 27(14)",
            notes="Separates water from built-up surfaces better than NDWI.",
        ),
        SpectralIndex(
            name="ndmi",
            long_name="Normalized Difference Moisture Index",
            expression="(nir - swir16) / (nir + swir16)",
            valid_range=(-1.0, 1.0),
            reference="Gao (1996), Remote Sens. Environ. 58(3)",
        ),
        SpectralIndex(
            name="ndbi",
            long_name="Normalized Difference Built-up Index",
            expression="(swir16 - nir) / (swir16 + nir)",
            valid_range=(-1.0, 1.0),
            reference="Zha et al. (2003), Int. J. Remote Sens. 24(3)",
        ),
        SpectralIndex(
            name="ndsi",
            long_name="Normalized Difference Snow Index",
            expression="(green - swir16) / (green + swir16)",
            valid_range=(-1.0, 1.0),
            reference="Hall et al. (1995), Remote Sens. Environ. 54(2)",
        ),
        SpectralIndex(
            name="nbr",
            long_name="Normalized Burn Ratio",
            expression="(nir - swir22) / (nir + swir22)",
            valid_range=(-1.0, 1.0),
            reference="Key & Benson (2006), USGS FIREMON LA-1-55",
        ),
        SpectralIndex(
            name="nbr2",
            long_name="Normalized Burn Ratio 2",
            expression="(swir16 - swir22) / (swir16 + swir22)",
            valid_range=(-1.0, 1.0),
            reference="USGS Landsat Surface Reflectance product guide",
        ),
        SpectralIndex(
            name="bsi",
            long_name="Bare Soil Index",
            expression=("((swir16 + red) - (nir + blue)) / ((swir16 + red) + (nir + blue))"),
            valid_range=(-1.0, 1.0),
            reference="Rikimaru et al. (2002), Tropical Ecology 43(1)",
        ),
        SpectralIndex(
            name="ndci",
            long_name="Normalized Difference Chlorophyll Index",
            expression="(rededge - red) / (rededge + red)",
            valid_range=(-1.0, 1.0),
            reference="Mishra & Mishra (2012), Remote Sens. Environ. 117",
            notes="Designed for turbid inland water; apply a water mask first.",
        ),
    ]
    return {index.name: index for index in entries}


#: All built-in indices, keyed by their lowercase name.
INDEX_REGISTRY: dict[str, SpectralIndex] = _registry()


def get_index(name: str) -> SpectralIndex:
    """Look up a built-in index by name (case-insensitive).

    Raises:
        KeyError: If no index with that name is registered.
    """
    try:
        return INDEX_REGISTRY[name.strip().lower()]
    except KeyError:
        available = ", ".join(sorted(INDEX_REGISTRY))
        raise KeyError(f"unknown index {name!r}; available indices are: {available}") from None

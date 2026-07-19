"""Command line interface for band-math-cli."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from .bands import BandBindingError, GridMismatchError, parse_band_spec
from .compute import DTYPE_DEFAULTS, BandMathError, IndexResult, compute_index
from .expr import FUNCTIONS, ExpressionError
from .indices import INDEX_REGISTRY
from .masking import DEFAULT_SCL_DROP, SCL_CLASSES, MaskError, parse_scl_classes

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

_EPILOG = """\
examples:
  # NDVI from two single-band Sentinel-2 L2A files, DN scaled to reflectance
  band-math --index ndvi --band red=B04.tif --band nir=B08.tif \\
      --scale 0.0001 --offset -0.1 -o ndvi.tif

  # EVI from a band stack, masking clouds with the SCL band
  band-math --index evi --band blue=stack.tif:1 --band red=stack.tif:3 \\
      --band nir=stack.tif:4 --scale 0.0001 --scl SCL.tif -o evi.tif

  # A custom expression, stored as scaled int16
  band-math --expr "(nir - swir16) / (nir + swir16)" \\
      --band nir=B08.tif --band swir16=B11.tif --dtype int16 -o ndmi.tif
"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="band-math",
        description=(
            "Evaluate spectral index expressions over raster bands and write a "
            "Cloud Optimized GeoTIFF."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    what = parser.add_argument_group("what to compute")
    what.add_argument("--index", metavar="NAME", help="built-in index name, e.g. ndvi")
    what.add_argument(
        "--expr",
        metavar="EXPRESSION",
        help='custom expression, e.g. "(nir - red) / (nir + red)"',
    )
    what.add_argument(
        "--list-indices",
        action="store_true",
        help="print the built-in index registry and exit",
    )

    io_group = parser.add_argument_group("inputs and output")
    io_group.add_argument(
        "--band",
        action="append",
        default=[],
        metavar="NAME=PATH[:N]",
        help=(
            "bind a band name to a file, or to band N of a multi-band file; repeat once per band"
        ),
    )
    io_group.add_argument("-o", "--output", metavar="PATH", help="output COG path")
    io_group.add_argument(
        "-f", "--overwrite", action="store_true", help="replace the output if it exists"
    )

    masking = parser.add_argument_group("masking")
    masking.add_argument(
        "--scl", metavar="PATH", help="Sentinel-2 Scene Classification band to mask with"
    )
    masking.add_argument(
        "--scl-drop",
        metavar="CLASSES",
        help=(
            "comma-separated SCL classes (numbers or names) to mask out; "
            f"default: {','.join(str(v) for v in sorted(DEFAULT_SCL_DROP))}"
        ),
    )
    masking.add_argument(
        "--mask", metavar="PATH", help="boolean mask raster; non-zero pixels are kept"
    )
    masking.add_argument(
        "--clip-range",
        action="store_true",
        help="clamp results into the built-in index's valid range",
    )
    masking.add_argument(
        "--drop-out-of-range",
        action="store_true",
        help="mark results outside the built-in index's valid range as nodata",
    )

    scaling = parser.add_argument_group("scaling and output encoding")
    scaling.add_argument(
        "--scale",
        type=float,
        default=1.0,
        metavar="F",
        help="multiply every input band by F before evaluation (S2 L2A DN: 0.0001)",
    )
    scaling.add_argument(
        "--offset",
        type=float,
        default=0.0,
        metavar="F",
        help="add F to every input band after scaling (S2 baseline 04.00: -0.1)",
    )
    scaling.add_argument(
        "--dtype",
        default="float32",
        choices=sorted(DTYPE_DEFAULTS),
        help="output data type (default: float32)",
    )
    scaling.add_argument(
        "--nodata", type=float, metavar="V", help="output nodata value (default: per dtype)"
    )
    scaling.add_argument(
        "--out-scale",
        type=float,
        metavar="F",
        help="storage scale for integer dtypes; stored = index * F (default: 10000)",
    )

    cog = parser.add_argument_group("COG options")
    cog.add_argument(
        "--compress",
        default="deflate",
        choices=["deflate", "zstd", "lzw", "none"],
        help="internal compression (default: deflate)",
    )
    cog.add_argument(
        "--blocksize", type=int, default=512, metavar="N", help="COG tile size (default: 512)"
    )
    cog.add_argument(
        "--chunk",
        type=int,
        metavar="N",
        help="processing window size in pixels (default: max(blocksize, 512))",
    )

    parser.add_argument("--json", action="store_true", help="print a JSON summary on stdout")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress the text summary")
    return parser


def _print_indices(as_json: bool) -> None:
    if as_json:
        payload = {
            name: {
                "long_name": index.long_name,
                "expression": index.expression,
                "bands": list(index.bands),
                "valid_range": list(index.valid_range),
                "reference": index.reference,
                "notes": index.notes,
            }
            for name, index in sorted(INDEX_REGISTRY.items())
        }
        print(json.dumps(payload, indent=2))
        return

    print(f"{len(INDEX_REGISTRY)} built-in indices:\n")
    for name, index in sorted(INDEX_REGISTRY.items()):
        low, high = index.valid_range
        print(f"  {name}  --  {index.long_name}")
        print(f"    expression : {index.expression}")
        print(f"    bands      : {', '.join(index.bands)}")
        print(f"    range      : [{low:g}, {high:g}]")
        print(f"    reference  : {index.reference}")
        if index.notes:
            print(f"    note       : {index.notes}")
        print()
    print("expression functions: " + ", ".join(sorted(FUNCTIONS)))
    print("SCL classes: " + ", ".join(f"{v}={n}" for v, n in sorted(SCL_CLASSES.items())))


def _summary(result: IndexResult) -> str:
    lines = [
        f"wrote {result.path}",
        f"  index      : {result.index or 'custom'}",
        f"  expression : {result.expression}",
        f"  grid       : {result.width}x{result.height}  {result.crs or 'no CRS'}",
        f"  dtype      : {result.dtype}"
        + (" (nodata nan)" if result.nodata is not None and math.isnan(result.nodata) else ""),
        f"  overviews  : {', '.join(str(o) for o in result.overviews) or 'none'}",
    ]
    stats = result.stats
    if stats is not None and stats.valid_pixels:
        lines.append(
            f"  stats      : min={stats.min:.4f} max={stats.max:.4f} "
            f"mean={stats.mean:.4f} std={stats.std:.4f}"
        )
        lines.append(
            f"  valid      : {stats.valid_pixels}/{stats.total_pixels} "
            f"({stats.valid_fraction * 100:.1f}%)"
        )
    else:
        lines.append("  valid      : 0 pixels -- every pixel was masked")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns 0 on success, 1 on failure, 2 on usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_indices:
        _print_indices(args.json)
        return EXIT_OK

    if not args.index and not args.expr:
        parser.error("one of --index, --expr or --list-indices is required")
    if args.index and args.expr:
        parser.error("--index and --expr are mutually exclusive")
    if not args.band:
        parser.error("at least one --band NAME=PATH binding is required")
    if not args.output:
        parser.error("--output/-o is required")
    if args.clip_range and args.drop_out_of_range:
        parser.error("--clip-range and --drop-out-of-range are mutually exclusive")
    if args.blocksize < 16 or args.blocksize % 16:
        parser.error("--blocksize must be a multiple of 16 and at least 16")

    try:
        specs = [parse_band_spec(item) for item in args.band]
        scl_drop = parse_scl_classes(args.scl_drop) if args.scl_drop else DEFAULT_SCL_DROP
    except (BandBindingError, MaskError) as exc:
        print(f"band-math: {exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        result = compute_index(
            specs,
            args.output,
            index=args.index,
            expression=args.expr,
            scale=args.scale,
            offset=args.offset,
            scl=args.scl,
            scl_drop=scl_drop,
            mask=args.mask,
            dtype=args.dtype,
            nodata=args.nodata,
            out_scale=args.out_scale,
            clip_range=args.clip_range,
            drop_out_of_range=args.drop_out_of_range,
            compress=args.compress,
            blocksize=args.blocksize,
            chunk=args.chunk,
            overwrite=args.overwrite,
        )
    except (ExpressionError, BandBindingError, GridMismatchError, MaskError) as exc:
        print(f"band-math: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except BandMathError as exc:
        print(f"band-math: {exc}", file=sys.stderr)
        return EXIT_FAIL
    except OSError as exc:
        print(f"band-math: {exc}", file=sys.stderr)
        return EXIT_FAIL

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    elif not args.quiet:
        print(_summary(result))
    return EXIT_OK

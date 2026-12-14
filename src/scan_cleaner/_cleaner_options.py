"""Command-line options for cleaning an already split PDF."""

import argparse
import math
from pathlib import Path


def _cleaner_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pages', help='Page range, e.g. 1-3 or 2,4,6')

    raster = parser.add_argument_group('Raster output')
    raster.add_argument(
        '--dpi', type=int, default=320,
        help='Processing resolution in DPI (default: %(default)s)',
    )
    raster.add_argument(
        '--output-dpi', type=int, default=200,
        help='Embedded image resolution in DPI (default: %(default)s)',
    )
    raster.add_argument(
        '--jpeg-quality', type=int, default=72,
        help='Grayscale JPEG quality from 1 to 100 (default: %(default)s)',
    )

    geometry = parser.add_argument_group('Page geometry')
    geometry.add_argument('--max-skew', type=float, default=8.0)
    geometry.add_argument('--margin-mm', type=float, default=7.0)
    geometry.add_argument(
        '--no-crop', action='store_true',
        help='Keep the whole page after straightening',
    )
    geometry.add_argument(
        '--font-tolerance', type=float, default=0.08,
        help='Fractional glyph-size difference allowed for font matching '
             '(default: %(default)s)',
    )
    geometry.add_argument(
        '--no-font-match', action='store_true',
        help='Disable font-size matching',
    )
    geometry.add_argument(
        '--no-shared-crop', action='store_true',
        help='Disable the document-wide common crop frame',
    )

    shadows = parser.add_argument_group('Gutter and edge shadows')
    shadows.add_argument(
        '--gutter-geometry', type=Path,
        help='Splitter JSON sidecar (detected next to the input by default)',
    )
    shadows.add_argument(
        '--require-gutter-geometry', action='store_true',
        help='Require a gutter geometry sidecar',
    )
    shadows.add_argument(
        '--remove-vertical-artifacts', action='store_true',
        help='Remove persistent vertical shadows outside detected text',
    )
    shadows.add_argument(
        '--remove-slanted-edge-artifacts', action='store_true',
        help='Remove slanted edge shadows while protecting detected text',
    )

    text = parser.add_argument_group('Text detection and contrast')
    text.add_argument(
        '--text-detector',
        choices=('legacy', 'strict', 'adaptive', 'sauvola', 'background',
                 'stroke-core'),
        default='stroke-core',
        help='Raw pixel detector used for text-line proposals',
    )
    text.add_argument(
        '--text-filter',
        choices=('off', 'neighbors', 'baseline', 'combined',
                 'tuned-baseline', 'tuned-neighbors', 'height-neighbors',
                 'height-neighbors-rescue'),
        default='height-neighbors',
        help='Spatial pixel filter before text-line grouping',
    )
    text.add_argument(
        '--tile-ems', type=float, default=4.0,
        help='Local white calibration cell size in document glyph heights '
             '(default: %(default)s)',
    )
    text.add_argument(
        '--no-text-contrast', dest='text_contrast', action='store_false',
        help='Disable text-aware contrast masking',
    )
    text.add_argument(
        '--text-feather-fonts', type=float, default=0.4,
        help='Gaussian feather sigma in output glyph heights '
             '(default: %(default)s)',
    )
    text.add_argument(
        '--text-black-cutoff', type=float, default=0.6,
        help='Normalized black cutoff in text (default: %(default)s)',
    )
    text.add_argument(
        '--text-white-cutoff', type=float, default=0.3,
        help='Normalized white cutoff in text (default: %(default)s)',
    )
    text.add_argument(
        '--white-cutoff', type=float, default=0.2,
        help='Normalized white cutoff outside text (default: %(default)s)',
    )
    text.add_argument(
        '--black-cutoff', type=float, default=1.0,
        help='Normalized black cutoff outside text (default: %(default)s)',
    )
    return parser


def _validate_cleaner_options(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    # Check raster and contrast settings before opening the source PDF.
    if args.dpi < 1:
        parser.error('--dpi must be positive')
    if not 1 <= args.output_dpi <= args.dpi:
        parser.error('--output-dpi must be between 1 and --dpi')
    if args.text_feather_fonts < 0 or not math.isfinite(
        args.text_feather_fonts
    ):
        parser.error('--text-feather-fonts must be nonnegative and finite')
    if not math.isfinite(args.tile_ems) or args.tile_ems <= 0:
        parser.error('--tile-ems must be positive and finite')
    if not 1 <= args.jpeg_quality <= 100:
        parser.error('--jpeg-quality must be 1..100')
    for name in (
        'white_cutoff', 'black_cutoff', 'text_white_cutoff',
        'text_black_cutoff',
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            option = name.replace('_', '-')
            parser.error(f'--{option} must be in [0,1]')
    if args.black_cutoff < args.white_cutoff:
        parser.error('--black-cutoff must be >= --white-cutoff')
    if args.text_black_cutoff < args.text_white_cutoff:
        parser.error('--text-black-cutoff must be >= --text-white-cutoff')
    if args.input.resolve() == args.output.resolve():
        parser.error('Input and output must differ')

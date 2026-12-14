"""Production orchestration of rotated spreads, gutter detection and cleanup.

The gutter JSON is mandatory and automatically passed to the cleaner.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run_module(module: str, *args: object) -> None:
    command = [
        sys.executable, '-m', f'scan_cleaner.{module}',
        *(str(arg) for arg in args),
    ]
    subprocess.run(command, check=True)


def process_pdf(
    input_path: str | Path,
    output_path: str | Path,
    *,
    turns: int = 0,
    workdir: str | Path | None = None,
    processing_dpi: int = 320,
    output_dpi: int = 200,
) -> Path:
    """Clean a PDF of two-page book spreads.

    Parameters
    ----------
    input_path : str or pathlib.Path
        Source PDF containing one book spread per PDF page.
    output_path : str or pathlib.Path
        Destination for the cleaned half-letter PDF.
    turns : int, optional
        Clockwise quarter turns to apply before splitting, from -3 to 3.
    workdir : str or pathlib.Path, optional
        Directory for intermediate files. Defaults to ``<output_stem>_work``
        alongside the output PDF.
    processing_dpi : int, optional
        Cleanup raster resolution. Defaults to 320.
    output_dpi : int, optional
        Embedded image resolution. Defaults to 200 and must be at most
        `processing_dpi`.

    Returns
    -------
    pathlib.Path
        Absolute path to the cleaned PDF.
    """
    source = Path(input_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == output:
        raise ValueError('Input and output PDFs must be different')
    if turns not in (-3, -2, -1, 0, 1, 2, 3):
        raise ValueError('turns must be between -3 and 3')
    if not 1 <= output_dpi <= processing_dpi:
        raise ValueError('Require 1 <= output_dpi <= processing_dpi')
    output.parent.mkdir(parents=True, exist_ok=True)
    work = (
        Path(workdir).expanduser().resolve() if workdir is not None
        else output.parent / f'{output.stem}_work'
    )
    work.mkdir(parents=True, exist_ok=True)
    if turns:
        upright = work / 'upright.pdf'
        _run_module(
            'rotate_pdf', source, '--turns', turns, '--output', upright,
        )
    else:
        upright = source
    split = work / 'split_with_gutter.pdf'
    _run_module('split_book_spreads', upright, split)
    # The coordinates refer to the split PDF before deskew and cropping.
    sidecar = split.with_suffix('.gutter.json')
    if not sidecar.is_file():
        raise FileNotFoundError(
            f'Gutter geometry missing after splitting: {sidecar}',
        )
    _run_module(
        'clean_scanned_pdf', split, output, '--dpi', processing_dpi,
        '--output-dpi', output_dpi, '--remove-slanted-edge-artifacts',
        '--require-gutter-geometry', '--gutter-geometry', sidecar,
    )
    return output

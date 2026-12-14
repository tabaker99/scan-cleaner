# Scan Cleaner

Scan Cleaner turns PDFs of two-page book scans into individual **5.5 × 8.5 inch**
pages. It finds the split near the book spine, deskews the pages, reduces gutter
and edge shadows, and adjusts background and text contrast.

Each input PDF page should contain one spread with the two book pages
side by side. The output is a grayscale, image-only PDF. Vector graphics are
rasterized, and searchable text layers are discarded.

## Install

Python 3.10 or newer is required. From the project directory, run this in your
Python environment.

```sh
python -m pip install .
```

## Clean a PDF

Run the cleaner on upright landscape spreads.

```sh
scan-cleaner scans.pdf cleaned.pdf
```

If a spread needs a 90° clockwise turn to become upright, add `--turns 1`. Use
`--turns -1` for counterclockwise rotation or `--turns 2` for a half turn.

| Option | Default | Effect |
| --- | --- | --- |
| `--turns` | `0` | Apply clockwise quarter turns before splitting. |
| `--processing-dpi` | `320` | Set the resolution used during cleanup. |
| `--output-dpi` | `200` | Set the embedded image resolution. This must be at most the processing DPI. |
| `--workdir` | `<output_stem>_work/` beside the output PDF | Choose where to keep intermediate files. |

Set `--output-dpi 320` to keep the embedded images at 320 DPI.

```sh
python -m scan_cleaner scans.pdf cleaned.pdf --output-dpi 320
```

With these paths, the pipeline writes `cleaned_work/split_with_gutter.pdf` and
`cleaned_work/split_with_gutter.gutter.json`. The JSON records gutter shadow
coordinates that the cleaning pass uses to protect detected text. Keep the two
files together if you plan to rerun that stage. For another run with rotation,
choose a fresh `--workdir` if the first run left an `upright.pdf` there.

## Run stages individually

Use `--dry-run` to inspect predicted split locations before writing a PDF.

```sh
python -m scan_cleaner.split_book_spreads scans.pdf pages.pdf --dry-run
```

Run the splitter again without `--dry-run` to write `pages.pdf` and its gutter
sidecar. Then run the cleaner on the resulting single-page PDF:

```sh
python -m scan_cleaner.clean_scanned_pdf pages.pdf cleaned.pdf --require-gutter-geometry
```

Use `--help` on either stage for options. The rotation stage is also available
as `python -m scan_cleaner.rotate_pdf`. Give it `--output upright.pdf` to keep
the source file intact.

## Python API

```python
from scan_cleaner import process_pdf

output_path = process_pdf("scans.pdf", "cleaned.pdf", output_dpi=300)
print(output_path)
```

`process_pdf` returns the absolute path to the cleaned PDF.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

- [`cli.py`](src/scan_cleaner/cli.py) and [`pipeline.py`](src/scan_cleaner/pipeline.py)
  expose the full workflow.
- [`rotate_pdf.py`](src/scan_cleaner/rotate_pdf.py) and
  [`split_book_spreads.py`](src/scan_cleaner/split_book_spreads.py) prepare
  individual pages.
- [`clean_scanned_pdf.py`](src/scan_cleaner/clean_scanned_pdf.py) runs the
  two-pass cleanup. [`_cleaner_options.py`](src/scan_cleaner/_cleaner_options.py)
  defines that stage's CLI.
- [`tests/`](tests/) contains package smoke tests and a cleanup regression test.

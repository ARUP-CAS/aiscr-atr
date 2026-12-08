# Test set

## Synthetic set (only the generator is in git)

`python samples/generate.py samples/generated` creates PDFs and images with exactly
known geometry: a born-digital page, rotation 90/180/270°, a CropBox different
from the MediaBox, a rotated and cropped page, `/UserUnit` 2, a scan, a mixed PDF
(text, scan, empty page), a 300 DPI PNG and a two-page TIFF.
`expected.json` lists page sizes and the position of a marker word for them.
The tests (`atr/tests/test_pdfium.py`) generate the set themselves.

For Czech characters the generator needs a font with diacritics (DejaVu Sans or
Liberation Sans, or a path in `ATR_TEST_FONT`); without it the Czech test is skipped.

## Real documents (outside git)

The folder `samples/corpus/` is in `.gitignore`. It is meant for the AMČR sample
for layout, routing and recognition: scanned reports, born-digital
PDFs, mixed PDFs, handwriting, tables, drawings and photographs, ideally with a manually
verified transcription. Source: the reference sample from
[aiscr-management#154](https://github.com/ARUP-CAS/aiscr-management/issues/154).

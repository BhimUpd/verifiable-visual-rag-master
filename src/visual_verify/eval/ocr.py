"""Tesseract OCR for the S7 eval harness. `ocr_slide` takes the real
pytesseract call as an injected `run_ocr`, so the word-extraction and
blank-filtering logic is tested without the tesseract-ocr binary; the
production wiring is `run_tesseract` at the bottom, untested here since it
needs the real binary this repo's test environment may not have.
"""

from collections.abc import Callable
from pathlib import Path

from visual_verify.eval.synthetic_pdf import OcrWord


def ocr_slide(image_path: Path, run_ocr: Callable[[Path], dict]) -> list[OcrWord]:
    """OCR one slide image into word boxes, in pixel coordinates.

    `run_ocr`'s return shape matches pytesseract's
    `image_to_data(image, output_type=Output.DICT)`: column-oriented dict
    with parallel `text`/`left`/`top`/`width`/`height` lists, one entry per
    candidate region including blank/whitespace-only ones, which are
    dropped here rather than becoming zero-content OcrWords that would
    later confuse span_boxes matching.
    """
    data = run_ocr(image_path)
    words = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        if not text:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(OcrWord(text=text, x0=float(x), y0=float(y), x1=float(x + w), y1=float(y + h)))
    return words


def run_tesseract(image_path: Path) -> dict:
    """The real pytesseract call. Untested here -- needs the tesseract-ocr
    OS binary, which uv cannot install (see CLAUDE.md's Commands section)."""
    from PIL import Image
    from pytesseract import Output, image_to_data

    return image_to_data(Image.open(image_path), output_type=Output.DICT)

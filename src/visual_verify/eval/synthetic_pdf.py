"""Assemble a searchable PDF from slide images and OCR'd word boxes, with
the words burned in as invisible text so the real ingest/ module (which
expects a PDF text layer, not a PNG) can run on a SlideVQA deck unmodified.

PIXEL coordinates throughout -- this is deliberately the one place in the
eval package that does NOT normalize to 0-1, because it produces the PDF
that ingest/ itself will later read and normalize, the same way it already
does for any other PDF. Normalizing here too would double-convert.

assemble_synthetic_pdf builds a ONE-page PDF (used directly by Phase 2a's
tests and any single-slide caller). assemble_deck_pdf builds a WHOLE DECK's
PDF, one page per slide, so ingest_pdf treats the deck as a single document
with one stable sha256 -- both share _add_page so there is exactly one
place that knows how to burn words onto a fitz page.
"""

from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class OcrWord:
    """One OCR'd word, in pixel coordinates against the source slide image."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class DeckSlide:
    """One slide of a deck: its image and its OCR'd words."""

    image_path: Path
    width_px: int
    height_px: int
    words: list[OcrWord]


def _add_page(
    doc: fitz.Document,
    image_path: Path,
    width_px: int,
    height_px: int,
    words: list[OcrWord],
) -> None:
    # Page built at 1 point == 1 pixel, so a word's pixel box IS its point
    # box on this page -- no scale factor to get backwards.
    page = doc.new_page(width=width_px, height=height_px)
    page.insert_image(fitz.Rect(0, 0, width_px, height_px), filename=str(image_path))
    for w in words:
        # insert_text places the BASELINE at the given point, and render_mode=3
        # is invisible text (drawn but not painted) -- the word sits behind the
        # image at its OCR position without adding visible duplicate glyphs.
        page.insert_text((w.x0, w.y1), w.text, fontsize=max(1.0, w.y1 - w.y0), render_mode=3)


def assemble_synthetic_pdf(
    image_path: Path,
    page_width_px: int,
    page_height_px: int,
    words: list[OcrWord],
    out_path: Path,
) -> None:
    doc = fitz.open()
    try:
        _add_page(doc, image_path, page_width_px, page_height_px, words)
        doc.save(out_path)
    finally:
        doc.close()


def assemble_deck_pdf(slides: list[DeckSlide], out_path: Path) -> None:
    """One PDF, one page per slide, in list order. Raises ValueError on an
    empty slide list -- an empty deck PDF is not a valid ingest input and
    silently producing a 0-page PDF would fail confusingly three steps later
    inside ingest_pdf rather than here, at the point the mistake was made.
    """
    if not slides:
        raise ValueError("assemble_deck_pdf requires at least one slide")
    doc = fitz.open()
    try:
        for slide in slides:
            _add_page(doc, slide.image_path, slide.width_px, slide.height_px, slide.words)
        doc.save(out_path)
    finally:
        doc.close()

"""Assembling a searchable PDF from a slide image plus OCR'd word boxes, by
burning the words in as invisible text (PyMuPDF render_mode=3) at their
pixel positions. This is what lets Phase 2b run the REAL, unmodified
ingest/ module on a SlideVQA deck: ingest expects a PDF with a text layer,
and SlideVQA ships neither a PDF nor a text layer, only PNGs.

Coordinates here are PIXELS, matching what an OCR engine reports and what
PyMuPDF's page geometry expects for a page built at width=image width,
height=image height -- there is no normalization in this module. Verified
against the real PyMuPDF round-trip, not a mock, per this repo's own
"verify coordinates against rendered ink, not arithmetic" rule.
"""

from pathlib import Path

import fitz
import pytest
from PIL import Image

from visual_verify.eval.synthetic_pdf import (
    DeckSlide,
    OcrWord,
    assemble_deck_pdf,
    assemble_synthetic_pdf,
)


def _make_slide_png(path: Path, width: int = 400, height: int = 300) -> None:
    Image.new("RGB", (width, height), color="white").save(path)


def test_assembled_pdf_page_size_matches_the_source_image(tmp_path: Path):
    image_path = tmp_path / "slide.png"
    _make_slide_png(image_path, width=400, height=300)
    out_path = tmp_path / "deck.pdf"

    assemble_synthetic_pdf(
        image_path, page_width_px=400, page_height_px=300, words=[], out_path=out_path
    )

    doc = fitz.open(out_path)
    page = doc[0]
    assert page.rect.width == 400
    assert page.rect.height == 300
    doc.close()


def test_assembled_pdf_text_layer_reads_back_the_ocr_words(tmp_path: Path):
    image_path = tmp_path / "slide.png"
    _make_slide_png(image_path, width=400, height=300)
    out_path = tmp_path / "deck.pdf"
    words = [
        OcrWord(text="Revenue", x0=20.0, y0=40.0, x1=100.0, y1=60.0),
        OcrWord(text="grew", x0=110.0, y0=40.0, x1=150.0, y1=60.0),
    ]

    assemble_synthetic_pdf(
        image_path, page_width_px=400, page_height_px=300, words=words, out_path=out_path
    )

    doc = fitz.open(out_path)
    text = doc[0].get_text()
    doc.close()
    assert "Revenue" in text
    assert "grew" in text


def test_assembled_pdf_words_land_at_their_pixel_position(tmp_path: Path):
    """The coordinate check this module exists for: a word's TEXT LAYER box,
    read back from the assembled PDF, must be near where the OCR word said it
    was -- not at the origin, not flipped, not scaled by the wrong factor."""
    image_path = tmp_path / "slide.png"
    _make_slide_png(image_path, width=400, height=300)
    out_path = tmp_path / "deck.pdf"
    words = [OcrWord(text="Revenue", x0=20.0, y0=40.0, x1=100.0, y1=60.0)]

    assemble_synthetic_pdf(
        image_path, page_width_px=400, page_height_px=300, words=words, out_path=out_path
    )

    doc = fitz.open(out_path)
    found = doc[0].get_text("words")  # list of (x0, y0, x1, y1, word, block, line, word_no)
    doc.close()
    revenue = [w for w in found if w[4] == "Revenue"]
    assert len(revenue) == 1
    x0, y0, x1, y1, _, _, _, _ = revenue[0]
    # A real run of this exact assembly (author-verified) produced
    # x0=20.0, y0=38.5 -- these ranges are tight enough that a full
    # transposition or an inverted y-axis would fail them, but tolerant of
    # PyMuPDF version differences in baseline/ascent metrics.
    assert 10 <= x0 <= 30
    assert 30 <= y0 <= 65


def test_assemble_synthetic_pdf_handles_zero_words(tmp_path: Path):
    image_path = tmp_path / "slide.png"
    _make_slide_png(image_path)
    out_path = tmp_path / "deck.pdf"

    assemble_synthetic_pdf(
        image_path, page_width_px=400, page_height_px=300, words=[], out_path=out_path
    )

    doc = fitz.open(out_path)
    assert doc[0].get_text().strip() == ""
    doc.close()


def test_assemble_synthetic_pdf_closes_the_document_even_if_insert_fails(tmp_path: Path):
    """A missing/corrupt image must not leak a fitz.Document -- the function
    should raise (not swallow the error) but still clean up."""
    missing_image = tmp_path / "does_not_exist.png"
    out_path = tmp_path / "deck.pdf"

    with pytest.raises(Exception):  # noqa: B017 - any fitz-raised error is fine here
        assemble_synthetic_pdf(
            missing_image, page_width_px=400, page_height_px=300, words=[], out_path=out_path
        )
    # No direct way to assert a fitz.Document was closed from outside; this test
    # exists to confirm the function still RAISES (doesn't swallow the error)
    # rather than to prove the close() ran, which try/finally guarantees by
    # construction once the raise path is confirmed to reach it.


def test_assemble_deck_pdf_produces_one_page_per_slide(tmp_path: Path):
    slide_paths = [tmp_path / f"slide{i}.png" for i in range(3)]
    for p in slide_paths:
        _make_slide_png(p, width=400, height=300)
    out_path = tmp_path / "deck.pdf"
    slides = [DeckSlide(image_path=p, width_px=400, height_px=300, words=[]) for p in slide_paths]

    assemble_deck_pdf(slides, out_path)

    doc = fitz.open(out_path)
    assert doc.page_count == 3
    for page in doc:
        assert page.rect.width == 400
        assert page.rect.height == 300
    doc.close()


def test_assemble_deck_pdf_each_pages_words_land_on_the_right_page(tmp_path: Path):
    """The regression this test exists for: a naive multi-page assembler that
    accidentally reused one page object, or wrote every deck's words onto
    page 0, would still pass test_assemble_deck_pdf_produces_one_page_per_slide
    (page COUNT would be right) while being completely wrong."""
    slide_paths = [tmp_path / "slide0.png", tmp_path / "slide1.png"]
    for p in slide_paths:
        _make_slide_png(p, width=400, height=300)
    out_path = tmp_path / "deck.pdf"
    slides = [
        DeckSlide(
            image_path=slide_paths[0],
            width_px=400,
            height_px=300,
            words=[OcrWord(text="FirstSlideWord", x0=20.0, y0=40.0, x1=150.0, y1=60.0)],
        ),
        DeckSlide(
            image_path=slide_paths[1],
            width_px=400,
            height_px=300,
            words=[OcrWord(text="SecondSlideWord", x0=20.0, y0=40.0, x1=160.0, y1=60.0)],
        ),
    ]

    assemble_deck_pdf(slides, out_path)

    doc = fitz.open(out_path)
    assert "FirstSlideWord" in doc[0].get_text()
    assert "SecondSlideWord" not in doc[0].get_text()
    assert "SecondSlideWord" in doc[1].get_text()
    assert "FirstSlideWord" not in doc[1].get_text()
    doc.close()


def test_assemble_deck_pdf_rejects_an_empty_slide_list(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError):
        assemble_deck_pdf([], tmp_path / "deck.pdf")

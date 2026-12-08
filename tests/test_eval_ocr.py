"""ocr_slide() takes the actual pytesseract call as an injected callable, so
this is testable against a hand-built image_to_data-shaped dict -- no
tesseract-ocr binary needed to run this test file.
"""

from pathlib import Path

from visual_verify.eval.ocr import ocr_slide
from visual_verify.eval.synthetic_pdf import OcrWord


def _image_to_data_result(rows: list[tuple[str, int, int, int, int]]) -> dict:
    """rows: (text, left, top, width, height). Mirrors pytesseract's
    image_to_data(output_type=Output.DICT) column-oriented shape."""
    return {
        "text": [r[0] for r in rows],
        "left": [r[1] for r in rows],
        "top": [r[2] for r in rows],
        "width": [r[3] for r in rows],
        "height": [r[4] for r in rows],
    }


def test_ocr_slide_returns_one_ocrword_per_detected_word(tmp_path: Path):
    data = _image_to_data_result([("Revenue", 20, 40, 80, 20), ("grew", 110, 40, 40, 20)])

    words = ocr_slide(tmp_path / "slide.png", run_ocr=lambda _path: data)

    assert words == [
        OcrWord(text="Revenue", x0=20.0, y0=40.0, x1=100.0, y1=60.0),
        OcrWord(text="grew", x0=110.0, y0=40.0, x1=150.0, y1=60.0),
    ]


def test_ocr_slide_drops_blank_detections(tmp_path: Path):
    """Tesseract's image_to_data includes a row per candidate region,
    including whitespace/low-confidence blanks with an empty or
    whitespace-only text field -- these must not become empty OcrWords."""
    data = _image_to_data_result(
        [("Revenue", 20, 40, 80, 20), ("", 5, 5, 1, 1), ("   ", 6, 6, 1, 1)]
    )

    words = ocr_slide(tmp_path / "slide.png", run_ocr=lambda _path: data)

    assert words == [OcrWord(text="Revenue", x0=20.0, y0=40.0, x1=100.0, y1=60.0)]


def test_ocr_slide_on_a_blank_page():
    data = _image_to_data_result([])

    assert ocr_slide(Path("slide.png"), run_ocr=lambda _path: data) == []

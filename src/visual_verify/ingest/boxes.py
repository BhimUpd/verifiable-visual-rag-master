"""Candidate box extraction: the foundation everything downstream stands on.

Boxes are stored at WORD granularity with their block/line/word indices, plus
table cells. Coarser granularities (line, block, span) are derived by grouping
at query time, never stored. This is what lets S4 retune which candidate set
snap-to-box ranks without re-ingesting, and lets S7 union the words covering an
arbitrary answer substring to build a gold box.

COORDINATE HANDLING, THE THING TO GET RIGHT:
page.rect and get_pixmap() both use DISPLAYED space, and that is the space every
stored box is normalized against. The two sources of boxes do NOT agree about
which space they hand back, and neither raises if you get it wrong:

  - get_text("words") returns UNROTATED text space. On a /Rotate 90 page its
    coordinates are byte-identical to the unrotated page's. These must be
    multiplied by page.rotation_matrix (the identity when unrotated).
  - find_tables() returns DISPLAYED space already. Multiplying these by
    rotation_matrix rotates them a second time and puts every cell off-page.

Both were verified empirically on PyMuPDF 1.28; see the per-call-site comments.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import fitz

logger = logging.getLogger(__name__)

BoxKind = Literal["word", "table_cell", "line", "block", "span"]


@dataclass(frozen=True)
class BoxRecord:
    """One candidate box, normalized to 0-1 against the displayed page rect."""

    kind: BoxKind
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_no: int = -1
    line_no: int = -1
    word_no: int = -1

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """The box as a plain tuple, matching contracts.BBox."""
        return (self.x0, self.y0, self.x1, self.y1)


def word_boxes(boxes: list[BoxRecord]) -> list[BoxRecord]:
    """Only the word boxes.

    Table cells carry block_no/line_no/word_no of -1. Grouping a mixed list by
    those fields would collapse every cell on the page into one fabricated
    "line". Any consumer that groups by hierarchy must filter through here first.
    """
    return [b for b in boxes if b.kind == "word"]


def _normalize(rect: fitz.Rect, page: fitz.Page) -> tuple[float, float, float, float] | None:
    """Normalize an already-DISPLAYED-space rect to 0-1 against page.rect.

    Callers are responsible for getting their rect into displayed space first;
    the two sources disagree about this and each call site says which it is.

    Returns None for degenerate boxes, which are dropped rather than stored.
    """
    r = fitz.Rect(rect)
    r.normalize()  # rotation can invert x0/x1 or y0/y1

    w, h = page.rect.width, page.rect.height
    if w <= 0 or h <= 0:
        raise ValueError(f"page {page.number} has non-positive rect {page.rect}")

    x0 = min(max(r.x0 / w, 0.0), 1.0)
    y0 = min(max(r.y0 / h, 0.0), 1.0)
    x1 = min(max(r.x1 / w, 0.0), 1.0)
    y1 = min(max(r.y1 / h, 0.0), 1.0)

    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _word_boxes(page: fitz.Page) -> list[BoxRecord]:
    out: list[BoxRecord] = []
    for x0, y0, x1, y1, word, block_no, line_no, word_no in page.get_text("words"):
        if not word.strip():
            continue
        # Words come back in UNROTATED text space, so map them into displayed
        # space. On an unrotated page rotation_matrix is the identity.
        norm = _normalize(fitz.Rect(x0, y0, x1, y1) * page.rotation_matrix, page)
        if norm is None:
            continue
        nx0, ny0, nx1, ny1 = norm
        out.append(
            BoxRecord(
                kind="word",
                x0=nx0,
                y0=ny0,
                x1=nx1,
                y1=ny1,
                text=word,
                block_no=block_no,
                line_no=line_no,
                word_no=word_no,
            )
        )
    return out


def _table_cell_boxes(page: fitz.Page) -> list[BoxRecord]:
    """Table cells give snap-to-box a candidate granularity words cannot express.

    find_tables is best-effort: a page with no ruled table yields nothing, and a
    malformed table must not abort the whole ingest.
    """
    out: list[BoxRecord] = []
    try:
        finder = page.find_tables()
        for table in finder.tables:
            for cell in table.cells:
                if cell is None:
                    continue
                # VERIFIED ON PyMuPDF 1.28: unlike get_text("words"),
                # find_tables already returns DISPLAYED-space coordinates. On a
                # /Rotate 90 page a cell comes back as (602, 72, 632, 192) while
                # the same page's words are still unrotated. Applying
                # rotation_matrix here would rotate them a second time.
                norm = _normalize(fitz.Rect(cell), page)
                if norm is None:
                    continue
                x0, y0, x1, y1 = norm
                out.append(BoxRecord(kind="table_cell", x0=x0, y0=y0, x1=x1, y1=y1, text=""))
    except Exception:
        # Broad on purpose: PyMuPDF's table API is undocumented enough that
        # narrowing would be guesswork. But log loudly — silently yielding zero
        # cells on every page would surface much later as degraded retrieval and
        # be misattributed to the model.
        logger.warning("find_tables failed on page %s", page.number, exc_info=True)
        return []
    return out


def _ocr_word_boxes(
    image_path: Path,
    width_px: int,
    height_px: int,
    run_ocr: Callable[[Path], dict],
) -> list[BoxRecord]:
    """Word boxes from Tesseract, for a page with no PyMuPDF text layer.

    run_ocr's return shape matches pytesseract's image_to_data(image,
    output_type=Output.DICT): column-oriented dict with parallel
    text/left/top/width/height/block_num/line_num/word_num lists. Blank
    detections are dropped -- Tesseract returns one entry per candidate
    region including whitespace-only ones.

    Coordinates are pixel-space against the rendered PNG (image_path is
    already in displayed orientation, so no rotation_matrix is needed --
    unlike _word_boxes, which reads unrotated PDF text space).
    """
    data = run_ocr(image_path)
    out: list[BoxRecord] = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        if not text:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        x0 = min(max(x / width_px, 0.0), 1.0)
        y0 = min(max(y / height_px, 0.0), 1.0)
        x1 = min(max((x + w) / width_px, 0.0), 1.0)
        y1 = min(max((y + h) / height_px, 0.0), 1.0)
        if x1 <= x0 or y1 <= y0:
            continue
        out.append(
            BoxRecord(
                kind="word",
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=text,
                block_no=data["block_num"][i],
                line_no=data["line_num"][i],
                word_no=data["word_num"][i],
            )
        )
    return out


def _run_tesseract(image_path: Path) -> dict:
    """The real pytesseract call. Imported lazily so ingest stays importable
    without the `eval` extra; only a document that actually needs OCR
    touches this import."""
    from PIL import Image
    from pytesseract import Output, image_to_data

    return image_to_data(Image.open(image_path), output_type=Output.DICT)


def extract_boxes(
    page: fitz.Page,
    image_path: Path | None = None,
    width_px: int | None = None,
    height_px: int | None = None,
) -> list[BoxRecord]:
    """All candidate boxes for one page: words first, then table cells.

    Falls back to OCR for word boxes when the page has no extractable text
    layer at all -- a scanned page -- and the caller supplied the rendered
    image's path and pixel dimensions. Without those, a no-text page yields
    no word boxes, same as before OCR fallback existed. Table cells are
    unaffected either way; find_tables works from the PDF's vector content,
    not the text layer.
    """
    words = _word_boxes(page)
    if not words and image_path is not None and width_px is not None and height_px is not None:
        words = _ocr_word_boxes(image_path, width_px, height_px, _run_tesseract)
    return words + _table_cell_boxes(page)

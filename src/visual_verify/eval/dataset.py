"""Deck-pool selection and gold-box derivation for the S7 SlideVQA eval.

Deliberately narrow: this module does NOT download anything, run OCR, touch
Qdrant, or call the ingest pipeline. Those live in Phase 2b's orchestration
layer. What's here is pure and testable with hand-built data, matching the
approach eval/harness.py and eval/metrics.py already took in Phase 1.
"""

from visual_verify.contracts import BBox
from visual_verify.derive import span_boxes
from visual_verify.ingest.boxes import BoxRecord


def select_deck_pool(questions_by_deck: dict[str, list], n_decks: int) -> list[str]:
    """The N deck names with the most attached questions.

    Sorted by question count descending, then by deck name ascending as a
    tiebreak -- without a deterministic tiebreak, two decks with equal counts
    could swap order between runs depending on dict iteration order, and the
    S7 design's Section 1 explicitly picks by question count to maximize
    questions scored per hour of GPU embedding time, a choice that only holds
    if the pool is reproducible run to run.
    """
    ranked = sorted(questions_by_deck.items(), key=lambda item: (-len(item[1]), item[0]))
    return [deck_name for deck_name, _ in ranked[:n_decks]]


def derive_gold_box(reference_answer: str, boxes: list[BoxRecord]) -> BBox | None:
    """The gold region for `reference_answer`, or None if it isn't on the page.

    S7 design Section 3: no manual annotation, the gold box is whatever
    span_boxes finds when the reference answer is searched against the
    deck's OCR'd text layer. span_boxes returns ONE BoxRecord PER LINE a
    match spans, never a merged rectangle (derive.py's own docstring warns
    that unioning wrong sweeps in 5.7x the true ink area on a two-line
    fixture) -- but a single gold_bbox field needs one rectangle, so this
    function does the union itself, over the (usually one, occasionally
    several) boxes span_boxes actually returns.
    """
    matched = span_boxes(boxes, reference_answer)
    if not matched:
        return None
    x0 = min(b.x0 for b in matched)
    y0 = min(b.y0 for b in matched)
    x1 = max(b.x1 for b in matched)
    y1 = max(b.y1 for b in matched)
    return (x0, y0, x1, y1)

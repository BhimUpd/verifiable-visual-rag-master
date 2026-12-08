"""Deck-pool selection and gold-box derivation. Pure functions, no I/O,
no network -- the HuggingFace download and OCR wiring that PRODUCE this
function's inputs are Phase 2b's job, not this module's.
"""

import pytest

from visual_verify.eval.dataset import derive_gold_box, select_deck_pool
from visual_verify.ingest.boxes import BoxRecord


def test_select_deck_pool_takes_the_decks_with_the_most_questions():
    # deck_name -> list of question rows (only the count matters here)
    questions_by_deck = {
        "deck_a": [{}, {}, {}],  # 3 questions
        "deck_b": [{}, {}, {}, {}, {}],  # 5 questions
        "deck_c": [{}],  # 1 question
    }

    pool = select_deck_pool(questions_by_deck, n_decks=2)

    assert pool == ["deck_b", "deck_a"]


def test_select_deck_pool_ties_break_by_deck_name_for_reproducibility():
    questions_by_deck = {
        "zebra": [{}, {}],
        "apple": [{}, {}],
    }

    pool = select_deck_pool(questions_by_deck, n_decks=1)

    assert pool == ["apple"]


def test_select_deck_pool_returns_fewer_decks_than_requested_if_that_is_all_there_is():
    pool = select_deck_pool({"only_deck": [{}]}, n_decks=20)

    assert pool == ["only_deck"]


def test_select_deck_pool_on_empty_input():
    assert select_deck_pool({}, n_decks=15) == []


def _word_boxes(words: list[str], y0: float = 0.1, y1: float = 0.15) -> list[BoxRecord]:
    return [
        BoxRecord(
            kind="word",
            x0=0.1 + i * 0.1,
            y0=y0,
            x1=0.2 + i * 0.1,
            y1=y1,
            text=w,
            block_no=0,
            line_no=0,
            word_no=i,
        )
        for i, w in enumerate(words)
    ]


def test_derive_gold_box_finds_the_answer_span():
    boxes = _word_boxes(["Revenue", "grew", "42", "percent"])

    gold = derive_gold_box("42 percent", boxes)

    # "42 percent" is words 2-3, i.e. x in [0.3, 0.5). pytest.approx absorbs
    # the float noise from 0.1 + i * 0.1 (0.30000000000000004, not 0.3).
    assert gold == pytest.approx((0.3, 0.1, 0.5, 0.15))


def test_derive_gold_box_is_none_when_the_answer_is_not_on_the_page():
    boxes = _word_boxes(["Revenue", "grew", "42", "percent"])

    assert derive_gold_box("total loss", boxes) is None


def test_derive_gold_box_unions_a_match_that_spans_multiple_lines():
    line_one = _word_boxes(["Revenue", "grew"], y0=0.1, y1=0.15)
    line_two = [
        BoxRecord(
            kind="word",
            x0=0.1,
            y0=0.2,
            x1=0.2,
            y1=0.25,
            text="42",
            block_no=0,
            line_no=1,
            word_no=0,
        ),
    ]

    gold = derive_gold_box("grew 42", line_one + line_two)

    # span_boxes returns one box per line, unioned only over the matched
    # words on that line: line one contributes just "grew" (x in
    # [0.2, 0.30000000000000004]), line two just "42" (x in [0.1, 0.2]).
    # derive_gold_box must union across both lines, not just take the
    # first, or a wrapped answer gets a truncated gold box.
    assert gold == pytest.approx((0.1, 0.1, 0.3, 0.25))

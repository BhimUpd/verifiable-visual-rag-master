"""HuggingFace SlideVQA access. The real network call (load_slidevqa_rows) is
a thin, deliberately unverified wrapper -- everything that CAN be tested
without a token or a network connection is.
"""

from pathlib import Path

from visual_verify.eval.hf_client import (
    fetch_questions_by_deck,
    save_deck_images,
    take_first_n_decks,
)


def test_fetch_questions_by_deck_groups_rows_by_deck_name():
    rows = [
        {"deck_name": "deck_a", "question": "q1"},
        {"deck_name": "deck_b", "question": "q2"},
        {"deck_name": "deck_a", "question": "q3"},
    ]

    grouped = fetch_questions_by_deck(rows)

    assert grouped == {
        "deck_a": [
            {"deck_name": "deck_a", "question": "q1"},
            {"deck_name": "deck_a", "question": "q3"},
        ],
        "deck_b": [{"deck_name": "deck_b", "question": "q2"}],
    }


def test_fetch_questions_by_deck_on_empty_input():
    assert fetch_questions_by_deck([]) == {}


def test_save_deck_images_saves_each_page_in_order(tmp_path: Path):
    from PIL import Image

    row = {
        "deck_name": "deck_a",
        "page_1": Image.new("RGB", (10, 10), color="red"),
        "page_2": Image.new("RGB", (10, 10), color="blue"),
    }

    paths = save_deck_images(row, tmp_path)

    assert paths == [tmp_path / "000.png", tmp_path / "001.png"]
    assert Image.open(paths[0]).getpixel((0, 0)) == (255, 0, 0)
    assert Image.open(paths[1]).getpixel((0, 0)) == (0, 0, 255)


def test_save_deck_images_sorts_pages_numerically_not_lexically(tmp_path: Path):
    """page_10 must sort after page_9, not before it (lexical '10' < '9')."""
    from PIL import Image

    row = {f"page_{i}": Image.new("RGB", (5, 5), color="green") for i in [1, 2, 10, 9]}

    paths = save_deck_images(row, tmp_path)

    assert paths == [tmp_path / f"{i:03d}.png" for i in range(4)]


def test_save_deck_images_skips_a_file_already_on_disk(tmp_path: Path):
    from PIL import Image

    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "000.png").write_bytes(b"already here, not a real png")
    row = {"page_1": Image.new("RGB", (5, 5), color="red")}

    paths = save_deck_images(row, tmp_path)

    assert paths == [tmp_path / "000.png"]
    assert paths[0].read_bytes() == b"already here, not a real png"  # untouched


def test_take_first_n_decks_stops_after_the_nth_distinct_deck():
    rows = [
        {"deck_name": "deck_a", "q": 1},
        {"deck_name": "deck_a", "q": 2},
        {"deck_name": "deck_b", "q": 3},
        {"deck_name": "deck_c", "q": 4},  # must never be reached for n_decks=2
    ]

    result = take_first_n_decks(iter(rows), n_decks=2)

    assert result == {
        "deck_a": [{"deck_name": "deck_a", "q": 1}, {"deck_name": "deck_a", "q": 2}],
        "deck_b": [{"deck_name": "deck_b", "q": 3}],
    }


def test_take_first_n_decks_does_not_consume_the_iterator_past_what_it_needs():
    """The bounded-read guarantee, proven directly: wrap the row source so
    every access is counted, and confirm rows belonging to a deck AFTER the
    cutoff are never pulled from the underlying iterator at all."""
    pulled = []

    def row_source():
        for row in [
            {"deck_name": "deck_a", "q": 1},
            {"deck_name": "deck_b", "q": 2},
            {"deck_name": "deck_c", "q": 3},  # must never be pulled for n_decks=2
            {"deck_name": "deck_c", "q": 4},
        ]:
            pulled.append(row)
            yield row

    take_first_n_decks(row_source(), n_decks=2)

    assert len(pulled) == 3  # deck_a's row, deck_b's row, and the ONE deck_c
    # row that had to be pulled to discover deck_c is a NEW (3rd) deck --
    # the loop cannot know a deck has started without reading its first row,
    # but it must stop immediately after, never reading deck_c's 2nd row.
    assert pulled[-1]["deck_name"] == "deck_c"


def test_take_first_n_decks_returns_everything_if_fewer_decks_exist_than_requested():
    rows = [{"deck_name": "deck_a", "q": 1}, {"deck_name": "deck_b", "q": 2}]

    result = take_first_n_decks(iter(rows), n_decks=10)

    assert result == {
        "deck_a": [{"deck_name": "deck_a", "q": 1}],
        "deck_b": [{"deck_name": "deck_b", "q": 2}],
    }


def test_take_first_n_decks_on_empty_input():
    assert take_first_n_decks(iter([]), n_decks=5) == {}

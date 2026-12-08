"""Per-deck progress tracking so `vvrag eval prepare` (Phase 2b) can resume
after a crash without re-downloading, re-OCRing, or re-embedding a deck
that already finished a stage. One JSON sidecar file per deck directory.
"""

from pathlib import Path

import pytest

from visual_verify.eval.progress import (
    STAGES,
    DeckProgress,
    ProgressMismatch,
    load_progress,
    save_progress,
)


def test_load_progress_on_a_fresh_deck_directory_is_pending(tmp_path: Path):
    progress = load_progress(tmp_path, "deck_a")

    assert progress == DeckProgress(deck_name="deck_a", stage="pending")


def test_save_and_load_round_trips_the_stage(tmp_path: Path):
    save_progress(tmp_path, DeckProgress(deck_name="deck_a", stage="ocr_done"))

    loaded = load_progress(tmp_path, "deck_a")

    assert loaded.stage == "ocr_done"


def test_save_progress_creates_the_deck_directory_if_missing(tmp_path: Path):
    deck_dir = tmp_path / "deck_a"
    assert not deck_dir.exists()

    save_progress(deck_dir, DeckProgress(deck_name="deck_a", stage="downloaded"))

    assert deck_dir.exists()
    assert load_progress(deck_dir, "deck_a").stage == "downloaded"


def test_stages_are_ordered_pending_through_embedded():
    # Phase 2b's orchestrator skips a deck already at "embedded" and resumes
    # a deck stuck partway through; both depend on this exact ordering.
    assert STAGES == ("pending", "downloaded", "ocr_done", "pdf_done", "ingested", "embedded")


def test_save_progress_leaves_no_temp_file_behind(tmp_path: Path):
    save_progress(tmp_path, DeckProgress(deck_name="deck_a", stage="ocr_done"))

    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == []


def test_load_progress_raises_on_a_deck_name_mismatch(tmp_path: Path):
    save_progress(tmp_path, DeckProgress(deck_name="deck_a", stage="ocr_done"))

    with pytest.raises(ProgressMismatch):
        load_progress(tmp_path, "deck_b")


def test_save_progress_overwrites_an_earlier_stage_for_the_same_deck(tmp_path: Path):
    save_progress(tmp_path, DeckProgress(deck_name="deck_a", stage="downloaded"))
    save_progress(tmp_path, DeckProgress(deck_name="deck_a", stage="pdf_done"))

    assert load_progress(tmp_path, "deck_a").stage == "pdf_done"

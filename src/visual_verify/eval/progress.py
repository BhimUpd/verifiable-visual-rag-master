"""Per-deck resumability for Phase 2b's prepare step: one JSON sidecar file
per deck directory, tracking how far that deck got. A crash mid-OCR on deck
12 of 18 must not lose the download/OCR/PDF/ingest/embed work already
committed for decks 1-11 -- re-running prepare reads each deck's stage and
skips ahead, mirroring ingest/sink.py's per-page checkpoint() pattern scaled
to per-deck-per-stage.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Stage = Literal["pending", "downloaded", "ocr_done", "pdf_done", "ingested", "embedded"]

STAGES: tuple[Stage, ...] = (
    "pending",
    "downloaded",
    "ocr_done",
    "pdf_done",
    "ingested",
    "embedded",
)


@dataclass(frozen=True)
class DeckProgress:
    deck_name: str
    stage: Stage = "pending"


class ProgressMismatch(RuntimeError):
    """The sidecar file's deck_name does not match the one the caller asked for."""


def _progress_path(deck_dir: Path) -> Path:
    return deck_dir / ".progress.json"


def load_progress(deck_dir: Path, deck_name: str) -> DeckProgress:
    path = _progress_path(deck_dir)
    if not path.exists():
        return DeckProgress(deck_name=deck_name)
    loaded = DeckProgress(**json.loads(path.read_text()))
    if loaded.deck_name != deck_name:
        raise ProgressMismatch(
            f"{path} holds progress for {loaded.deck_name!r}, but {deck_name!r} was asked for"
        )
    return loaded


def save_progress(deck_dir: Path, progress: DeckProgress) -> None:
    deck_dir.mkdir(parents=True, exist_ok=True)
    path = _progress_path(deck_dir)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(asdict(progress)))
    os.replace(tmp_path, path)

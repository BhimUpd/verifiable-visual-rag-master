"""HuggingFace SlideVQA access for the S7 eval harness's Phase 2b prepare
step. `fetch_questions_by_deck` and `save_deck_images` take their I/O as
plain data (no injected network callable -- see below) and are fully
tested; `load_slidevqa_rows` is the real network call and is NOT covered by
this repo's test suite, which has no network access and no HuggingFace
token.

Real SlideVQA rows embed each deck's 20 slides directly as PIL Image
objects under keys `page_1` .. `page_20`, already fetched by HuggingFace
itself -- there is no `image_urls` field and no separate image download
step needed.
"""

from collections.abc import Iterable
from pathlib import Path


def fetch_questions_by_deck(rows: Iterable[dict]) -> dict[str, list[dict]]:
    """Group SlideVQA QA rows by `deck_name`. Feeds select_deck_pool directly."""
    by_deck: dict[str, list[dict]] = {}
    for row in rows:
        by_deck.setdefault(row["deck_name"], []).append(row)
    return by_deck


def take_first_n_decks(rows: Iterable[dict], n_decks: int) -> dict[str, list[dict]]:
    """The first n_decks distinct decks encountered in `rows`, with every
    question row belonging to each kept deck.

    Reads a BOUNDED prefix of the stream, not the whole dataset: SlideVQA's
    rows are grouped contiguously by deck (verified live -- no interleaving,
    no deck reappearing after its group ends), so stopping as soon as the
    (n_decks + 1)-th distinct deck_name is seen means every row after that
    point, including all its embedded images, is never read or decoded.

    Deliberately NOT "the N decks with the most questions" (which
    select_deck_pool computes, and which a prior version of this code used)
    -- ranking by count requires seeing every deck's total first, which
    means reading the entire ~10,617-row split regardless of n_decks. That
    full scan is what OOM'd a real machine: retaining every row's 20
    embedded images just to compute a count this project doesn't need at
    smoke-test scale. Taking decks in stream order is a deliberate,
    documented trade of "guaranteed maximum question density" for "bounded,
    correct, and actually runnable on real hardware."
    """
    by_deck: dict[str, list[dict]] = {}
    for row in rows:
        name = row["deck_name"]
        if name not in by_deck:
            if len(by_deck) >= n_decks:
                break
            by_deck[name] = []
        by_deck[name].append(row)
    return by_deck


def save_deck_images(row: dict, dest_dir: Path) -> list[Path]:
    """Save one deck's embedded slide images (`row["page_1"]` .. `row["page_N"]`,
    real SlideVQA rows carry them as PIL Images already fetched by
    HuggingFace, NOT as URLs needing a download) to `dest_dir` as `000.png`,
    `001.png`, ..., skipping a file already present -- the same skip-if-exists
    resumability the old URL-download version had, now applied to a save
    instead of a fetch.
    """
    page_keys = sorted(
        (k for k in row if k.startswith("page_")),
        key=lambda k: int(k.split("_")[1]),
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, key in enumerate(page_keys):
        path = dest_dir / f"{i:03d}.png"
        if not path.exists():
            row[key].save(path)
        paths.append(path)
    return paths


def load_slidevqa_rows(token: str) -> Iterable[dict]:
    """The real HuggingFace fetch. Untested here -- needs a live token and
    network access this repo's test suite deliberately has neither of.

    streaming=True is load-bearing, not a speed optimization: every row in
    this split embeds 20 full-resolution slide images, so a non-streaming
    load_dataset() materializes the WHOLE ~10,600-row split (every deck's
    every image) into a local Arrow cache before returning anything -- far
    larger on disk than the 10.9GB of source parquet, and it exhausted this
    machine's disk mid-run (OSError: No space left on device) even though
    only one deck's worth of images was ever going to be used. Streaming
    reads rows lazily over HTTP with no local Arrow materialization.
    """
    from datasets import load_dataset

    return load_dataset("NTT-hil-insight/SlideVQA", token=token, split="train", streaming=True)

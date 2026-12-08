"""prepare_pool's sequencing and resumability, tested against real ingest_pdf
and embed_document with MemorySink/FakeEmbedder/QdrantIndex(":memory:") --
no network, no OCR binary, no GPU, no real Qdrant server. Only save_images
and ocr_slide are faked, since those are the two genuinely external calls
this orchestrator depends on.
"""

from pathlib import Path

import pytest
from PIL import Image

from visual_verify.eval.orchestrator import prepare_pool
from visual_verify.eval.progress import DeckProgress, load_progress, save_progress
from visual_verify.eval.synthetic_pdf import OcrWord
from visual_verify.ingest.boxes import BoxRecord
from visual_verify.ingest.sink import MemorySink
from visual_verify.retrieval.index import QdrantIndex
from visual_verify.retrieval.types import FakeEmbedder


def _questions_by_deck() -> dict[str, list[dict]]:
    return {
        "deck_a": [
            {
                "deck_name": "deck_a",
                "question": "How much did revenue grow?",
                # Matches the fake OCR's two words below EXACTLY, so
                # derive_gold_box finds it -- the point of this test is to
                # prove the get_page_boxes -> derive_gold_box wiring runs at
                # all, not to pin an exact pixel-to-normalized coordinate
                # value by hand (get_page_boxes returns boxes from ingest_pdf's
                # OWN normalized-0-1 text extraction of the assembled PDF, not
                # the pixel-space OcrWords fed into it -- those two coordinate
                # spaces are NOT the same numbers).
                "answer": "Revenue grew",
                "page_1": Image.new("RGB", (400, 300), color="white"),
                "page_2": Image.new("RGB", (400, 300), color="white"),
                "evidence_pages": [1],
            }
        ],
    }


def _fake_save_images(row: dict, dest_dir: Path) -> list[Path]:
    page_keys = sorted(
        (k for k in row if k.startswith("page_")),
        key=lambda k: int(k.split("_")[1]),
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, key in enumerate(page_keys):
        p = dest_dir / f"{i:03d}.png"
        if not p.exists():
            row[key].save(p)
        paths.append(p)
    return paths


def _fake_ocr(image_path: Path) -> list[OcrWord]:
    # Every slide "says" the same two words, so the answer is always findable
    # on evidence_pages[0]=1 (0-indexed page 0).
    return [
        OcrWord(text="Revenue", x0=20.0, y0=40.0, x1=100.0, y1=60.0),
        OcrWord(text="grew", x0=110.0, y0=40.0, x1=150.0, y1=60.0),
    ]


def _get_page_boxes(sink: MemorySink, sha: str, page_no: int) -> list[BoxRecord]:
    return sink.boxes_by_page.get((sha, page_no), [])


def test_prepare_pool_runs_a_fresh_deck_through_every_stage_and_writes_the_manifest(tmp_path: Path):
    pool_dir = tmp_path / "pool"
    pages_dir = tmp_path / "pages"
    manifest_path = tmp_path / "manifest.jsonl"
    sink = MemorySink()
    index = QdrantIndex(":memory:", api_key=None, collection="slidevqa_eval_test")
    index.ensure_collection()
    embedder = FakeEmbedder()

    prepare_pool(
        questions_by_deck=_questions_by_deck(),
        pool_dir=pool_dir,
        n_decks=1,
        pages_dir=pages_dir,
        manifest_path=manifest_path,
        save_images=_fake_save_images,
        ocr_slide=_fake_ocr,
        sink=sink,
        embedder=embedder,
        index=index,
        get_page_boxes=lambda sha, page_no: _get_page_boxes(sink, sha, page_no),
    )

    assert load_progress(pool_dir / "deck_a", "deck_a").stage == "embedded"
    assert len(sink.pages) == 2  # both slides ingested
    assert manifest_path.exists()

    from visual_verify.eval.manifest import read_manifest

    questions = read_manifest(manifest_path)
    assert len(questions) == 1
    assert questions[0].question == "How much did revenue grow?"
    assert questions[0].page == 0  # evidence_pages [1] is 1-indexed -> page 0
    # Not an exact tuple: get_page_boxes returns NORMALIZED (0-1) boxes from
    # ingest_pdf's own text extraction, a different coordinate space than the
    # pixel-space OcrWords burned into the PDF. "not None" proves gold-box
    # derivation ran against real ingested boxes; an exact value would need
    # to be read off a real run, not hand-derived.
    assert questions[0].gold_bbox is not None
    x0, y0, x1, y1 = questions[0].gold_bbox
    assert 0.0 <= x0 < x1 <= 1.0
    assert 0.0 <= y0 < y1 <= 1.0


def test_prepare_pool_skips_every_stage_for_a_deck_already_embedded(tmp_path: Path):
    pool_dir = tmp_path / "pool"
    pages_dir = tmp_path / "pages"
    manifest_path = tmp_path / "manifest.jsonl"
    deck_dir = pool_dir / "deck_a"
    save_progress(deck_dir, DeckProgress(deck_name="deck_a", stage="embedded"))
    deck_dir.mkdir(parents=True, exist_ok=True)
    (deck_dir / "deck.pdf").write_bytes(b"%PDF-1.7\nplaceholder\n")
    sink = MemorySink()
    index = QdrantIndex(":memory:", api_key=None, collection="slidevqa_eval_test")
    index.ensure_collection()
    embedder = FakeEmbedder()
    save_calls = []
    ocr_calls = []

    prepare_pool(
        questions_by_deck=_questions_by_deck(),
        pool_dir=pool_dir,
        n_decks=1,
        pages_dir=pages_dir,
        manifest_path=manifest_path,
        save_images=lambda *a: save_calls.append(a) or [],
        ocr_slide=lambda p: ocr_calls.append(p) or [],
        sink=sink,
        embedder=embedder,
        index=index,
        get_page_boxes=lambda sha, page_no: [],
    )

    assert save_calls == []
    assert ocr_calls == []
    assert sink.pages == []  # ingest never ran either


def test_prepare_pool_resumes_from_pdf_done_without_redownloading_or_reocring(tmp_path: Path):
    """The scenario per-deck resumability exists for: a deck that already
    finished download/OCR/PDF-assembly in a prior run must skip straight to
    ingest+embed on this run, not redo the earlier stages."""
    pool_dir = tmp_path / "pool"
    pages_dir = tmp_path / "pages"
    manifest_path = tmp_path / "manifest.jsonl"
    deck_dir = pool_dir / "deck_a"

    # Build the deck's real deck.pdf up front, exactly as a prior run's
    # pdf_done stage would have left it, using the same real pieces the
    # orchestrator itself would have used.
    from visual_verify.eval.synthetic_pdf import DeckSlide, assemble_deck_pdf

    slide_paths = _fake_save_images(_questions_by_deck()["deck_a"][0], deck_dir)
    slides = [
        DeckSlide(image_path=p, width_px=400, height_px=300, words=_fake_ocr(p))
        for p in slide_paths
    ]
    assemble_deck_pdf(slides, deck_dir / "deck.pdf")
    save_progress(deck_dir, DeckProgress(deck_name="deck_a", stage="pdf_done"))

    sink = MemorySink()
    index = QdrantIndex(":memory:", api_key=None, collection="slidevqa_eval_test")
    index.ensure_collection()
    embedder = FakeEmbedder()
    save_calls = []
    ocr_calls = []

    prepare_pool(
        questions_by_deck=_questions_by_deck(),
        pool_dir=pool_dir,
        n_decks=1,
        pages_dir=pages_dir,
        manifest_path=manifest_path,
        save_images=lambda *a: save_calls.append(a) or [],
        ocr_slide=lambda p: ocr_calls.append(p) or [],
        sink=sink,
        embedder=embedder,
        index=index,
        get_page_boxes=lambda sha, page_no: _get_page_boxes(sink, sha, page_no),
    )

    assert save_calls == []  # download stage was already done -- must not re-run
    assert ocr_calls == []  # OCR stage was already done -- must not re-run
    assert load_progress(deck_dir, "deck_a").stage == "embedded"
    assert len(sink.pages) == 2  # ingest DID run (that stage was not yet done)
    assert manifest_path.exists()


def test_prepare_pool_raises_if_a_deck_reaches_manifest_building_with_no_deck_pdf(tmp_path: Path):
    from visual_verify.eval.orchestrator import MissingDeckPdf

    pool_dir = tmp_path / "pool"
    pages_dir = tmp_path / "pages"
    manifest_path = tmp_path / "manifest.jsonl"
    deck_dir = pool_dir / "deck_a"
    save_progress(deck_dir, DeckProgress(deck_name="deck_a", stage="embedded"))
    # Deliberately NOT creating deck.pdf here -- this is the genuine
    # data-integrity-violation case MissingDeckPdf exists to catch.
    sink = MemorySink()
    index = QdrantIndex(":memory:", api_key=None, collection="slidevqa_eval_test")
    index.ensure_collection()
    embedder = FakeEmbedder()

    with pytest.raises(MissingDeckPdf):
        prepare_pool(
            questions_by_deck=_questions_by_deck(),
            pool_dir=pool_dir,
            n_decks=1,
            pages_dir=pages_dir,
            manifest_path=manifest_path,
            save_images=lambda *a: [],
            ocr_slide=lambda p: [],
            sink=sink,
            embedder=embedder,
            index=index,
            get_page_boxes=lambda sha, page_no: [],
        )

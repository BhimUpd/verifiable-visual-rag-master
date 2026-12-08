"""prepare_pool: the Phase 2b resumable pipeline, tying together deck
selection, download, OCR, synthetic-PDF assembly, the real ingest/embed
pipeline, and gold-box derivation.

Every external dependency is injected -- save_images, ocr_slide, sink,
embedder, index, get_page_boxes -- exactly like this repo's Sink/Embedder/
StructuredChat protocols elsewhere. That is what makes the SEQUENCING and
RESUMABILITY logic here testable with MemorySink/FakeEmbedder/
QdrantIndex(":memory:") rather than a real network, GPU, or Qdrant server.
"""

from pathlib import Path

import fitz
from PIL import Image

from visual_verify.eval.dataset import derive_gold_box, select_deck_pool
from visual_verify.eval.harness import EvalQuestion
from visual_verify.eval.manifest import write_manifest
from visual_verify.eval.progress import STAGES, DeckProgress, Stage, load_progress, save_progress
from visual_verify.eval.synthetic_pdf import DeckSlide, assemble_deck_pdf
from visual_verify.ingest.gate import fingerprint
from visual_verify.ingest.pipeline import ingest_pdf, page_image_rel
from visual_verify.ingest.sink import Sink
from visual_verify.retrieval.index import QdrantIndex
from visual_verify.retrieval.pipeline import embed_document
from visual_verify.retrieval.types import Embedder


class MissingDeckPdf(RuntimeError):
    """A pool deck reached the manifest stage with no deck.pdf on disk.

    Every codepath that writes deck.pdf also advances that deck's progress
    to at least "pdf_done" and nothing in this codebase deletes it
    afterward, so this means the deck's on-disk artifact was lost between a
    prior run finishing it and this run reading it back -- disk cleanup, a
    moved pool_dir, a partial sync. Silently skipping the deck here would
    produce a manifest quietly missing some of its questions, computing
    accuracy/grounding metrics over an undisclosed subset of the intended
    pool; raising is the loud, cheap-to-fix alternative.
    """


def _stage_index(stage: str) -> int:
    return STAGES.index(stage)


def _ocr_all_slides(slide_paths: list[Path], ocr_slide) -> list[list]:
    return [ocr_slide(p) for p in slide_paths]


def _run_stage(
    deck_dir: Path, deck_name: str, progress: DeckProgress, stage: Stage, work
) -> DeckProgress:
    """Run `work()` and advance to `stage` if the deck hasn't reached it yet;
    otherwise return `progress` unchanged. Collapses the stage name to ONE
    literal per call site instead of two (a comparison target and a
    DeckProgress.stage value), so a typo in one half can no longer silently
    diverge from the other -- see the code-quality review this fixes.
    """
    if _stage_index(progress.stage) < _stage_index(stage):
        work()
        save_progress(deck_dir, DeckProgress(deck_name=deck_name, stage=stage))
        return load_progress(deck_dir, deck_name)
    return progress


def _prepare_one_deck(
    deck_name: str,
    rows: list[dict],
    pool_dir: Path,
    pages_dir: Path,
    save_images,
    ocr_slide,
    sink: Sink,
    embedder: Embedder,
    index: QdrantIndex,
    dpi: int,
) -> None:
    deck_dir = pool_dir / deck_name
    progress = load_progress(deck_dir, deck_name)

    progress = _run_stage(
        deck_dir,
        deck_name,
        progress,
        "downloaded",
        lambda: save_images(rows[0], deck_dir),
    )

    # OCR results are not persisted to disk; a crash between here and
    # pdf_done means the next run redoes OCR for this deck from scratch.
    # Acceptable: OCR is CPU-cheap next to download/embed, and the
    # resumability granularity this module promises is per-deck-per-stage,
    # not per-slide-within-a-stage. Deliberately NOT cached across stages
    # within this call either -- the pdf_done branch below simply
    # re-derives slide_paths and re-runs OCR itself if needed, which
    # costs one redundant OCR pass per FRESH deck per prepare_pool call
    # (never on a resumed run past ocr_done) in exchange for much
    # simpler control flow than a cross-branch cache.
    progress = _run_stage(
        deck_dir,
        deck_name,
        progress,
        "ocr_done",
        lambda: _ocr_all_slides(sorted(deck_dir.glob("*.png")), ocr_slide),
    )

    deck_pdf_path = deck_dir / "deck.pdf"

    def _assemble() -> None:
        slide_paths = sorted(deck_dir.glob("*.png"))
        ocr_by_slide = _ocr_all_slides(slide_paths, ocr_slide)
        slides = []
        for path, words in zip(slide_paths, ocr_by_slide, strict=True):
            with Image.open(path) as img:
                width_px, height_px = img.size
            slides.append(
                DeckSlide(image_path=path, width_px=width_px, height_px=height_px, words=words)
            )
        assemble_deck_pdf(slides, deck_pdf_path)

    progress = _run_stage(deck_dir, deck_name, progress, "pdf_done", _assemble)

    if _stage_index(progress.stage) < _stage_index("embedded"):
        # A deck already at "embedded" needs neither its sha nor deck.pdf
        # touched again here: nothing below this guard runs for it, and a
        # resumed deck's deck.pdf is not guaranteed to still be on disk (it
        # is only ever (re)written by the pdf_done stage, which such a deck
        # already skipped). Computing the sha unconditionally would crash
        # FileNotFoundError on a deck that has nothing left to do.
        sha = fingerprint(deck_pdf_path)

        progress = _run_stage(
            deck_dir,
            deck_name,
            progress,
            "ingested",
            lambda: ingest_pdf(deck_pdf_path, sink, pages_dir, dpi=dpi),
        )

        def _embed() -> None:
            with fitz.open(deck_pdf_path) as doc:
                n_pages = doc.page_count
            pages = [(page_no, page_image_rel(sha, page_no)) for page_no in range(n_pages)]
            embed_document(sha, pages, pages_dir, embedder, index)

        progress = _run_stage(deck_dir, deck_name, progress, "embedded", _embed)


def prepare_pool(
    questions_by_deck: dict[str, list[dict]],
    pool_dir: Path,
    n_decks: int,
    pages_dir: Path,
    manifest_path: Path,
    save_images,
    ocr_slide,
    sink: Sink,
    embedder: Embedder,
    index: QdrantIndex,
    get_page_boxes,
    dpi: int = 150,
) -> None:
    """Run every pool deck through download/OCR/assemble/ingest/embed
    (skipping stages a resumed deck already finished), then derive gold
    boxes for every question in the pool and write the manifest.
    """
    pool = select_deck_pool(questions_by_deck, n_decks)
    for deck_name in pool:
        _prepare_one_deck(
            deck_name,
            questions_by_deck[deck_name],
            pool_dir,
            pages_dir,
            save_images,
            ocr_slide,
            sink,
            embedder,
            index,
            dpi,
        )

    questions: list[EvalQuestion] = []
    for deck_name in pool:
        deck_pdf_path = pool_dir / deck_name / "deck.pdf"
        if not deck_pdf_path.exists():
            raise MissingDeckPdf(
                f"deck {deck_name!r} reached the manifest stage but has no deck.pdf at "
                f"{deck_pdf_path}"
            )
        sha = fingerprint(deck_pdf_path)
        for row in questions_by_deck[deck_name]:
            page_no = row["evidence_pages"][0] - 1  # SlideVQA slide numbers are 1-indexed
            boxes = get_page_boxes(sha, page_no)
            gold_bbox = derive_gold_box(row["answer"], boxes)
            image_path = pages_dir / page_image_rel(sha, page_no)
            questions.append(
                EvalQuestion(
                    question=row["question"],
                    reference_answer=row["answer"],
                    page=page_no,
                    boxes=boxes,
                    image_path=image_path,
                    gold_bbox=gold_bbox,
                )
            )
    write_manifest(questions, manifest_path)

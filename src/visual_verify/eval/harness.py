"""The three-arm S7 ablation: Baseline / Grounded / Verified.

All three arms are composed from the SAME already-separable pieces the
product pipeline uses -- read(), ground(), verify() -- rather than a
stage-skip switch added to agent/core.py's answer(). Each arm is a strict
superset of the one before it (proposal.tex line 472's ablation design):
Baseline reads, Grounded adds ground(), Verified adds verify() and the
abstention gate.

ground() is called with force=None (its default routing: text first, then
the visual heatmap snap-to-box fallback when page/query vectors and a grid
are supplied). run_grounded and run_verified take optional embed_query/
fetch_page_vectors callables; when a caller does not wire them, ground()'s
GroundingError (raised when the visual path is needed but no vectors exist)
is caught and treated as "no region", the same as `ground()`'s documented
meaning for "no evidence found". A region selected by the visual path is
further filtered through shares_a_term, dropping any region that names
nothing the claim names -- the page-number-sink fix (CLAUDE.md).

run_verified composes all three primitives -- read(), ground(), verify() --
and applies the product's own abstention rule from Claim.withheld: a claim is
withheld when its verifier score falls below SUPPORTED_FLOOR or it has no
regions at all, so a region-less claim can never be shown on a lucky verdict.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from visual_verify.agent.reader import read, shares_a_term
from visual_verify.agent.rubric import SUPPORTED_FLOOR, abstention_score
from visual_verify.agent.types import StructuredChat
from visual_verify.agent.verifier import verify
from visual_verify.contracts import LEAD_INDEX, BBox
from visual_verify.grounding import GroundingError, ground
from visual_verify.ingest.boxes import BoxRecord
from visual_verify.retrieval.geometry import PatchGrid

Arm = Literal["baseline", "grounded", "verified"]

FetchPageVectors = Callable[["EvalQuestion"], tuple[np.ndarray | None, PatchGrid | None]]


@dataclass(frozen=True)
class EvalQuestion:
    """One SlideVQA question, already resolved to a page and its boxes.

    `gold_bbox` is None when the reference answer does not appear literally
    in the page's text layer (S7 design Section 3) -- such a question still
    runs through every arm for answer-accuracy scoring, it is only excluded
    from grounding_metrics by the caller.
    """

    question: str
    reference_answer: str
    page: int
    boxes: list[BoxRecord]
    image_path: Path
    gold_bbox: BBox | None


@dataclass(frozen=True)
class ArmResult:
    arm: Arm
    question: str
    reference_answer: str
    predicted_answer: str
    abstained: bool
    predicted_bbox: BBox | None
    gold_bbox: BBox | None
    # True only for cli.py's exhausted-retries fallback: the model call kept
    # raising (an infra/provider failure, e.g. Groq returning an invalid
    # structured response) rather than the rubric abstaining on weak
    # evidence. _compute_arm_metrics excludes these from every metric so a
    # provider outage does not read as low coverage or low accuracy.
    error: bool = False


def run_baseline(chat: StructuredChat, q: EvalQuestion, terse: bool = False) -> ArmResult:
    """Plain document RAG: read the page, answer, no grounding, no verification.

    `terse` passes through to read()'s TERSE_PROMPT -- see its docstring.
    Off by default, so this still scores the product's own narrative answer
    unless the eval harness asks for the benchmark-style short phrase.
    """
    claims = read(chat, [q.image_path], q.question, terse=terse)
    predicted_answer = " ".join(c.text for c in claims)
    return ArmResult(
        arm="baseline",
        question=q.question,
        reference_answer=q.reference_answer,
        predicted_answer=predicted_answer,
        abstained=False,
        predicted_bbox=None,
        gold_bbox=q.gold_bbox,
    )


def _ground_lead_claim(
    claim: str,
    q: EvalQuestion,
    embed_query: Callable[[str], np.ndarray] | None,
    fetch_page_vectors: FetchPageVectors | None,
) -> list:
    """Text first, visual fallback second, sink-filtered -- the one place
    run_grounded and run_verified both ground the lead claim, so the
    GroundingError catch and the shares_a_term filter cannot exist twice and
    drift apart.
    """
    query_vectors = embed_query(claim) if embed_query is not None else None
    page_vectors, grid = (
        fetch_page_vectors(q) if fetch_page_vectors is not None else (None, None)
    )
    try:
        regions = ground(
            claim,
            q.boxes,
            page=q.page,
            page_vectors=page_vectors,
            query_vectors=query_vectors,
            grid=grid,
        )
    except GroundingError:
        # The visual path was needed (text found nothing) but no vectors
        # were supplied -- an unembedded page, or a caller (every
        # pre-existing test, and any baseline-only cli.py run) that never
        # wired embed_query/fetch_page_vectors at all. Degrades to "no
        # region" rather than crashing the question, matching
        # agent/core.py's _best_region per-page handling of the same error.
        regions = []
    # Drop a region whose text names nothing the claim names -- the
    # page-number-sink fix agent/core.py already applies in the product
    # path (CLAUDE.md's "The visual path cites the page number" gotcha).
    return [r for r in regions if shares_a_term(claim, r.text)]


def run_grounded(
    chat: StructuredChat,
    q: EvalQuestion,
    terse: bool = False,
    embed_query: Callable[[str], np.ndarray] | None = None,
    fetch_page_vectors: FetchPageVectors | None = None,
) -> ArmResult:
    """Read, then ground the lead claim. No verification, no abstention gate.

    Only the LEAD claim (index LEAD_INDEX, the sentence that answers the
    question) is graded here, matching how confident-wrong-vs-coverage and
    the product's own abstention rule both key off the lead in
    contracts.Answer. Supporting claims after it are joined into the answer
    text but not individually graded for grounding. `terse` passes through
    to read() -- see run_baseline's docstring.

    `embed_query`/`fetch_page_vectors` are both None-defaulted so ground()
    stays text-only for every pre-existing call site: ground() raises
    GroundingError when force is not "text", text finds nothing, AND one of
    page_vectors/query_vectors/grid is None, which is caught below and
    treated as "no region" -- the same degrade-gracefully behaviour
    _best_region in agent/core.py already gives an unembedded page.
    """
    claims = read(chat, [q.image_path], q.question, terse=terse)
    if not claims:
        # A live reader can legitimately return zero claims; claims[LEAD_INDEX]
        # on an empty list is the IndexError this guard exists to avoid.
        return ArmResult(
            arm="grounded",
            question=q.question,
            reference_answer=q.reference_answer,
            predicted_answer="",
            abstained=False,
            predicted_bbox=None,
            gold_bbox=q.gold_bbox,
        )
    lead = claims[LEAD_INDEX]
    predicted_answer = " ".join(c.text for c in claims)
    regions = _ground_lead_claim(lead.text, q, embed_query, fetch_page_vectors)
    predicted_bbox = regions[0].bbox if regions else None
    return ArmResult(
        arm="grounded",
        question=q.question,
        reference_answer=q.reference_answer,
        predicted_answer=predicted_answer,
        abstained=False,
        predicted_bbox=predicted_bbox,
        gold_bbox=q.gold_bbox,
    )


def run_verified(
    reader_chat: StructuredChat,
    verifier_chat: StructuredChat,
    q: EvalQuestion,
    threshold: float = SUPPORTED_FLOOR,
    terse: bool = False,
    embed_query: Callable[[str], np.ndarray] | None = None,
    fetch_page_vectors: FetchPageVectors | None = None,
) -> ArmResult:
    """The real pipeline's shape: read, ground the lead claim, verify it,
    apply the abstention gate.

    Mirrors Claim.withheld / core.py's rule exactly: abstained = score below
    threshold OR no regions at all. A claim with nothing to cite is never
    shown on the strength of a verdict alone -- see
    test_run_verified_abstains_when_there_is_no_region_to_judge. `terse`
    passes through to read() -- see run_baseline's docstring. It only
    changes what the reader is asked to say, never what ground()/verify()
    do with the result. `embed_query`/`fetch_page_vectors` -- see
    run_grounded's docstring.
    """
    claims = read(reader_chat, [q.image_path], q.question, terse=terse)
    if not claims:
        # A live reader can legitimately return zero claims; claims[LEAD_INDEX]
        # on an empty list is the IndexError this guard exists to avoid.
        return ArmResult(
            arm="verified",
            question=q.question,
            reference_answer=q.reference_answer,
            predicted_answer="",
            abstained=True,
            predicted_bbox=None,
            gold_bbox=q.gold_bbox,
        )
    lead = claims[LEAD_INDEX]
    predicted_answer = " ".join(c.text for c in claims)
    regions = _ground_lead_claim(lead.text, q, embed_query, fetch_page_vectors)
    predicted_bbox = regions[0].bbox if regions else None

    verdict = verify(verifier_chat, q.image_path, lead.text, regions)
    score = abstention_score(verdict.label, verdict.confidence)
    abstained = score < threshold or not regions

    return ArmResult(
        arm="verified",
        question=q.question,
        reference_answer=q.reference_answer,
        predicted_answer=predicted_answer,
        abstained=abstained,
        predicted_bbox=predicted_bbox,
        gold_bbox=q.gold_bbox,
    )

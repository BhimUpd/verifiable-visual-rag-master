"""The three ablation arms, run against FakeChat -- no network, no key.

Fixture claims are written to match text already on the fixture page, so
ground() finds them with force="text" and never needs real patch vectors.
That is a deliberate simplification of THIS phase: eval/dataset.py (a later
plan) wires real ColQwen2 vectors so the visual snap-to-box path can be
exercised too. See harness.py's module docstring.
"""

from pathlib import Path

import numpy as np

from visual_verify.agent.schemas import ClaimList, DraftedClaim, Verdict
from visual_verify.agent.types import FakeChat
from visual_verify.derive import block_boxes, line_boxes
from visual_verify.eval.harness import (
    ArmResult,
    EvalQuestion,
    run_baseline,
    run_grounded,
    run_verified,
)
from visual_verify.eval.metrics import (
    AbstentionScore,
    GroundingScore,
    abstention_metrics,
    exact_match,
    grounding_metrics,
)
from visual_verify.ingest.boxes import BoxRecord
from visual_verify.retrieval.geometry import PatchGrid


def revenue_question() -> EvalQuestion:
    # One BoxRecord per word, matching how derive.span_boxes/text_regions
    # actually match a claim: word-by-word over kind="word" boxes, never a
    # single box holding the whole phrase as text (see test_grounding.py's
    # `word()` fixture helper for the same pattern). The four boxes span the
    # same (0.1, 0.1, 0.5, 0.15) envelope, so a matched union recovers it
    # exactly.
    words = ["Revenue", "grew", "42", "percent"]
    boxes = [
        BoxRecord(
            kind="word",
            x0=0.1 + i * 0.1,
            y0=0.1,
            x1=0.2 + i * 0.1,
            y1=0.15,
            text=w,
            block_no=0,
            line_no=0,
            word_no=i,
        )
        for i, w in enumerate(words)
    ]
    return EvalQuestion(
        question="How much did revenue grow?",
        # Matches the reader's drafted claim text below verbatim (after
        # normalize_answer's case/punctuation folding), so exact_match is
        # True in a later smoke test. A reference answer like "42 percent"
        # would NOT exact-match "Revenue grew 42 percent" -- exact_match is
        # whole-string equality after normalization, not substring
        # containment, so an answer that pads the reference with extra
        # correct words still scores "wrong".
        reference_answer="Revenue grew 42 percent",
        page=0,
        boxes=boxes,
        image_path=Path("fake_page.png"),
        gold_bbox=(0.1, 0.1, 0.5, 0.15),
    )


def test_run_baseline_returns_the_readers_claims_joined_with_no_grounding():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent.", starts_paragraph=True)])],
    )

    result = run_baseline(chat, q)

    assert result == ArmResult(
        arm="baseline",
        question=q.question,
        reference_answer=q.reference_answer,
        predicted_answer="Revenue grew 42 percent.",
        abstained=False,
        predicted_bbox=None,
        gold_bbox=q.gold_bbox,
    )
    # The reader saw exactly the one page image this question carries.
    assert chat.calls[0].image_paths == [q.image_path]


def test_run_grounded_cites_the_lead_claims_region():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=True)])],
    )

    result = run_grounded(chat, q)

    assert result.arm == "grounded"
    assert result.predicted_answer == "Revenue grew 42 percent"
    assert result.abstained is False  # Grounded never abstains; see harness.py
    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)


def test_run_grounded_has_no_citation_when_the_lead_claim_is_not_on_the_page():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Something not on the page", starts_paragraph=True)])],
    )

    result = run_grounded(chat, q)

    assert result.predicted_bbox is None


def test_run_verified_shows_a_supported_claim():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=True)])],
    )
    verifier_chat = FakeChat("v", [Verdict(label="supported", confidence=0.9, reason="matches")])

    result = run_verified(chat, verifier_chat, q)

    assert result.arm == "verified"
    assert result.abstained is False
    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)
    # The verifier saw the page image and the claim it is judging.
    assert verifier_chat.calls[0].image_paths == [q.image_path]
    assert "Revenue grew 42 percent" in verifier_chat.calls[0].prompt


def test_run_verified_abstains_below_the_threshold():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=True)])],
    )
    verifier_chat = FakeChat(
        "v", [Verdict(label="partially_supported", confidence=0.5, reason="partial")]
    )

    result = run_verified(chat, verifier_chat, q)

    assert result.abstained is True


def test_run_verified_abstains_when_there_is_no_region_to_judge():
    """Matches the product rule stated in agent/core.py and CLAUDE.md:
    abstained = score < threshold OR no regions, so a region-less claim
    cannot slip through on a lucky verdict."""
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Not on the page at all", starts_paragraph=True)])],
    )
    verifier_chat = FakeChat(
        "v", [Verdict(label="insufficient_evidence", confidence=1.0, reason="nothing to check")]
    )

    result = run_verified(chat, verifier_chat, q)

    assert result.abstained is True
    assert result.predicted_bbox is None


def test_verified_arm_results_feed_the_metrics_functions():
    """End-to-end: two questions, one supported and grounded, one abstained,
    scored through the exact functions eval/dataset.py's real run will use."""
    supported_q = revenue_question()
    unsupported_q = EvalQuestion(
        question="What was the margin?",
        reference_answer="steady",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.6, y0=0.6, x1=0.9, y1=0.65, text="Margins held steady")],
        image_path=Path("fake_page.png"),
        gold_bbox=(0.6, 0.6, 0.9, 0.65),
    )

    supported_chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=True)])],
    )
    supported_verifier = FakeChat("v", [Verdict(label="supported", confidence=0.9, reason="ok")])
    weak_chat = FakeChat(
        "m", [ClaimList(claims=[DraftedClaim(text="Not on the page", starts_paragraph=True)])]
    )
    weak_verifier = FakeChat(
        "v", [Verdict(label="insufficient_evidence", confidence=0.9, reason="no evidence")]
    )

    results = [
        run_verified(supported_chat, supported_verifier, supported_q),
        run_verified(weak_chat, weak_verifier, unsupported_q),
    ]

    grounding = grounding_metrics(
        [(r.predicted_bbox, r.gold_bbox) for r in results if r.gold_bbox is not None]
    )
    assert grounding == GroundingScore(mean_iou=0.5, hit_rate=0.5, n_scored=2)

    outcomes = [
        "abstained"
        if r.abstained
        else ("correct" if exact_match(r.predicted_answer, r.reference_answer) else "wrong")
        for r in results
    ]
    abstention = abstention_metrics(outcomes)
    assert abstention == AbstentionScore(
        coverage=0.5, confident_wrong_rate=0.0, n_total=2, n_answered=1, n_wrong=0
    )


def test_run_baseline_terse_reaches_the_reader_as_the_terse_prompt():
    q = revenue_question()
    chat = FakeChat(
        "m", [ClaimList(claims=[DraftedClaim(text="42 percent", starts_paragraph=False)])]
    )

    result = run_baseline(chat, q, terse=True)

    assert result.predicted_answer == "42 percent"
    assert "shortest possible literal phrase" in chat.calls[0].prompt


def test_run_baseline_defaults_to_the_narrative_prompt():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent.", starts_paragraph=True)])],
    )

    run_baseline(chat, q)

    assert "shortest possible literal phrase" not in chat.calls[0].prompt


def test_run_grounded_terse_still_grounds_the_lead_claim():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=False)])],
    )

    result = run_grounded(chat, q, terse=True)

    assert "shortest possible literal phrase" in chat.calls[0].prompt
    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)


def test_run_verified_terse_still_verifies_the_lead_claim():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [ClaimList(claims=[DraftedClaim(text="Revenue grew 42 percent", starts_paragraph=False)])],
    )
    verifier_chat = FakeChat("v", [Verdict(label="supported", confidence=0.9, reason="matches")])

    result = run_verified(chat, verifier_chat, q, terse=True)

    assert "shortest possible literal phrase" in chat.calls[0].prompt
    assert result.abstained is False
    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)


def test_run_grounded_handles_an_empty_claim_list_without_crashing():
    q = revenue_question()
    chat = FakeChat("m", [ClaimList(claims=[])])

    result = run_grounded(chat, q)

    assert result.predicted_answer == ""
    assert result.abstained is False
    assert result.predicted_bbox is None


def test_run_verified_abstains_on_an_empty_claim_list_without_crashing():
    q = revenue_question()
    chat = FakeChat("m", [ClaimList(claims=[])])
    verifier_chat = FakeChat("v", [])  # must NOT be called -- nothing to verify

    result = run_verified(chat, verifier_chat, q)

    assert result.abstained is True
    assert result.predicted_bbox is None
    assert len(verifier_chat.calls) == 0


def make_grid(n_x=4, n_y=4, offset=2, n_suffix=1):
    return PatchGrid(n_x=n_x, n_y=n_y, offset=offset, n_vectors=offset + n_x * n_y + n_suffix)


def planted_vectors(grid, hot_patch, dim=8):
    """Page and query vectors whose MaxSim maximum is `hot_patch`. Copied
    from tests/test_grounding.py's helper of the same name -- this file
    already keeps its own fixtures separate from test_grounding.py's, same
    as revenue_question() duplicates rather than imports that file's
    two_line_page()."""
    rng = np.random.default_rng(11)
    page = rng.normal(size=(grid.n_vectors, dim))
    page /= np.linalg.norm(page, axis=1, keepdims=True)
    query = rng.normal(size=(3, dim))
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    page[grid.offset + hot_patch] = query[0]
    return page, query


def test_run_grounded_falls_back_to_the_visual_path_when_text_finds_nothing():
    """revenue_question()'s four boxes form exactly one line/block, so
    snap_to_box has exactly one candidate regardless of which patch the
    query lights up -- verified directly against ground() before writing
    this test. Confirms run_grounded actually threads embed_query/
    fetch_page_vectors down into ground() instead of silently ignoring them.
    """
    q = revenue_question()
    chat = FakeChat(
        "m",
        [
            ClaimList(
                claims=[DraftedClaim(text="Growth exceeded forty percent", starts_paragraph=True)]
            )
        ],
    )
    grid = make_grid()
    page_v, query_v = planted_vectors(grid, hot_patch=0)

    result = run_grounded(
        chat,
        q,
        embed_query=lambda text: query_v,
        fetch_page_vectors=lambda question: (page_v, grid),
    )

    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)


def test_run_grounded_drops_a_visual_region_that_shares_no_term_with_the_claim():
    """The page-number-sink fix (CLAUDE.md, agent/reader.py's shares_a_term):
    a visually-selected region whose text names nothing the claim names must
    not be cited. Two-line page, claim shares no word with either line, and
    hot_patch=0 was verified (against ground() directly) to select the line
    reading 'Margins held steady' -- shares_a_term('What was the quarterly
    result mentioned', 'Margins held steady') is False.
    """
    boxes = []
    first = ["Revenue", "grew", "42", "percent"]
    second = ["Margins", "held", "steady"]
    for i, t in enumerate(first):
        boxes.append(
            BoxRecord(
                kind="word",
                x0=0.1 + i * 0.15,
                y0=0.10,
                x1=0.22 + i * 0.15,
                y1=0.16,
                text=t,
                block_no=0,
                line_no=0,
                word_no=i,
            )
        )
    for i, t in enumerate(second):
        boxes.append(
            BoxRecord(
                kind="word",
                x0=0.1 + i * 0.15,
                y0=0.30,
                x1=0.22 + i * 0.15,
                y1=0.36,
                text=t,
                block_no=1,
                line_no=1,
                word_no=i,
            )
        )
    q = EvalQuestion(
        question="What was the quarterly result?",
        reference_answer="steady",
        page=0,
        boxes=boxes,
        image_path=Path("fake_page.png"),
        gold_bbox=None,
    )
    chat = FakeChat(
        "m",
        [
            ClaimList(
                claims=[
                    DraftedClaim(
                        text="What was the quarterly result mentioned", starts_paragraph=True
                    )
                ]
            )
        ],
    )
    grid = make_grid()
    page_v, query_v = planted_vectors(grid, hot_patch=0)

    result = run_grounded(
        chat,
        q,
        embed_query=lambda text: query_v,
        fetch_page_vectors=lambda question: (page_v, grid),
    )

    assert result.predicted_bbox is None


def test_run_verified_uses_the_visual_fallback_too():
    q = revenue_question()
    chat = FakeChat(
        "m",
        [
            ClaimList(
                claims=[DraftedClaim(text="Growth exceeded forty percent", starts_paragraph=True)]
            )
        ],
    )
    verifier_chat = FakeChat("v", [Verdict(label="supported", confidence=0.9, reason="matches")])
    grid = make_grid()
    page_v, query_v = planted_vectors(grid, hot_patch=0)

    result = run_verified(
        chat,
        verifier_chat,
        q,
        embed_query=lambda text: query_v,
        fetch_page_vectors=lambda question: (page_v, grid),
    )

    assert result.predicted_bbox == (0.1, 0.1, 0.5, 0.15)
    assert result.abstained is False


def test_run_grounded_without_fetchers_still_degrades_to_no_region_on_a_text_miss():
    """Backward compatibility: every pre-existing call site (and every
    pre-existing test) passes neither embed_query nor fetch_page_vectors.
    ground() now raises GroundingError in that case rather than returning []
    directly (force is no longer "text"), so run_grounded must catch it and
    behave exactly as before -- confirmed by hand against ground() directly
    before writing this test.
    """
    q = revenue_question()
    chat = FakeChat(
        "m", [ClaimList(claims=[DraftedClaim(text="Something not on the page", starts_paragraph=True)])]
    )

    result = run_grounded(chat, q)

    assert result.predicted_bbox is None

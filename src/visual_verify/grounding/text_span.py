"""The exact text path: the reliability floor.

Faithful by construction. The region is the union of the very word boxes whose
text matches the claim, so there is no ranking, no model, and nothing to be
wrong about beyond the match itself.

proposal.tex line 288 builds this before the visual path for exactly that
reason: if the visual path underperforms, the system still delivers a complete
and measured text-span citation system.
"""

from visual_verify.contracts import BBox, GroundedRegion
from visual_verify.derive import block_boxes, line_boxes, longest_span_boxes, span_boxes
from visual_verify.ingest.boxes import BoxRecord

# An exact text-layer match is not a similarity, so it does not share a scale
# with a MaxSim score. 1.0 marks it as exact rather than as "very confident".
EXACT = 1.0

# The ceiling on a PARTIAL match, so that no partial can ever tie an exact one.
# A run covering every token of the claim would score 1.0 on coverage alone,
# and that case is span_boxes' to answer, not this one's.
PARTIAL_CEILING = 0.99


def text_regions(claim: str, boxes: list[BoxRecord], page: int) -> list[GroundedRegion]:
    """Regions covering `claim` verbatim, or [] if it is not matched on the page.

    One region per line the match spans, never a single union. A union over a
    match that wraps across a line break encloses every word in between: on the
    two-line fixture it covers 5.7x the true ink area. span_boxes already
    splits correctly; this function must not re-join.

    An empty result is not proof the claim is absent from the page: a ligature
    or a hyphenated line break in the text layer can defeat exact matching even
    when the text is there, so `[]` means "not matched", not "absent". Separately,
    when the phrase occurs more than once on the page, only the first occurrence
    in reading order is returned and that ambiguity is not signalled in the
    result. See derive.span_boxes for both caveats in full.
    """
    exact = [
        GroundedRegion(
            page=page,
            bbox=(b.x0, b.y0, b.x1, b.y1),
            score=EXACT,
            modality="text",
            text=b.text,
        )
        for b in span_boxes(boxes, claim)
        # Mirrors rank_candidates's degenerate-box drop in snap.py. Ingest
        # normally prevents a zero-area span from reaching here, but this
        # seam also takes hand-built BoxRecords (S5, S7), and without this a
        # zero-area box would reach GroundedRegion and pydantic would raise
        # ValidationError, an exception type ground()'s contract never
        # mentions and cmd_ground does not catch.
        if b.x1 > b.x0 and b.y1 > b.y0
    ]
    if exact:
        return exact
    return _partial_regions(claim, boxes, page)


def _partial_regions(claim: str, boxes: list[BoxRecord], page: int) -> list[GroundedRegion]:
    """The longest run of the claim that IS on the page, or [].

    The reliability floor was unreachable in practice without this. A reader
    paraphrases by default, so the whole-claim match above almost never fires
    on a drafted sentence, and the claim then falls through to the visual
    path, where the region can be any box the heatmap liked. Measured on
    plaid_2205.09707.pdf: three of four claims, including the lead, reached
    the verifier with no regions at all and the whole answer abstained, while
    the phrase supporting the lead sat in the page header the entire time.

    Still faithful by construction. The rect is the union of the very word
    boxes whose text matches part of the claim, so there is still no ranking
    and no model here; what changed is only how much of the claim has to be
    present.

    The score is the SHARE of the claim's tokens the run accounts for, capped
    below EXACT. Unlike a MaxSim score it is comparable across pages, which is
    what lets the caller pick the page whose text carries the sentence over
    one holding a two-word coincidence.
    """
    matched = longest_span_boxes(boxes, claim)
    matched = [b for b in matched if b.x1 > b.x0 and b.y1 > b.y0]
    if not matched:
        return []
    n_claim = len(claim.split())
    n_matched = sum(len(b.text.split()) for b in matched)
    coverage = min(n_matched / n_claim, 1.0) if n_claim else 0.0
    return [
        GroundedRegion(
            page=page,
            bbox=(b.x0, b.y0, b.x1, b.y1),
            score=coverage * PARTIAL_CEILING,
            modality="text",
            text=b.text,
        )
        for b in matched
    ]


def _enclosure(matched: BoxRecord, boxes: list[BoxRecord]) -> tuple[BoxRecord, str] | None:
    """The paragraph `matched` belongs to, or its line when that is unsafe.

    Membership is `block_no`, never geometry. block_boxes returns the bounding
    ENVELOPE of a block's words, so a wrap-around paragraph in a two-column
    layout encloses lines belonging to other blocks; picking a block by asking
    which envelope contains the match would hand back the wrong paragraph and
    still look perfectly ordinary.

    The envelope is then CHECKED, and rejected when it encloses any line from
    another block. Measured on plaid_2205.09707.pdf: 0 of page 1's 30 blocks
    do this and 12 of page 4's 71 do, up to 6.7x their own ink, all of them
    fragments inside the pipeline diagram. Citing such an envelope would draw
    a box over text the claim never mentions, which is the fabricated citation
    snap-to-box exists to prevent, so those fall back to the line.
    """
    block = next((b for b in block_boxes(boxes) if b.block_no == matched.block_no), None)
    lines = line_boxes(boxes)
    if block is not None and not any(
        ln.block_no != block.block_no
        and ln.x0 < block.x1
        and block.x0 < ln.x1
        and ln.y0 < block.y1
        and block.y0 < ln.y1
        for ln in lines
    ):
        return block, "block"
    line = next(
        (ln for ln in lines if (ln.block_no, ln.line_no) == (matched.block_no, matched.line_no)),
        None,
    )
    return (line, "line") if line is not None else None


def widen_to_paragraph(
    regions: list[GroundedRegion], claim: str, boxes: list[BoxRecord]
) -> list[GroundedRegion]:
    """Text regions grown from the matched words to the paragraph holding them.

    For the PRODUCT path only. agent/core.py calls this after the citation
    filter; the S7 harness calls ground() directly and never reaches here, so
    the arms it measures keep citing the exact matched span and its IoU against
    the gold boxes keeps meaning what it meant before.

    Two readers benefit and neither is the grounder. A human is shown the
    thought rather than two words clipped out of it, and the verifier is asked
    to judge the claim against a paragraph instead of against a fragment that
    could not support any sentence.

    Applied AFTER shares_a_term and carries_enough_to_cite, which is the whole
    reason it is a separate function rather than part of text_regions. Those
    two decide whether the region is about the claim at all, and a paragraph
    shares a term with almost anything: widening first would blunt the check
    that killed the page-number sink.

    Visual regions pass through untouched. snap_to_box already chose their
    granularity and says which in `resolution`; overruling it here would erase
    the distinction between a confident line hit and a coarse block fallback.

    The score is the MATCH's, carried over unchanged: it describes how much of
    the claim was found, which widening the box does not alter.
    """
    if not regions or any(r.modality != "text" for r in regions):
        return regions
    matched = span_boxes(boxes, claim) or longest_span_boxes(boxes, claim)
    # Defensive: the regions were built from this same matcher over these same
    # boxes, so a disagreement means a caller paired a claim with another
    # page's boxes. Widening on a mismatched pairing would move the citation
    # onto an unrelated paragraph, so leave the exact spans alone instead.
    if len(matched) != len(regions):
        return regions

    out: list[GroundedRegion] = []
    seen: set[BBox] = set()
    for region, m in zip(regions, matched, strict=True):
        found = _enclosure(m, boxes)
        if found is None:
            wider, resolution = None, None
        else:
            wider, resolution = found
        bbox = region.bbox if wider is None else (wider.x0, wider.y0, wider.x1, wider.y1)
        # A match wrapping two lines of one paragraph widens to that paragraph
        # twice. Drawing it twice would stack two identical overlays and hand
        # the verifier the same text under two bullet points.
        if bbox in seen:
            continue
        seen.add(bbox)
        out.append(
            region.model_copy(
                update={
                    "bbox": bbox,
                    "text": region.text if wider is None else wider.text,
                    "resolution": resolution,
                }
            )
        )
    return out

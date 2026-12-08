"""Derived box granularities.

Only word boxes are stored. Lines, blocks, and spans are unions computed here,
so the candidate set S4 ranks can be retuned without re-ingesting anything.

Pure functions over BoxRecord lists: no database, no PDF, no I/O. This is the
shape every core function takes, and it is why the store can stay behind an extra.
"""

from itertools import groupby

from visual_verify.ingest.boxes import BoxKind, BoxRecord, word_boxes


def _union(boxes: list[BoxRecord], text: str, kind: BoxKind) -> BoxRecord:
    return BoxRecord(
        kind=kind,
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
        text=text,
        block_no=boxes[0].block_no,
        line_no=boxes[0].line_no,
        word_no=-1,
    )


def _sorted_words(boxes: list[BoxRecord]) -> list[BoxRecord]:
    """Word boxes in reading order.

    The sort is load-bearing: groupby only groups CONSECUTIVE equal keys, so
    unsorted input would fragment one line into several boxes.
    """
    words = word_boxes(boxes)
    if boxes and not words:
        raise ValueError(
            f"no word boxes in input of {len(boxes)} boxes "
            f"(kinds: {sorted({b.kind for b in boxes})}); "
            "derived boxes cannot be re-derived"
        )
    return sorted(words, key=lambda b: (b.block_no, b.line_no, b.word_no))


def _grouped_by_line(words: list[BoxRecord]) -> list[list[BoxRecord]]:
    """Segment an already-ordered run of words at (block_no, line_no) changes.

    Each group is materialized with list() exactly once: groupby hands back a
    shared iterator that is invalidated as soon as the next group is requested,
    so materializing is the only safe way to read a group more than once.
    """
    return [list(group) for _, group in groupby(words, key=lambda b: (b.block_no, b.line_no))]


def line_boxes(boxes: list[BoxRecord]) -> list[BoxRecord]:
    """One box per (block, line), text joined in reading order."""
    return [
        _union(members, " ".join(m.text for m in members), kind="line")
        for members in _grouped_by_line(_sorted_words(boxes))
    ]


def block_boxes(boxes: list[BoxRecord]) -> list[BoxRecord]:
    """One box per block, text joined in reading order."""
    out: list[BoxRecord] = []
    for _, group in groupby(_sorted_words(boxes), key=lambda b: b.block_no):
        members = list(group)
        out.append(_union(members, " ".join(m.text for m in members), kind="block"))
    return out


def span_boxes(boxes: list[BoxRecord], needle: str) -> list[BoxRecord]:
    """Rects covering `needle`, split at line boundaries. Empty list if absent.

    Returns one rect per (block, line) the match spans, NOT a single union.
    A single union over a match that wraps across a line break sweeps in every
    intervening word: on the two-line fixture, matching "percent Margins"
    unions to 5.7x the true ink area and encloses all seven words on the page.
    This function generates the evaluation harness's gold boxes, so an
    over-covering rect is fabricated ground truth, not merely an imprecise one.

    Matching is case-insensitive over whitespace-split tokens in reading order,
    so a phrase that wraps across a line break is still found. Only the returned
    geometry is split.

    First match wins. If the same phrase occurs more than once on a page, the
    first occurrence in reading order is returned and the ambiguity is not
    signalled. The eval harness may want to exclude such examples; surfacing
    all occurrences is deferred until there is a consumer that needs it.

    Known limitation, deferred to S4: ligatures and hyphenated line breaks in
    the text layer defeat exact matching on real pages. Text is stored raw on
    purpose, because normalizing at ingest would break its correspondence to
    the stored boxes.
    """
    wanted = needle.lower().split()
    if not wanted:
        return []

    words = _sorted_words(boxes)
    lowered = [w.text.lower() for w in words]

    for i in range(len(words) - len(wanted) + 1):
        if lowered[i : i + len(wanted)] == wanted:
            matched = words[i : i + len(wanted)]
            return [
                _union(members, " ".join(m.text for m in members), kind="span")
                for members in _grouped_by_line(matched)
            ]
    return []


# The floor on a partial match, in tokens. One is a coincidence: almost every
# page carries almost every common word somewhere, so a run of one would put a
# box under every claim and the text path would stop meaning anything.
#
# Deliberately a token COUNT and not a content-word count, which would need the
# reader's stopword list and invert the layering (agent imports grounding,
# which imports this). It does not need to: a stopword-only run such as "of
# the" survives here and is dropped downstream by `shares_a_term`, which strips
# stopwords from both sides and so finds no shared term at all. The semantic
# gate already exists at the citation site; this one only has to refuse noise.
MIN_PARTIAL_TOKENS = 2

# The top and bottom tenth of a page: where running heads, folios and journal
# footers live. Used to RANK candidate runs, never to reject one, so a page
# whose only match is up there is still matched.
#
# Measured on plaid_2205.09707.pdf, a 10-page paper: each of its three
# running-head strings sits at y0 = 0.0785 on nine of the ten pages, and the
# real title on page 0 sits at y0 = 0.1045 in a taller box. A tenth of the
# page separates them with room to spare. Because box coordinates are stored
# normalized this is invariant to render DPI and page size, unlike the width
# threshold carries_enough_to_cite deliberately declines to use.
MARGIN_BAND = 0.10


def _in_margin(box: BoxRecord) -> bool:
    """Whether a box sits ENTIRELY in the top or bottom band of the page.

    Entirely, so a line straddling the boundary counts as body. The band only
    ranks, and the conservative reading is the one that keeps real evidence
    matchable.
    """
    return box.y1 <= MARGIN_BAND or box.y0 >= 1.0 - MARGIN_BAND


def _normalized(token: str) -> str:
    """A token with its edge punctuation removed, lowercased.

    "PLAID:" and "retrieval." are the page's spelling of the reader's "PLAID"
    and "retrieval". Comparing raw tokens loses a whole matching phrase to one
    trailing character, which is the difference between citing the header of
    plaid_2205.09707.pdf page 4 and citing nothing at all.

    Only the COMPARISON is normalized. The returned geometry and text still
    come from the stored word boxes, so the region remains the very words on
    the page and the text path stays faithful by construction.
    """
    return token.strip(".,;:!?()[]{}\"'`").lower()


def longest_span_boxes(
    boxes: list[BoxRecord], needle: str, *, min_tokens: int = MIN_PARTIAL_TOKENS
) -> list[BoxRecord]:
    """Rects covering the longest run of `needle` that appears on the page.

    The partial counterpart to span_boxes, and a separate function on purpose.
    span_boxes generates the S7 harness's gold boxes, where a match that
    covers only part of the phrase is fabricated ground truth; loosening it in
    place would corrupt the evaluation rather than improve grounding.

    Why this exists. A reader paraphrases by default, so a drafted sentence
    almost never appears whole on the page. Measured on plaid_2205.09707.pdf
    page 4: "An Efficient Engine for Late Interaction Retrieval" matches
    exactly, while the reader's "PLAID is an efficient engine for late
    interaction retrieval." matches nothing, purely because of the two words
    it inserts. Three of that answer's four claims reached the verifier with
    no regions at all, it returned insufficient_evidence about evidence it was
    never handed, and the lead rule abstained the entire answer.

    Splits at line boundaries and covers only the matched words, exactly as
    span_boxes does and for the same reason: a union across a line break
    sweeps in every word between, and a run widened to its whole line would
    cite text the claim never mentions.

    Ties break by length first and then by reading order, so the best evidence
    on the page wins rather than the first coincidence on it.

    Returns [] when no run reaches `min_tokens`, which carries span_boxes'
    meaning: not matched, never "absent".
    """
    wanted = [_normalized(t) for t in needle.split()]
    wanted = [t for t in wanted if t]
    if len(wanted) < min_tokens:
        return []

    words = _sorted_words(boxes)
    lowered = [_normalized(w.text) for w in words]

    best_start = -1
    best_len = 0
    best_key = (False, 0)
    for i in range(len(words)):
        for s in range(len(wanted)):
            run = 0
            while (
                i + run < len(words)
                and s + run < len(wanted)
                and lowered[i + run] == wanted[s + run]
            ):
                run += 1
            if run < min_tokens:
                continue
            # Body before length, so a short body run beats a long one in the
            # running head. A running head repeats the document's title on
            # every page, so it carries the document's topic words and wins
            # the longest run for almost any claim about that document.
            # Measured on plaid_2205.09707.pdf page 4: the head took the match
            # for three unrelated claims at coverage 0.77, 0.33 and 0.27.
            #
            # A preference and not a rejection: a run in the margin still
            # matches when the body offers nothing, because an honestly thin
            # citation is worth more than none and a slide's title really is
            # its content.
            key = (
                any(not _in_margin(w) for w in words[i : i + run]),
                run,
            )
            # Strictly greater, so an equal run later on the page does not
            # displace the earlier one and reading order stays the tie-break.
            if key > best_key:
                best_start, best_len, best_key = i, run, key

    if best_len < min_tokens:
        return []
    matched = words[best_start : best_start + best_len]
    return [
        _union(members, " ".join(m.text for m in members), kind="span")
        for members in _grouped_by_line(matched)
    ]

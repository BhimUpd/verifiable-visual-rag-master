"""Pure scoring functions for the S7 ablation. No I/O, no model calls.

Answer accuracy follows the SQuAD/HotpotQA normalize-then-compare convention
that proposal.tex line 424 commits to: lowercase, strip punctuation, drop the
articles a/an/the, collapse whitespace. Both exact_match and token_f1 score
against the SAME normalized strings, so a prediction that would exact-match
after normalization always scores F1 1.0 too -- the two metrics can disagree
on partial credit, never on whether they see the same text.
"""

import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Literal

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_DECIMAL_POINT_PLACEHOLDER = "￼"
_PUNCTUATION_TO_SPACE = str.maketrans(string.punctuation, " " * len(string.punctuation))

_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_MAGNITUDE_WORDS = {"thousand": "k", "million": "m", "billion": "bn"}


def _canonicalize_numbers(s: str) -> str:
    """Fold spelled-out numbers into the digit form measured references use.

    Measured against live SlideVQA answers: the reader said "four" for a
    reference of "4", and "five million" for a reference of "5M" -- both
    factually correct, both scored zero by token overlap because no digit
    ever equals a word. A number word directly followed by a magnitude word
    ("million") collapses into one token ("5m") to match how a magnitude
    reference is written; a lone number word just becomes its digit.
    """
    tokens = s.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        digit = _NUMBER_WORDS.get(tokens[i])
        if digit is not None and i + 1 < len(tokens) and tokens[i + 1] in _MAGNITUDE_WORDS:
            out.append(digit + _MAGNITUDE_WORDS[tokens[i + 1]])
            i += 2
            continue
        out.append(digit if digit is not None else tokens[i])
        i += 1
    return " ".join(out)


def normalize_answer(s: str) -> str:
    """Lowercase, drop articles, collapse whitespace, and turn punctuation
    into spaces rather than deleting it.

    Deleting punctuation outright (the original approach) merges adjacent
    words across a hyphen ("easy-to-use" -> "easytouse", no longer equal to
    "easy to use") and mangles decimal numbers ("6.0" -> "60", now
    indistinguishable from the literal number 60). Both were measured as
    real scoring bugs against live SlideVQA answers, not hypothetical
    edge cases. A digit-to-digit "." is protected first so a decimal point
    survives as a decimal point instead of becoming a space.
    """
    s = s.lower()
    s = _DECIMAL_POINT.sub(_DECIMAL_POINT_PLACEHOLDER, s)
    s = s.translate(_PUNCTUATION_TO_SPACE)
    s = s.replace(_DECIMAL_POINT_PLACEHOLDER, ".")
    s = _ARTICLES.sub(" ", s)
    s = _canonicalize_numbers(" ".join(s.split()))
    return s


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


_NUMERIC_TOLERANCE = 1e-9


def _item_matches(item: str, norm_pred: str) -> bool:
    """One reference item against a normalized prediction: numeric items
    match a same-valued number token anywhere in the prediction ("6.0"
    matches a "6" token), everything else checks word-boundary containment
    in BOTH directions and falls back to substring containment.

    A plain substring check treats "6.0" and "6" as different strings, so
    a reader that (correctly) rounds off a trailing ".0" scores wrong for a
    formatting choice, not a wrong fact -- measured against the live CAPEX
    question, reference "6.0" against a predicted "6 billion USD".

    Bidirectional, not just item-in-prediction: a narrative reader answer is
    usually the LONGER string ("KMC MAG Group employs over 100 staff."
    containing "Over 100"), but a terse prediction can be the SHORTER one
    against a longer SlideVQA reference phrase ("grave health hazard"
    against "POSES A GRAVE HEALTH HAZARD") -- measured directly against
    data/eval_results_baseline_terse.jsonl, where the one-directional check
    silently scored several correct terse answers as wrong.

    Word-boundary, not Python's `in`: a raw substring check has a
    false-positive class this closes -- "cat" is a character substring of
    "category" but not the same word. `not norm_pred` is checked explicitly
    because normalize_answer can strip a prediction down to the empty
    string (e.g. the literal answer "a", stripped as an article), and an
    empty regex pattern matches trivially inside any string.
    """
    if not item or not norm_pred:
        return False
    try:
        target = float(item)
    except ValueError:
        return bool(re.search(rf"\b{re.escape(item)}\b", norm_pred)) or bool(
            re.search(rf"\b{re.escape(norm_pred)}\b", item)
        )
    for tok in norm_pred.split():
        try:
            if abs(float(tok) - target) < _NUMERIC_TOLERANCE:
                return True
        except ValueError:
            continue
    return False


def contains_match(prediction: str, reference: str) -> bool:
    """True if every fact in the reference answer appears in the prediction.

    exact_match requires whole-string equality, which scores a correct
    narrative answer ("KMC MAG Group employs over 100 staff.") as wrong
    against a terse SlideVQA reference ("Over 100") purely because of
    surrounding sentence structure, not because the fact is wrong. This is
    the standard Open QA containment convention: a substring match, not a
    similarity score, so it stays exact about the fact itself.

    A comma-joined reference ("KMC MAG Group, savills, eccp") is a LIST of
    facts, not one phrase -- requiring it to appear as one contiguous
    substring fails a narrative reader that states each item in its own
    sentence, even though every item is present. Split on the reference's
    OWN commas (not the prediction's) and require each item present
    anywhere in the prediction, via `_item_matches` so a numeric item also
    tolerates a formatting difference like a trailing ".0".
    """
    items = [normalize_answer(item) for item in reference.split(",")]
    norm_pred = normalize_answer(prediction)
    return all(_item_matches(item, norm_pred) for item in items)


def token_recall(prediction: str, reference: str) -> float:
    """Share of the reference's tokens that also appear in the prediction.

    token_f1 blends precision and recall, so a verbose-but-correct
    narrative answer is punished on precision for every extra word even
    when it contains the whole reference. Recall alone answers "did the
    prediction state the right fact," independent of how much else it said.
    """
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    return sum(common.values()) / len(ref_tokens)


BBox = tuple[float, float, float, float]


def iou(box_a: BBox, box_b: BBox) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter_w, inter_h = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    intersection = inter_w * inter_h
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class GroundingScore:
    mean_iou: float
    hit_rate: float
    n_scored: int


def grounding_metrics(
    pairs: list[tuple[BBox | None, BBox]], threshold: float = 0.25
) -> GroundingScore:
    """Score predicted citations against auto-derived gold boxes.

    `pairs` holds only questions that HAVE a gold box (the caller filters
    those out -- see the S7 design's Section 3, questions whose reference
    answer never appears in the OCR'd text layer get no gold box and are
    excluded before this function is ever called). A predicted box of None
    (no citation, or the claim was withheld before verification) scores IoU
    0.0 here rather than being dropped: a system that never cites anything
    must not score a perfect mean IoU over an empty set.
    """
    if not pairs:
        return GroundingScore(mean_iou=0.0, hit_rate=0.0, n_scored=0)
    ious = [iou(pred, gold) if pred is not None else 0.0 for pred, gold in pairs]
    hits = sum(1 for v in ious if v >= threshold)
    return GroundingScore(
        mean_iou=sum(ious) / len(ious), hit_rate=hits / len(ious), n_scored=len(pairs)
    )


AnswerOutcome = Literal["correct", "wrong", "abstained"]


@dataclass(frozen=True)
class AbstentionScore:
    coverage: float
    confident_wrong_rate: float
    n_total: int
    n_answered: int
    n_wrong: int


def abstention_metrics(outcomes: list[AnswerOutcome]) -> AbstentionScore:
    """Coverage and confident-wrong rate, proposal.tex's headline abstention pair.

    coverage: the fraction of questions the system chose to answer at all.
    confident_wrong_rate: of the ones it answered, the fraction that were
    wrong -- "wrong" here means exact_match failed against the reference,
    computed by the caller (this function takes the already-classified
    outcome, not the raw prediction, so it stays a pure aggregation with no
    normalization policy baked in).
    """
    n_total = len(outcomes)
    if n_total == 0:
        return AbstentionScore(
            coverage=0.0, confident_wrong_rate=0.0, n_total=0, n_answered=0, n_wrong=0
        )
    n_answered = sum(1 for o in outcomes if o != "abstained")
    n_wrong = sum(1 for o in outcomes if o == "wrong")
    coverage = n_answered / n_total
    confident_wrong_rate = n_wrong / n_answered if n_answered else 0.0
    return AbstentionScore(
        coverage=coverage,
        confident_wrong_rate=confident_wrong_rate,
        n_total=n_total,
        n_answered=n_answered,
        n_wrong=n_wrong,
    )

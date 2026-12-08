"""Pure scoring functions: no I/O, no model calls, no fixtures beyond literals."""

from visual_verify.eval.metrics import (
    AbstentionScore,
    GroundingScore,
    abstention_metrics,
    contains_match,
    exact_match,
    grounding_metrics,
    iou,
    normalize_answer,
    token_f1,
    token_recall,
)


def test_normalize_answer_lowercases_strips_punctuation_and_articles():
    assert normalize_answer("The Revenue Grew, 42%!") == "revenue grew 42"


def test_normalize_answer_replaces_hyphen_with_space_instead_of_deleting_it():
    # measured against live SlideVQA data: deleting punctuation merged
    # "easy-to-use" into "easytouse", which no longer matched "easy to use".
    assert normalize_answer("easy-to-use") == "easy to use"


def test_normalize_answer_preserves_a_decimal_point_between_digits():
    # measured against live SlideVQA data: stripping the "." collapsed
    # "6.0" into "60", colliding with the unrelated literal number 60.
    assert normalize_answer("6.0") == "6.0"


def test_normalize_answer_still_replaces_a_non_decimal_period_with_space():
    assert normalize_answer("Paris.") == "paris"


def test_normalize_answer_folds_a_lone_number_word_to_its_digit():
    assert normalize_answer("There are four items") == "there are 4 items"


def test_normalize_answer_folds_a_number_word_plus_magnitude_into_one_token():
    # measured against live SlideVQA data: the reader said "five million"
    # for a reference written "5M" -- factually identical, scored zero by
    # every token-based metric because no digit token ever equals "five".
    assert normalize_answer("Five million orders") == "5m orders"


def test_normalize_answer_leaves_a_bare_digit_answer_alone():
    assert normalize_answer("5M") == "5m"


def test_contains_match_true_for_a_comma_list_reference_stated_as_separate_sentences():
    # measured against live SlideVQA data: token_recall was already 1.0 here,
    # but whole-string containment failed because the reader stated each
    # item in its own sentence instead of joining them with commas.
    prediction = "KMC MAG Group is one of the authors. Savills is one of the authors. ECCP is one of the authors."
    assert contains_match(prediction, "KMC MAG Group, savills, eccp") is True


def test_contains_match_false_for_a_comma_list_reference_missing_one_item():
    prediction = "KMC MAG Group is one of the authors. Savills is one of the authors."
    assert contains_match(prediction, "KMC MAG Group, savills, eccp") is False


def test_contains_match_treats_a_trailing_decimal_zero_as_the_same_number():
    # measured against live SlideVQA data: reference "6.0" against a
    # predicted "6 billion USD" -- the same fact, formatted without the
    # trailing ".0", which plain substring containment scored as wrong.
    assert contains_match("In 2014, CAPEX was about 6 billion USD.", "6.0") is True


def test_contains_match_still_false_when_the_number_is_actually_different():
    assert contains_match("The rate in Tokyo is 3.49%.", "3.65") is False


def test_exact_match_ignores_case_articles_and_punctuation():
    assert exact_match("The answer is Paris.", "answer is paris") is True


def test_exact_match_false_on_different_answer():
    assert exact_match("Paris", "London") is False


def test_token_f1_is_one_on_a_perfect_match():
    assert token_f1("Revenue grew 42 percent", "revenue grew 42 percent") == 1.0


def test_token_f1_partial_overlap():
    # prediction: {revenue, grew, 42} ; reference: {revenue, grew, 42, percent}
    # precision = 3/3 = 1.0, recall = 3/4 = 0.75, F1 = 2*1.0*0.75/1.75
    f1 = token_f1("Revenue grew 42", "revenue grew 42 percent")
    assert abs(f1 - (2 * 1.0 * 0.75 / 1.75)) < 1e-9


def test_token_f1_is_zero_on_no_overlap():
    assert token_f1("apples", "oranges") == 0.0


def test_token_f1_handles_empty_prediction():
    assert token_f1("", "revenue grew") == 0.0


def test_contains_match_true_when_the_narrative_answer_wraps_the_terse_reference():
    # the exact failure mode this metric exists for: a narrative reader
    # answer that states the correct fact but pads it with extra words
    # fails exact_match while still being correct.
    assert contains_match("KMC MAG Group employs over 100 staff.", "Over 100") is True


def test_contains_match_false_when_the_reference_is_not_in_the_prediction():
    assert contains_match("KMC MAG Group is a property firm.", "Over 100") is False


def test_contains_match_ignores_case_articles_and_punctuation():
    assert contains_match("The city is Paris, apparently.", "the paris") is True


def test_contains_match_true_when_a_terse_prediction_is_inside_a_longer_reference_phrase():
    # measured against live SlideVQA data (baseline_terse arm): a correct
    # terse prediction against a reference that is itself the longer,
    # descriptive phrase -- the inverse of the narrative-vs-terse case
    # above, and the one-directional check misses it.
    assert contains_match("grave health hazard", "POSES A GRAVE HEALTH HAZARD") is True


def test_contains_match_true_when_a_terse_prediction_is_a_prefix_of_the_reference():
    assert contains_match("connections", "connections from people to people") is True


def test_contains_match_word_boundary_stops_a_short_prediction_matching_inside_an_unrelated_word():
    # "cat" is a character substring of "category" but not the same word --
    # a raw bidirectional `in` check (instead of word-boundary regex) would
    # wrongly score this True.
    assert contains_match("cat", "category") is False


def test_contains_match_false_when_normalize_answer_strips_the_prediction_to_nothing():
    # normalize_answer drops "a" as an article, leaving an empty
    # normalized prediction. An empty regex pattern matches trivially
    # inside any string, so this must be guarded explicitly rather than
    # left to fall through the word-boundary check.
    assert contains_match("a", "banana") is False


def test_token_recall_is_one_when_prediction_is_a_superset_of_reference_tokens():
    assert token_recall("Revenue grew 42 percent last year", "revenue grew 42 percent") == 1.0


def test_token_recall_partial_overlap():
    # prediction: {revenue, grew, 42} ; reference: {revenue, grew, 42, percent}
    recall = token_recall("Revenue grew 42", "revenue grew 42 percent")
    assert abs(recall - 0.75) < 1e-9


def test_token_recall_is_zero_on_no_overlap():
    assert token_recall("apples", "oranges") == 0.0


def test_token_recall_handles_empty_reference():
    assert token_recall("revenue grew", "") == 0.0


def test_iou_of_identical_boxes_is_one():
    box = (0.1, 0.1, 0.5, 0.5)
    assert iou(box, box) == 1.0


def test_iou_of_disjoint_boxes_is_zero():
    assert iou((0.0, 0.0, 0.1, 0.1), (0.5, 0.5, 0.6, 0.6)) == 0.0


def test_iou_of_partially_overlapping_boxes():
    # a: [0,0,0.2,0.2] area 0.04; b: [0.1,0.1,0.3,0.3] area 0.04
    # intersection: [0.1,0.1,0.2,0.2] area 0.01; union = 0.04+0.04-0.01 = 0.07
    v = iou((0.0, 0.0, 0.2, 0.2), (0.1, 0.1, 0.3, 0.3))
    assert abs(v - (0.01 / 0.07)) < 1e-9


def test_grounding_metrics_scores_a_missing_prediction_as_a_miss():
    """predicted_bbox=None (nothing cited, or the claim was withheld) must
    count as IoU 0 against the gold box, not be dropped from the denominator --
    otherwise a system that cites nothing would score a perfect mean IoU over
    an empty set."""
    gold = (0.1, 0.1, 0.5, 0.5)
    result = grounding_metrics([(None, gold)])
    assert result == GroundingScore(mean_iou=0.0, hit_rate=0.0, n_scored=1)


def test_grounding_metrics_hit_rate_uses_the_given_threshold():
    gold = (0.0, 0.0, 0.2, 0.2)
    close_hit = (0.0, 0.0, 0.18, 0.18)  # high IoU, above 0.25
    near_miss = (0.0, 0.0, 0.05, 0.05)  # low IoU, below 0.25
    result = grounding_metrics([(close_hit, gold), (near_miss, gold)], threshold=0.25)
    assert result.hit_rate == 0.5
    assert result.n_scored == 2


def test_grounding_metrics_on_empty_input():
    assert grounding_metrics([]) == GroundingScore(mean_iou=0.0, hit_rate=0.0, n_scored=0)


def test_abstention_metrics_all_correct_and_answered():
    result = abstention_metrics(["correct", "correct", "correct"])
    assert result == AbstentionScore(
        coverage=1.0, confident_wrong_rate=0.0, n_total=3, n_answered=3, n_wrong=0
    )


def test_abstention_metrics_counts_wrong_answers_shown_as_confident_wrong():
    # 4 total, 1 abstained (not covered), 3 answered, 1 of those wrong
    result = abstention_metrics(["correct", "wrong", "correct", "abstained"])
    assert result.coverage == 0.75
    assert abs(result.confident_wrong_rate - (1 / 3)) < 1e-9
    assert result.n_total == 4
    assert result.n_answered == 3
    assert result.n_wrong == 1


def test_abstention_metrics_all_abstained_has_zero_coverage_and_zero_confident_wrong():
    """Zero coverage, not a division error: nothing was shown, so there is
    nothing to be confidently wrong about."""
    result = abstention_metrics(["abstained", "abstained"])
    assert result.coverage == 0.0
    assert result.confident_wrong_rate == 0.0


def test_abstention_metrics_on_empty_input():
    result = abstention_metrics([])
    assert result == AbstentionScore(
        coverage=0.0, confident_wrong_rate=0.0, n_total=0, n_answered=0, n_wrong=0
    )

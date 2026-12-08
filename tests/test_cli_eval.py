"""vvrag eval prepare / vvrag eval run argument parsing. Full execution needs
a live HF token, network, Tesseract, and (for `run --arm verified`) live
reader/verifier API keys -- this test file only pins the CLI surface (the
parser accepts the right arguments and routes to the right function), not a
live end-to-end run.
"""

import argparse
import json
from pathlib import Path

from visual_verify.cli import build_parser


def test_eval_prepare_wires_render_dpi_pages_dir_and_deck_count_into_prepare_pool(
    tmp_path, monkeypatch
):
    """Regression test for the class of bug commit 92e744e fixed: dpi was
    silently dropped between cmd_eval_prepare and prepare_pool. Runs
    cmd_eval_prepare for real, with prepare_pool itself intercepted so it
    just records the kwargs it was called with instead of doing real work,
    and asserts on those ACTUAL kwargs -- not just that the CLI parses.
    """
    from visual_verify import cli

    monkeypatch.setenv("VVRAG_DB_URL", f"sqlite:///{tmp_path / 'i.db'}")
    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VVRAG_QDRANT_URL", ":memory:")
    monkeypatch.delenv("VVRAG_QDRANT_API_KEY", raising=False)
    monkeypatch.setenv("VVRAG_FAKE_EMBEDDER", "1")
    monkeypatch.setenv("VVRAG_RENDER_DPI", "222")
    monkeypatch.setenv("HUGGINGFACEHUB_ACCESS_TOKEN", "fake-token-for-test")

    recorded = {}

    def fake_prepare_pool(**kwargs):
        recorded.update(kwargs)

    # cmd_eval_prepare does `from visual_verify.eval.orchestrator import
    # prepare_pool` INSIDE its own body, so the name it resolves at call
    # time is the attribute on visual_verify.eval.orchestrator, not on
    # visual_verify.cli -- patch it there.
    monkeypatch.setattr("visual_verify.eval.orchestrator.prepare_pool", fake_prepare_pool)

    def fake_load_slidevqa_rows(token):
        return [{"deck_name": "deck_a", "question": "q", "answer": "a", "evidence_pages": [1]}]

    # Same reasoning: cmd_eval_prepare imports load_slidevqa_rows from
    # visual_verify.eval.hf_client inside its own body.
    monkeypatch.setattr("visual_verify.eval.hf_client.load_slidevqa_rows", fake_load_slidevqa_rows)

    settings = cli.Settings.from_env()
    args = argparse.Namespace(decks=7)

    assert cli.cmd_eval_prepare(args) == 0

    assert recorded["n_decks"] == 7
    assert recorded["dpi"] == 222
    assert recorded["pages_dir"] == settings.pages_dir
    assert recorded["pool_dir"] == settings.data_dir / "slidevqa"
    assert recorded["manifest_path"] == settings.data_dir / "slidevqa_manifest.jsonl"
    assert recorded["questions_by_deck"] == {"deck_a": fake_load_slidevqa_rows("x")}


def test_eval_prepare_parses_with_default_deck_count():
    args = build_parser().parse_args(["eval", "prepare"])
    assert args.command == "eval"
    assert args.eval_command == "prepare"
    assert args.decks == 15


def test_eval_prepare_parses_a_custom_deck_count():
    args = build_parser().parse_args(["eval", "prepare", "--decks", "5"])
    assert args.decks == 5


def test_eval_run_requires_an_arm():
    import pytest

    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "run"])


def test_eval_run_parses_each_valid_arm():
    for arm in ("baseline", "grounded", "verified", "all"):
        args = build_parser().parse_args(["eval", "run", "--arm", arm])
        assert args.arm == arm


def test_eval_run_rejects_an_unknown_arm():
    import pytest

    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "run", "--arm", "nonsense"])


def test_eval_run_terse_defaults_to_false_and_parses_when_set():
    args = build_parser().parse_args(["eval", "run", "--arm", "baseline"])
    assert args.terse is False

    args = build_parser().parse_args(["eval", "run", "--arm", "baseline", "--terse"])
    assert args.terse is True


def test_already_scored_is_empty_for_a_missing_file(tmp_path: Path):
    from visual_verify.cli import _already_scored

    assert _already_scored(tmp_path / "does_not_exist.jsonl") == set()


def test_already_scored_reads_question_text_from_existing_rows(tmp_path: Path):
    from visual_verify.cli import _already_scored

    path = tmp_path / "results.jsonl"
    path.write_text('{"question": "q1", "other": 1}\n{"question": "q2", "other": 2}\n')

    assert _already_scored(path) == {"q1", "q2"}


def test_append_result_writes_one_json_line_and_is_readable_by_already_scored(tmp_path: Path):
    from visual_verify.cli import _already_scored, _append_result
    from visual_verify.eval.harness import ArmResult

    path = tmp_path / "results.jsonl"
    result_a = ArmResult(
        arm="baseline",
        question="q1",
        reference_answer="a1",
        predicted_answer="a1",
        abstained=False,
        predicted_bbox=None,
        gold_bbox=(0.1, 0.1, 0.5, 0.15),
    )
    result_b = ArmResult(
        arm="baseline",
        question="q2",
        reference_answer="a2",
        predicted_answer="a2",
        abstained=False,
        predicted_bbox=None,
        gold_bbox=None,
    )

    _append_result(path, result_a)
    _append_result(path, result_b)

    lines = path.read_text().splitlines()
    assert len(lines) == 2
    import json

    row = json.loads(lines[0])
    assert row["question"] == "q1"
    assert row["gold_bbox"] == [0.1, 0.1, 0.5, 0.15]
    assert _already_scored(path) == {"q1", "q2"}


def test_already_scored_skips_a_malformed_trailing_line(tmp_path: Path):
    from visual_verify.cli import _already_scored

    path = tmp_path / "results.jsonl"
    path.write_text('{"question": "q1", "other": 1}\n{"question": "q2", "othe')  # truncated

    assert _already_scored(path) == {"q1"}


def test_run_arm_baseline_scores_every_question_and_skips_none(tmp_path: Path):
    from visual_verify.agent.schemas import ClaimList, DraftedClaim
    from visual_verify.agent.types import FakeChat
    from visual_verify.cli import _already_scored, _run_arm
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.ingest.boxes import BoxRecord

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=Path("p1.png"),
        gold_bbox=None,
    )
    q2 = EvalQuestion(
        question="q2",
        reference_answer="a2",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a2")],
        image_path=Path("p2.png"),
        gold_bbox=None,
    )
    reader_chat = FakeChat(
        "m",
        [
            ClaimList(claims=[DraftedClaim(text="a1", starts_paragraph=True)]),
            ClaimList(claims=[DraftedClaim(text="a2", starts_paragraph=True)]),
        ],
    )
    results_path = tmp_path / "results.jsonl"

    _run_arm([q1, q2], "baseline", results_path, reader_chat, verifier_chat=None, rate_limiter=None)

    assert _already_scored(results_path) == {"q1", "q2"}
    assert len(reader_chat.calls) == 2


def test_run_arm_skips_a_question_already_in_the_results_file(tmp_path: Path):
    from visual_verify.agent.types import FakeChat
    from visual_verify.cli import _append_result, _run_arm
    from visual_verify.eval.harness import ArmResult, EvalQuestion
    from visual_verify.ingest.boxes import BoxRecord

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=Path("p1.png"),
        gold_bbox=None,
    )
    results_path = tmp_path / "results.jsonl"
    _append_result(
        results_path,
        ArmResult(
            arm="baseline",
            question="q1",
            reference_answer="a1",
            predicted_answer="a1",
            abstained=False,
            predicted_bbox=None,
            gold_bbox=None,
        ),
    )
    reader_chat = FakeChat("m", [])  # must NOT be called -- q1 is already scored

    _run_arm([q1], "baseline", results_path, reader_chat, verifier_chat=None, rate_limiter=None)

    assert reader_chat.calls == []


def test_run_arm_verified_paces_calls_through_the_rate_limiter(tmp_path: Path):
    from visual_verify.agent.schemas import ClaimList, DraftedClaim, Verdict
    from visual_verify.agent.types import FakeChat
    from visual_verify.cli import _run_arm
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.rate_limit import RateLimiter
    from visual_verify.ingest.boxes import BoxRecord

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=Path("p1.png"),
        gold_bbox=None,
    )
    reader_chat = FakeChat(
        "m", [ClaimList(claims=[DraftedClaim(text="a1", starts_paragraph=True)])]
    )
    verifier_chat = FakeChat("v", [Verdict(label="supported", confidence=0.9, reason="ok")])
    wait_calls = []
    limiter = RateLimiter(max_per_minute=25, now=lambda: 0.0, sleep=lambda s: None)
    limiter.wait = lambda: wait_calls.append(1)
    results_path = tmp_path / "results.jsonl"

    _run_arm([q1], "verified", results_path, reader_chat, verifier_chat, limiter)

    assert wait_calls == [1]
    assert len(verifier_chat.calls) == 1


def test_run_arm_retries_a_raising_question_before_scoring_it_abstained(tmp_path: Path):
    """Live models can return an invalid/empty structured response for a
    specific claim (observed from the Groq verifier), and temperature=0
    does not guarantee the provider is deterministic call to call. A
    question that always fails must be retried QUESTION_RETRY_ATTEMPTS
    times -- not just once -- before it is scored abstained, and it must
    not abort the run for the next question."""
    from visual_verify.agent.schemas import ClaimList, DraftedClaim
    from visual_verify.cli import QUESTION_RETRY_ATTEMPTS, _already_scored, _run_arm
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.ingest.boxes import BoxRecord

    class AlwaysRaisingByPageChat:
        """Raises for every call whose image is p1.png, succeeds for p2.png.
        Counts calls per image so the test can assert the retry count."""

        model_id = "m"

        def __init__(self):
            self.calls_per_page: dict[str, int] = {}

        def structured(self, prompt, image_paths, schema):
            key = str(image_paths[0])
            self.calls_per_page[key] = self.calls_per_page.get(key, 0) + 1
            if key == "p1.png":
                raise ValueError("json_validate_failed")
            return ClaimList(claims=[DraftedClaim(text="a2", starts_paragraph=True)])

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=Path("p1.png"),
        gold_bbox=None,
    )
    q2 = EvalQuestion(
        question="q2",
        reference_answer="a2",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a2")],
        image_path=Path("p2.png"),
        gold_bbox=None,
    )
    reader_chat = AlwaysRaisingByPageChat()
    results_path = tmp_path / "results.jsonl"

    _run_arm([q1, q2], "baseline", results_path, reader_chat, verifier_chat=None, rate_limiter=None)

    assert reader_chat.calls_per_page["p1.png"] == QUESTION_RETRY_ATTEMPTS
    assert reader_chat.calls_per_page["p2.png"] == 1
    assert _already_scored(results_path) == {"q1", "q2"}
    rows = [json.loads(line) for line in results_path.read_text().splitlines()]
    q1_row = next(r for r in rows if r["question"] == "q1")
    q2_row = next(r for r in rows if r["question"] == "q2")
    assert q1_row["abstained"] is True
    assert q1_row["predicted_answer"] == ""
    assert q2_row["abstained"] is False
    assert q2_row["predicted_answer"] == "a2"


def test_run_arm_succeeds_on_a_later_retry_attempt_without_abstaining(tmp_path: Path):
    """A question that raises on its first attempt but succeeds on a later
    one must be scored on that successful result, not abstained -- proves
    the retry loop is not just swallowing failures into abstention."""
    from visual_verify.agent.schemas import ClaimList, DraftedClaim
    from visual_verify.cli import _run_arm
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.ingest.boxes import BoxRecord

    class FlakyThenOkChat:
        model_id = "m"

        def __init__(self):
            self.calls = 0

        def structured(self, prompt, image_paths, schema):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("json_validate_failed")
            return ClaimList(claims=[DraftedClaim(text="a1", starts_paragraph=True)])

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=Path("p1.png"),
        gold_bbox=None,
    )
    reader_chat = FlakyThenOkChat()
    results_path = tmp_path / "results.jsonl"

    _run_arm([q1], "baseline", results_path, reader_chat, verifier_chat=None, rate_limiter=None)

    assert reader_chat.calls == 2
    rows = [json.loads(line) for line in results_path.read_text().splitlines()]
    assert rows[0]["abstained"] is False
    assert rows[0]["predicted_answer"] == "a1"


def test_compute_arm_metrics_for_baseline_has_no_abstention_keys(tmp_path: Path):
    from visual_verify.cli import _compute_arm_metrics

    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"question": "q1", "reference_answer": "42", "predicted_answer": "42", '
        '"abstained": false, "predicted_bbox": null, "gold_bbox": null}\n'
    )

    metrics = _compute_arm_metrics(path, "baseline")

    assert metrics["n_questions"] == 1
    assert metrics["exact_match"] == 1.0
    assert metrics["token_f1"] == 1.0
    assert metrics["n_grounded"] == 0
    assert "coverage" not in metrics
    assert "confident_wrong_rate" not in metrics


def test_compute_arm_metrics_for_verified_includes_abstention(tmp_path: Path):
    from visual_verify.cli import _compute_arm_metrics

    path = tmp_path / "results.jsonl"
    # q1: answered correctly, has a gold box, predicted box matches exactly (IoU 1.0)
    # q2: abstained, no gold box
    path.write_text(
        '{"question": "q1", "reference_answer": "42", "predicted_answer": "42", '
        '"abstained": false, "predicted_bbox": [0.1, 0.1, 0.5, 0.15], '
        '"gold_bbox": [0.1, 0.1, 0.5, 0.15]}\n'
        '{"question": "q2", "reference_answer": "7", "predicted_answer": "not on page", '
        '"abstained": true, "predicted_bbox": null, "gold_bbox": null}\n'
    )

    metrics = _compute_arm_metrics(path, "verified")

    assert metrics["n_questions"] == 2
    assert metrics["mean_iou"] == 1.0
    assert metrics["hit_rate"] == 1.0
    assert metrics["n_grounded"] == 1
    assert metrics["coverage"] == 0.5
    assert metrics["confident_wrong_rate"] == 0.0


def test_compute_arm_metrics_uses_contains_match_not_exact_match_for_confident_wrong_rate(
    tmp_path,
):
    """A shown answer that is contains_match-correct but not exact_match-
    correct (different phrasing, same fact) must count as "correct" for
    confident_wrong_rate, not "wrong" -- exact_match is stricter than the
    project's own tolerant containment metric and should not be the bar
    a verified answer is held to.
    """
    from visual_verify import cli
    from visual_verify.eval.harness import ArmResult

    results_path = tmp_path / "results.jsonl"
    rows = [
        ArmResult(
            arm="verified",
            question="q1",
            reference_answer="Over 100",
            # contains_match-true (via the pre-existing narrative-wraps-
            # terse-reference case), exact_match-false.
            predicted_answer="KMC MAG Group employs over 100 staff.",
            abstained=False,
            predicted_bbox=None,
            gold_bbox=None,
        ),
        ArmResult(
            arm="verified",
            question="q2",
            reference_answer="Taipei",
            # genuinely wrong under both metrics.
            predicted_answer="Jakarta",
            abstained=False,
            predicted_bbox=None,
            gold_bbox=None,
        ),
    ]
    for r in rows:
        cli._append_result(results_path, r)

    metrics = cli._compute_arm_metrics(results_path, "verified")

    # 2 answered, 1 wrong (q2) -> confident_wrong_rate = 1/2 = 0.5.
    # Under the OLD exact_match-based classification both q1 and q2 would
    # count as wrong (q1 fails exact_match despite being correct), giving
    # confident_wrong_rate = 1.0 -- this assertion is what distinguishes
    # the fix from the pre-fix behavior.
    assert metrics["confident_wrong_rate"] == 0.5


def test_compute_arm_metrics_excludes_error_rows_and_reports_their_count(tmp_path: Path):
    """A row with error=True is cli.py's exhausted-retries fallback -- a
    provider failure, not the rubric abstaining -- and must not bias any
    metric. q2 is wrong on every axis (unanswered, no grounding, would-be
    confident-wrong if counted); it must be invisible to every number
    except n_errors."""
    from visual_verify.cli import _compute_arm_metrics

    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"question": "q1", "reference_answer": "42", "predicted_answer": "42", '
        '"abstained": false, "predicted_bbox": [0.1, 0.1, 0.5, 0.15], '
        '"gold_bbox": [0.1, 0.1, 0.5, 0.15], "error": false}\n'
        '{"question": "q2", "reference_answer": "7", "predicted_answer": "", '
        '"abstained": true, "predicted_bbox": null, "gold_bbox": [0.6, 0.6, 0.9, 0.65], '
        '"error": true}\n'
    )

    metrics = _compute_arm_metrics(path, "verified")

    assert metrics["n_questions"] == 1
    assert metrics["n_errors"] == 1
    assert metrics["exact_match"] == 1.0
    assert metrics["mean_iou"] == 1.0
    assert metrics["n_grounded"] == 1
    assert metrics["coverage"] == 1.0
    assert metrics["confident_wrong_rate"] == 0.0


def test_compute_arm_metrics_on_empty_results_file(tmp_path: Path):
    from visual_verify.cli import _compute_arm_metrics

    path = tmp_path / "results.jsonl"
    path.write_text("")

    metrics = _compute_arm_metrics(path, "baseline")

    assert metrics["n_questions"] == 0
    assert metrics["n_errors"] == 0
    assert metrics["exact_match"] == 0.0
    assert metrics["token_f1"] == 0.0


def test_eval_run_wires_arm_via_run_arm_and_compute_arm_metrics(tmp_path, monkeypatch):
    """Regression-shaped test matching the pattern that caught commit
    92e744e's dpi bug: intercept the two helpers cmd_eval_run must call and
    assert on what it actually passed them, not just that it runs."""
    import argparse

    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    monkeypatch.setenv("VVRAG_VERIFIER_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VVRAG_VERIFIER_BASE_URL", "http://localhost:0")
    monkeypatch.setenv("VVRAG_VERIFIER_API_KEY", "fake-for-test")

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    recorded_run_arm = []
    recorded_metrics_calls = []

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        recorded_run_arm.append((questions, arm, results_path))

    def fake_compute_arm_metrics(results_path, arm):
        recorded_metrics_calls.append((results_path, arm))
        return {
            "n_questions": 1,
            "exact_match": 1.0,
            "token_f1": 1.0,
            "mean_iou": 0.0,
            "hit_rate": 0.0,
            "n_grounded": 0,
        }

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)
    monkeypatch.setattr(cli, "_compute_arm_metrics", fake_compute_arm_metrics)

    args = argparse.Namespace(arm="baseline", terse=False)
    result = cli.cmd_eval_run(args)

    assert result == 0
    assert len(recorded_run_arm) == 1
    assert recorded_run_arm[0][1] == "baseline"
    assert recorded_run_arm[0][2] == tmp_path / "eval_results_baseline.jsonl"
    assert len(recorded_metrics_calls) == 1
    assert (tmp_path / "eval_report.json").exists()


def test_eval_run_terse_flag_reaches_run_arm_and_uses_a_separate_report_key(
    tmp_path, monkeypatch
):
    """Regression-shaped like the dpi-wiring test above: --terse must reach
    _run_arm's terse parameter and must not share a results file or report
    key with a narrative run of the same arm, or the two would corrupt each
    other's resumability (same question text, different predicted_answer
    semantics)."""
    import argparse

    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    recorded_run_arm = []

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        recorded_run_arm.append((results_path, terse))

    def fake_compute_arm_metrics(results_path, arm):
        return {"n_questions": 1, "exact_match": 1.0}

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)
    monkeypatch.setattr(cli, "_compute_arm_metrics", fake_compute_arm_metrics)

    args = argparse.Namespace(arm="baseline", terse=True)
    result = cli.cmd_eval_run(args)

    assert result == 0
    assert len(recorded_run_arm) == 1
    results_path, terse = recorded_run_arm[0]
    assert terse is True
    assert results_path == tmp_path / "eval_results_baseline_terse.jsonl"
    report = json.loads((tmp_path / "eval_report.json").read_text())
    assert "baseline_terse" in report
    assert "baseline" not in report


def test_eval_run_reports_a_missing_api_key_cleanly(tmp_path, monkeypatch, capsys):
    """cmd_eval_run must guard its make_chat calls the same way cmd_ask
    does: a missing reader API key should print a one-line message, not a
    raw traceback out of the model client."""
    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # reader key deliberately missing

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    args = argparse.Namespace(arm="baseline", terse=False)
    result = cli.cmd_eval_run(args)

    assert result == 1
    assert "cannot build the models" in capsys.readouterr().out


def test_eval_run_writes_the_report_incrementally_per_arm(tmp_path, monkeypatch):
    """eval_report.json must be updated after EACH arm finishes, not once
    after the whole `for arm in arms` loop, so a crash partway through a
    multi-arm sweep does not discard metrics already computed for earlier
    arms. Runs a single `cmd_eval_run(arm="all")` call, which sweeps all
    three arms in one loop, with `_run_arm` and `_compute_arm_metrics`
    intercepted. The fake `_compute_arm_metrics` re-reads report_path from
    disk on every call it makes (one per arm): by the time it is called for
    the grounded and verified arms, the file on disk must already contain
    the entries for the arms already processed earlier in the SAME loop.
    That is only possible if the write happens inside the loop body, right
    after each arm finishes, rather than once after the loop ends."""
    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    monkeypatch.setenv("VVRAG_VERIFIER_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VVRAG_VERIFIER_BASE_URL", "http://localhost:0")
    monkeypatch.setenv("VVRAG_VERIFIER_API_KEY", "fake-for-test")

    # arm="all" includes grounded/verified, so cmd_eval_run now also builds
    # the visual-fallback embedder/index. Stub both -- this test only cares
    # about the report being written incrementally, not about the visual path.
    monkeypatch.setattr(cli, "_make_index_for_collection", lambda settings, collection: None)
    monkeypatch.setattr(cli, "_make_embedder", lambda settings: type("F", (), {"embed_query": None})())

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    report_path = tmp_path / "eval_report.json"
    seen_on_disk_before_each_call = []

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        pass

    def fake_compute_arm_metrics(results_path, arm):
        on_disk = json.loads(report_path.read_text()) if report_path.exists() else {}
        seen_on_disk_before_each_call.append(dict(on_disk))
        return {
            "n_questions": 1,
            "exact_match": 1.0,
            "token_f1": 1.0,
            "mean_iou": 0.0,
            "hit_rate": 0.0,
            "n_grounded": 0,
        }

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)
    monkeypatch.setattr(cli, "_compute_arm_metrics", fake_compute_arm_metrics)

    args = argparse.Namespace(arm="all", terse=False)
    cli.cmd_eval_run(args)

    assert len(seen_on_disk_before_each_call) == 3
    # baseline's metrics must already be on disk by the time the grounded
    # arm's _compute_arm_metrics runs, and both must be on disk by verified.
    assert "baseline" in seen_on_disk_before_each_call[1]
    assert "baseline" in seen_on_disk_before_each_call[2]
    assert "grounded" in seen_on_disk_before_each_call[2]


def _write_manifest_of(tmp_path: Path, names: list[str]):
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    questions = [
        EvalQuestion(
            question=name,
            reference_answer="a",
            page=0,
            boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a")],
            image_path=tmp_path / f"{name}.png",
            gold_bbox=None,
        )
        for name in names
    ]
    write_manifest(questions, tmp_path / "slidevqa_manifest.jsonl")


def test_eval_run_target_backfills_an_error_question_from_the_pool(tmp_path, monkeypatch):
    """--target N splits the manifest into a scored primary slice (the
    first N) and a backfill pool (the rest). A question that comes back
    error=True in the primary run is replaced by the next pool question,
    through every arm in this invocation, so the final scored count still
    reaches N and the infra failure never enters the metrics."""
    import argparse

    from visual_verify import cli
    from visual_verify.cli import _append_result
    from visual_verify.eval.harness import ArmResult

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    _write_manifest_of(tmp_path, ["q1", "q2", "q3"])

    calls = []

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        calls.append([q.question for q in questions])
        for q in questions:
            is_error = q.question == "q1"
            _append_result(
                results_path,
                ArmResult(
                    arm=arm,
                    question=q.question,
                    reference_answer=q.reference_answer,
                    predicted_answer="" if is_error else "a",
                    abstained=is_error,
                    predicted_bbox=None,
                    gold_bbox=None,
                    error=is_error,
                ),
            )

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)

    args = argparse.Namespace(arm="baseline", terse=False, target=2)
    result = cli.cmd_eval_run(args)

    assert result == 0
    assert calls == [["q1", "q2"], ["q3"]]

    rows = [
        json.loads(line)
        for line in (tmp_path / "eval_results_baseline.jsonl").read_text().splitlines()
    ]
    assert {r["question"] for r in rows} == {"q1", "q2", "q3"}
    assert next(r for r in rows if r["question"] == "q1")["error"] is True

    report = json.loads((tmp_path / "eval_report.json").read_text())
    assert report["baseline"]["n_questions"] == 2
    assert report["baseline"]["n_errors"] == 1


def test_eval_run_target_skips_backfill_when_the_primary_run_has_no_errors(tmp_path, monkeypatch):
    """No infra failures in the primary slice means no second _run_arm call
    -- the backfill pool must stay untouched."""
    import argparse

    from visual_verify import cli
    from visual_verify.cli import _append_result
    from visual_verify.eval.harness import ArmResult

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    _write_manifest_of(tmp_path, ["q1", "q2", "q3"])

    calls = []

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        calls.append([q.question for q in questions])
        for q in questions:
            _append_result(
                results_path,
                ArmResult(
                    arm=arm,
                    question=q.question,
                    reference_answer=q.reference_answer,
                    predicted_answer="a",
                    abstained=False,
                    predicted_bbox=None,
                    gold_bbox=None,
                    error=False,
                ),
            )

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)

    args = argparse.Namespace(arm="baseline", terse=False, target=2)
    cli.cmd_eval_run(args)

    assert calls == [["q1", "q2"]]


def test_eval_run_target_warns_when_the_backfill_pool_cannot_cover_every_error(
    tmp_path, monkeypatch, capsys
):
    """Two errors in the primary slice but only one question left in the
    pool: the run must still finish (not crash), backfill what it can, and
    print that the final scored count is short -- never a silent drop."""
    import argparse

    from visual_verify import cli
    from visual_verify.cli import _append_result
    from visual_verify.eval.harness import ArmResult

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    _write_manifest_of(tmp_path, ["q1", "q2", "q3"])

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        for q in questions:
            _append_result(
                results_path,
                ArmResult(
                    arm=arm,
                    question=q.question,
                    reference_answer=q.reference_answer,
                    predicted_answer="",
                    abstained=True,
                    predicted_bbox=None,
                    gold_bbox=None,
                    error=True,
                ),
            )

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)

    args = argparse.Namespace(arm="baseline", terse=False, target=2)
    result = cli.cmd_eval_run(args)

    assert result == 0
    assert "backfill pool exhausted" in capsys.readouterr().out


def test_fetch_page_vectors_returns_none_pair_when_the_page_is_not_embedded():
    from visual_verify.retrieval.index import QdrantIndex

    from visual_verify import cli

    index = QdrantIndex(url=":memory:", api_key=None, collection="fetch_test")
    index.ensure_collection()

    vectors, grid = cli._fetch_page_vectors(index, "a" * 64, 0)

    assert vectors is None
    assert grid is None


def test_fetch_page_vectors_reconstructs_grid_and_vectors_from_a_real_payload():
    from visual_verify.retrieval.index import QdrantIndex
    from visual_verify.retrieval.types import FakeEmbedder

    from visual_verify import cli

    index = QdrantIndex(url=":memory:", api_key=None, collection="fetch_test_2")
    index.ensure_collection()
    embedder = FakeEmbedder()
    sha = "b" * 64
    emb = embedder.embed_page("p0.png", (100, 200))
    index.upsert_page(sha, 0, f"{sha}/p0.png", emb, embedder.provenance)

    vectors, grid = cli._fetch_page_vectors(index, sha, 0)

    assert vectors.shape[0] == emb.vectors.shape[0]
    assert grid.n_x == emb.grid.n_x
    assert grid.n_y == emb.grid.n_y
    assert grid.offset == emb.grid.offset
    assert grid.n_vectors == vectors.shape[0]


def test_run_arm_forwards_embed_query_and_fetch_page_vectors_to_run_grounded(tmp_path, monkeypatch):
    from visual_verify import cli
    from visual_verify.eval.harness import ArmResult, EvalQuestion
    from visual_verify.ingest.boxes import BoxRecord

    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    results_path = tmp_path / "results.jsonl"
    captured = {}

    def fake_run_grounded(chat, q, terse=False, embed_query=None, fetch_page_vectors=None):
        captured["embed_query"] = embed_query
        captured["fetch_page_vectors"] = fetch_page_vectors
        return ArmResult(
            arm="grounded",
            question=q.question,
            reference_answer=q.reference_answer,
            predicted_answer="x",
            abstained=False,
            predicted_bbox=None,
            gold_bbox=None,
        )

    monkeypatch.setattr("visual_verify.eval.harness.run_grounded", fake_run_grounded)

    sentinel_embed = lambda text: None
    sentinel_fetch = lambda question: (None, None)
    cli._run_arm(
        [q1],
        "grounded",
        results_path,
        reader_chat=None,
        verifier_chat=None,
        rate_limiter=None,
        terse=False,
        embed_query=sentinel_embed,
        fetch_page_vectors=sentinel_fetch,
    )

    assert captured["embed_query"] is sentinel_embed
    assert captured["fetch_page_vectors"] is sentinel_fetch


def test_eval_run_baseline_only_never_builds_an_embedder_or_index(tmp_path, monkeypatch):
    """--arm baseline must stay free of the GPU model load and the Qdrant
    connection -- the embedder/index are only useful to grounded/verified.
    """
    import argparse

    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("baseline-only run must not build an embedder or index")

    monkeypatch.setattr(cli, "_make_index", fail_if_called)
    monkeypatch.setattr(cli, "_make_embedder", fail_if_called)

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        assert embed_query is None
        assert fetch_page_vectors is None

    def fake_compute_arm_metrics(results_path, arm):
        return {"n_questions": 1, "exact_match": 1.0}

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)
    monkeypatch.setattr(cli, "_compute_arm_metrics", fake_compute_arm_metrics)

    args = argparse.Namespace(arm="baseline", terse=False)
    assert cli.cmd_eval_run(args) == 0


def test_eval_run_grounded_fetches_page_vectors_from_the_slidevqa_eval_collection(
    tmp_path, monkeypatch
):
    """Regression test: cmd_eval_prepare writes the pool's page vectors into
    a Qdrant collection named "slidevqa_eval"
    (_make_index_for_collection(settings, "slidevqa_eval")), separate from
    the default "pages" collection _make_index() points at. Wiring
    cmd_eval_run to _make_index() instead looked up an empty/unrelated
    collection: every _fetch_page_vectors call silently returned (None,
    None), so the visual fallback never fired and the bug produced no
    error, no traceback, and a clean-looking report -- only a suspiciously
    unchanged coverage number gave it away. This test pins the collection
    name so a future edit can't regress it silently again.
    """
    import argparse

    from visual_verify import cli
    from visual_verify.eval.harness import EvalQuestion
    from visual_verify.eval.manifest import write_manifest
    from visual_verify.ingest.boxes import BoxRecord

    monkeypatch.setenv("VVRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    monkeypatch.setenv("VVRAG_VERIFIER_BASE_URL", "http://localhost:0")
    monkeypatch.setenv("VVRAG_VERIFIER_API_KEY", "fake-for-test")

    manifest_path = tmp_path / "slidevqa_manifest.jsonl"
    q1 = EvalQuestion(
        question="q1",
        reference_answer="a1",
        page=0,
        boxes=[BoxRecord(kind="word", x0=0.1, y0=0.1, x1=0.2, y1=0.15, text="a1")],
        image_path=tmp_path / "somedoc" / "p1.png",
        gold_bbox=None,
    )
    write_manifest([q1], manifest_path)

    recorded_collections = []

    def fake_make_index_for_collection(settings, collection):
        recorded_collections.append(collection)
        return object()

    def fail_if_called(*args, **kwargs):
        raise AssertionError(
            "cmd_eval_run must fetch the eval pool's vectors via "
            "_make_index_for_collection, not the default-collection _make_index"
        )

    monkeypatch.setattr(cli, "_make_index_for_collection", fake_make_index_for_collection)
    monkeypatch.setattr(cli, "_make_index", fail_if_called)
    monkeypatch.setattr(
        cli, "_make_embedder", lambda settings: type("E", (), {"embed_query": lambda s, t: None})()
    )

    def fake_run_arm(
        questions,
        arm,
        results_path,
        reader_chat,
        verifier_chat,
        rate_limiter,
        terse,
        embed_query=None,
        fetch_page_vectors=None,
    ):
        assert fetch_page_vectors is not None

    def fake_compute_arm_metrics(results_path, arm):
        return {"n_questions": 1, "exact_match": 1.0}

    monkeypatch.setattr(cli, "_run_arm", fake_run_arm)
    monkeypatch.setattr(cli, "_compute_arm_metrics", fake_compute_arm_metrics)

    args = argparse.Namespace(arm="grounded", terse=False)
    assert cli.cmd_eval_run(args) == 0
    assert recorded_collections == ["slidevqa_eval"]

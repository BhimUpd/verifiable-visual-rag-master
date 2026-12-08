"""JSONL round-trip for the EvalQuestion manifest Phase 2b's prepare step
writes and `vvrag eval run` reads. Decouples data preparation from arm
execution completely, per the S7 Phase 2 design's Section 3.
"""

from pathlib import Path

from visual_verify.eval.harness import EvalQuestion
from visual_verify.eval.manifest import read_manifest, write_manifest
from visual_verify.ingest.boxes import BoxRecord


def _question(gold_bbox=(0.1, 0.1, 0.5, 0.15)) -> EvalQuestion:
    return EvalQuestion(
        question="How much did revenue grow?",
        reference_answer="42 percent",
        page=3,
        boxes=[
            BoxRecord(
                kind="word",
                x0=0.1,
                y0=0.1,
                x1=0.2,
                y1=0.15,
                text="Revenue",
                block_no=0,
                line_no=0,
                word_no=0,
            ),
        ],
        image_path=Path("/data/slidevqa/deck_a/page_3.png"),
        gold_bbox=gold_bbox,
    )


def test_manifest_round_trips_a_question_with_a_gold_box(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    original = _question()

    write_manifest([original], path)
    loaded = read_manifest(path)

    assert loaded == [original]


def test_manifest_round_trips_a_question_with_no_gold_box(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    original = _question(gold_bbox=None)

    write_manifest([original], path)
    loaded = read_manifest(path)

    assert loaded == [original]
    assert loaded[0].gold_bbox is None


def test_manifest_round_trips_multiple_questions_in_order(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    q1 = _question()
    q2 = _question(gold_bbox=None)

    write_manifest([q1, q2], path)
    loaded = read_manifest(path)

    assert loaded == [q1, q2]


def test_write_manifest_produces_one_json_object_per_line(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    write_manifest([_question(), _question(gold_bbox=None)], path)

    lines = path.read_text().splitlines()

    assert len(lines) == 2
    import json

    for line in lines:
        json.loads(line)  # raises if a line is not valid JSON on its own


def test_write_manifest_leaves_no_temp_file_behind(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    write_manifest([_question()], path)

    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == []

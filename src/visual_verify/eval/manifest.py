"""JSONL serialization for EvalQuestion, the file format between Phase 2b's
prepare step (which builds EvalQuestions from OCR'd, ingested decks) and
`vvrag eval run` (which only ever reads this file -- never HuggingFace, OCR,
or the ingest pipeline directly). One JSON object per line, so a partial
write from a crash still leaves every earlier line individually parseable.
"""

import json
import os
from pathlib import Path

from visual_verify.eval.harness import EvalQuestion
from visual_verify.ingest.boxes import BoxRecord


def _box_to_dict(b: BoxRecord) -> dict:
    return {
        "kind": b.kind,
        "x0": b.x0,
        "y0": b.y0,
        "x1": b.x1,
        "y1": b.y1,
        "text": b.text,
        "block_no": b.block_no,
        "line_no": b.line_no,
        "word_no": b.word_no,
    }


def _box_from_dict(d: dict) -> BoxRecord:
    return BoxRecord(**d)


def _question_to_dict(q: EvalQuestion) -> dict:
    return {
        "question": q.question,
        "reference_answer": q.reference_answer,
        "page": q.page,
        "boxes": [_box_to_dict(b) for b in q.boxes],
        "image_path": str(q.image_path),
        "gold_bbox": list(q.gold_bbox) if q.gold_bbox is not None else None,
    }


def _question_from_dict(d: dict) -> EvalQuestion:
    return EvalQuestion(
        question=d["question"],
        reference_answer=d["reference_answer"],
        page=d["page"],
        boxes=[_box_from_dict(b) for b in d["boxes"]],
        image_path=Path(d["image_path"]),
        gold_bbox=tuple(d["gold_bbox"]) if d["gold_bbox"] is not None else None,
    )


def write_manifest(questions: list[EvalQuestion], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        for q in questions:
            f.write(json.dumps(_question_to_dict(q)) + "\n")
    os.replace(tmp_path, path)


def read_manifest(path: Path) -> list[EvalQuestion]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(_question_from_dict(json.loads(line)))
    return out

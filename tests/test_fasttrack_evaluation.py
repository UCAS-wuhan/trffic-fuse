import json

import numpy as np
import pytest

from tools.evaluate_fasttrack import (
    make_run_manifest,
    normalize_mot_results,
    summarize_trackeval_result,
    run_trackeval,
    validate_comparable_manifests,
    validate_sequence_coverage,
)


def test_normalize_mot_results_sorts_rows_and_writes_ten_columns(tmp_path):
    source = tmp_path / "raw.txt"
    target = tmp_path / "normalized.txt"
    source.write_text(
        "2,7,10,20,30,40,0.8,-1,-1,-1\n"
        "1,3,1,2,3,4,0.9\n"
    )

    normalize_mot_results(source, target)

    rows = [line.split(",") for line in target.read_text().splitlines()]
    assert [int(row[0]) for row in rows] == [1, 2]
    assert all(len(row) == 10 for row in rows)
    assert rows[0][7:] == ["-1", "-1", "-1"]


def test_validate_sequence_coverage_requires_every_gt_sequence(tmp_path):
    gt = tmp_path / "gt"
    results = tmp_path / "results"
    for name in ("seq_a", "seq_b"):
        (gt / name / "gt").mkdir(parents=True)
        (gt / name / "gt/gt.txt").write_text("")
    results.mkdir()
    (results / "seq_a.txt").write_text("")

    with pytest.raises(ValueError, match="seq_b"):
        validate_sequence_coverage(gt, results)

    (results / "seq_b.txt").write_text("")
    assert validate_sequence_coverage(gt, results) == ["seq_a", "seq_b"]


def test_comparable_manifests_require_same_checkpoint_and_split(tmp_path):
    checkpoint = tmp_path / "model.pth"
    split = tmp_path / "split.json"
    gt = tmp_path / "gt/seq_a/gt"
    gt.mkdir(parents=True)
    (gt / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
    checkpoint.write_bytes(b"weights")
    split.write_text(json.dumps({"sequences": ["a", "b"]}))
    first = make_run_manifest(checkpoint, split, tmp_path / "gt", "byte", {"threshold": 0.5})
    second = make_run_manifest(checkpoint, split, tmp_path / "gt", "fast", {"threshold": 0.5})

    validate_comparable_manifests([first, second])
    second["split_sha256"] = "different"
    with pytest.raises(ValueError, match="split"):
        validate_comparable_manifests([first, second])


def test_manifest_hash_covers_ground_truth_contents(tmp_path):
    checkpoint = tmp_path / "model.pth"
    split = tmp_path / "split.json"
    gt_file = tmp_path / "gt/seq_a/gt/gt.txt"
    gt_file.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    split.write_text("{}")
    gt_file.write_text("1,1,0,0,10,10,1,1,1\n")

    before = make_run_manifest(checkpoint, split, tmp_path / "gt", "byte", {})
    gt_file.write_text("1,1,1,0,10,10,1,1,1\n")
    after = make_run_manifest(checkpoint, split, tmp_path / "gt", "byte", {})

    assert before["gt_sha256"] != after["gt_sha256"]


def test_summarize_trackeval_result_includes_sequences_and_combined():
    def row(scale):
        return {
            "HOTA": {"HOTA": np.array([0.4, 0.6]) * scale},
            "CLEAR": {
                "MOTA": 0.5 * scale,
                "CLR_FP": 10 * scale,
                "CLR_FN": 20 * scale,
                "IDSW": 3 * scale,
            },
            "Identity": {"IDF1": 0.7 * scale},
        }

    result = {
        "seq_a": {"person": row(1)},
        "COMBINED_SEQ": {"person": row(2)},
    }

    summary = summarize_trackeval_result(result)

    assert [item["sequence"] for item in summary] == ["seq_a", "COMBINED_SEQ"]
    assert summary[0] == {
        "sequence": "seq_a",
        "HOTA": 50.0,
        "MOTA": 50.0,
        "IDF1": 70.0,
        "FP": 10,
        "FN": 20,
        "IDSW": 3,
    }


def test_two_sequence_trackeval_adapter_end_to_end(tmp_path):
    gt = tmp_path / "gt"
    results = tmp_path / "results"
    results.mkdir()
    gt.mkdir()
    (gt / "seqmap.txt").write_text("name\nseq_a\nseq_b\n")
    for name in ("seq_a", "seq_b"):
        sequence = gt / name
        (sequence / "gt").mkdir(parents=True)
        (sequence / "seqinfo.ini").write_text(
            "[Sequence]\n"
            f"name={name}\n"
            "imDir=img1\nframeRate=30\nseqLength=1\n"
            "imWidth=100\nimHeight=100\nimExt=.jpg\n"
        )
        (sequence / "gt/gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
        (results / f"{name}.txt").write_text("1,1,0,0,10,10,1\n")

    summary = run_trackeval(gt, results, tmp_path / "evaluation", "perfect")

    assert len(summary) == 3
    combined = summary[-1]
    assert combined["sequence"] == "COMBINED_SEQ"
    assert combined["HOTA"] == combined["MOTA"] == combined["IDF1"] == 100.0


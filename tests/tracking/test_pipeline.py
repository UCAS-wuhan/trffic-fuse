import json

import torch

from trafficfuse.tracking.data import read_sequence
from trafficfuse.tracking.pipeline import evaluate, load_checkpoint, train


def test_checkpoint_and_evaluation(tmp_path):
    path = tmp_path / "model.pt"
    train(path, epochs=1, wait=1, dim=16, device="cpu", chunk=8)
    model, checkpoint = load_checkpoint(path)
    assert checkpoint["resume_policy"] == "sequence_boundary"
    assert checkpoint["epoch"] == 1
    report = evaluate(model, wait=2, output=tmp_path / "eval")
    assert "full" in report and "hold_last" in report
    assert (tmp_path / "eval" / "tracks.jsonl").exists()
    assert (tmp_path / "eval" / "preview.png").exists()


def test_strict_adapter_keeps_unknown_fields_missing(tmp_path):
    from PIL import Image

    Image.new("RGB", (48, 32)).save(tmp_path / "image.png")
    row = dict(
        timestamp=1.0,
        image="image.png",
        radar=[dict(position=[1.0, 2.0])],
        labels=dict(targets=[], complete=False),
    )
    (tmp_path / "frames.jsonl").write_text(json.dumps(row) + "\n")
    manifest = dict(
        sequence_id="a",
        coordinate_frame="road_metres",
        timestamp_unit="seconds",
        frames="frames.jsonl",
        split="train",
        scene_id="intersection-a",
    )
    path = tmp_path / "sequence.json"
    path.write_text(json.dumps(manifest))
    frame, gt = next(iter(read_sequence(path)))
    assert torch.isnan(frame["radar"][0, 0, 2:]).all()
    assert not gt["complete"]

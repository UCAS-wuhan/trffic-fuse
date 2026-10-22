from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.prepare_fasttrack import CLASS_MAP, prepare_dataset


def _make_sequence(root: Path, name: str = "sequence", frames: int = 10) -> Path:
    sequence = root / name
    (sequence / "img1").mkdir(parents=True)
    (sequence / "gt").mkdir()
    for frame in range(1, frames + 1):
        (sequence / "img1" / f"{frame:06d}.jpg").write_bytes(b"jpeg-placeholder")
    (sequence / "seqinfo.ini").write_text(
        "\n".join(
            [
                "[Sequence]",
                f"name={name}",
                "imDir=img1",
                "frameRate=30",
                f"seqLength={frames}",
                "imWidth=1920",
                "imHeight=1080",
                "imExt=.jpg",
            ]
        ),
        encoding="utf-8",
    )
    return sequence


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_prepare_dataset_maps_nine_classes_and_excludes_non_paper_labels(tmp_path: Path) -> None:
    source = tmp_path / "source"
    sequence = _make_sequence(source)
    raw_classes = [1, 7, 14, 8, 6, 4, 5, 2, 3, 9, 13]
    rows = [f"1,{index},10,20,30,40,1,{raw_class},1.0" for index, raw_class in enumerate(raw_classes, 1)]
    (sequence / "gt" / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = prepare_dataset(source, tmp_path / "prepared")
    train = _read_json(tmp_path / "prepared" / "annotations" / "train.json")

    assert train["info"]["description"] == "FastTrack-Benchmark temporal training split"
    assert [category["name"] for category in train["categories"]] == [
        "person",
        "bike",
        "pm",
        "motorbike",
        "car",
        "truck_small",
        "truck_big",
        "bus_small",
        "bus_big",
    ]
    assert [annotation["category_id"] for annotation in train["annotations"]] == list(range(1, 10))
    assert manifest.excluded_rows == {"ignore_region": 1, "heavy_equipment": 1}
    assert set(CLASS_MAP) == {1, 2, 3, 4, 5, 6, 7, 8, 14}


def test_prepare_dataset_uses_temporal_split_and_remaps_validation_frames(tmp_path: Path) -> None:
    source = tmp_path / "source"
    sequence = _make_sequence(source, frames=10)
    rows = [f"{frame},1,10,20,30,40,1,1,1.0" for frame in range(1, 11)]
    (sequence / "gt" / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = prepare_dataset(source, tmp_path / "prepared", train_ratio=0.8)
    train = _read_json(tmp_path / "prepared" / "annotations" / "train.json")
    val = _read_json(tmp_path / "prepared" / "annotations" / "val.json")
    mot_rows = (tmp_path / "prepared" / "val_gt" / "sequence" / "gt" / "gt.txt").read_text().splitlines()

    assert val["info"]["description"] == "FastTrack-Benchmark temporal validation split"
    assert [image["frame_id"] for image in train["images"]] == list(range(1, 9))
    assert [image["frame_id"] for image in val["images"]] == [1, 2]
    assert [image["file_name"] for image in val["images"]] == [
        "sequence/img1/000009.jpg",
        "sequence/img1/000010.jpg",
    ]
    assert [int(row.split(",")[0]) for row in mot_rows] == [1, 2]
    assert all(int(row.split(",")[7]) == 1 for row in mot_rows)
    assert manifest.sequences[0].train_frames == 8
    assert manifest.sequences[0].val_frames == 2
    assert (tmp_path / "prepared" / "sequence").is_symlink()
    assert (tmp_path / "prepared" / "sequence").resolve() == sequence.resolve()


def test_prepare_dataset_rejects_malformed_gt_rows(tmp_path: Path) -> None:
    source = tmp_path / "source"
    sequence = _make_sequence(source, frames=2)
    (sequence / "gt" / "gt.txt").write_text("1,1,10,20\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"gt\.txt:1.*expected 9 fields"):
        prepare_dataset(source, tmp_path / "prepared")


def test_prepare_dataset_writes_manifest_matching_return_value(tmp_path: Path) -> None:
    source = tmp_path / "source"
    sequence = _make_sequence(source, frames=5)
    (sequence / "gt" / "gt.txt").write_text(
        "1,1,10,20,30,40,1,1,1.0\n5,2,20,30,40,50,1,6,1.0\n",
        encoding="utf-8",
    )

    manifest = prepare_dataset(source, tmp_path / "prepared")
    written = _read_json(tmp_path / "prepared" / "manifest.json")

    assert written == manifest.to_dict()
    assert written["total_frames"] == 5
    assert written["total_included_annotations"] == 2

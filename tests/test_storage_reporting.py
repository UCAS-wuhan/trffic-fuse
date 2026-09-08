import json
from dataclasses import dataclass

import pandas as pd
import pytest

from trafficfuse.reporting import ValidationReport
from trafficfuse.storage import CanonicalDatasetWriter, write_frame_jsonl, write_records_parquet


@dataclass
class ExampleRecord:
    frame_id: str
    track_id: str | None
    quality_flags: list[str]
    source_attributes: dict[str, object]


def test_writer_publishes_only_after_successful_context_exit(tmp_path):
    destination = tmp_path / "normalized"
    with CanonicalDatasetWriter(destination) as writer:
        writer.write_yaml("dataset.yaml", {"name": "fixture"})
        assert not destination.exists()

    assert (destination / "dataset.yaml").is_file()


def test_writer_refuses_existing_destination(tmp_path):
    destination = tmp_path / "normalized"
    destination.mkdir()

    with pytest.raises(FileExistsError):
        CanonicalDatasetWriter(destination)


def test_parquet_round_trip_preserves_nullable_and_nested_values(tmp_path):
    path = tmp_path / "records.parquet"
    write_records_parquet(
        path,
        [ExampleRecord("1", None, ["calibration_pending"], {"source": 7})],
    )

    row = pd.read_parquet(path).iloc[0]

    assert row["track_id"] is None
    assert json.loads(row["quality_flags"]) == ["calibration_pending"]
    assert json.loads(row["source_attributes"]) == {"source": 7}


def test_jsonl_groups_targets_by_frame(tmp_path):
    path = tmp_path / "targets.jsonl"
    write_frame_jsonl(
        path,
        [
            {"device_id": "cam", "timestamp_ns": 2, "track_id": "b", "class_name": "car"},
            {"device_id": "cam", "timestamp_ns": 1, "track_id": "a", "class_name": "bus"},
        ],
    )

    rows = [json.loads(line) for line in path.read_text().splitlines()]

    assert [row["timestamp_ns"] for row in rows] == [1, 2]
    assert rows[0]["coordinate_frame"] == "camera_device"
    assert rows[0]["targets"][0]["track_id"] == "a"


def test_report_writes_machine_and_human_readable_summaries(tmp_path):
    report = ValidationReport(dataset="fixture")
    report.set_count("frames", 3)
    report.warning("missing_calibration", "camera extrinsics unavailable", count=2)
    report.error("bad_timestamp", "one timestamp is invalid")

    report.write(tmp_path)

    payload = json.loads((tmp_path / "validation_report.json").read_text())
    markdown = (tmp_path / "validation_report.md").read_text()
    assert payload["status"] == "error"
    assert payload["severity_counts"] == {"fatal": 0, "error": 1, "warning": 1}
    assert "missing_calibration" in markdown

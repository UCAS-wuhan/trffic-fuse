import hashlib
from dataclasses import asdict

import pytest
import yaml

from trafficfuse.detection.base import (
    COCO_TRAFFIC_CLASS_MAP,
    Detection,
    DetectorConfig,
    DetectorRuntime,
    checkpoint_identity,
    map_detector_class,
    validate_checkpoint,
)


def test_checkpoint_rejects_git_lfs_pointer(tmp_path):
    model = tmp_path / "model.pt"
    model.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 87659817\n")

    with pytest.raises(ValueError, match="Git LFS pointer"):
        validate_checkpoint(model, 87_659_817, "abc")


def test_checkpoint_returns_hash_only_when_size_and_digest_match(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"real-model")
    digest = hashlib.sha256(b"real-model").hexdigest()

    assert validate_checkpoint(model, 10, digest) == digest
    with pytest.raises(ValueError, match="size"):
        validate_checkpoint(model, 11, digest)
    with pytest.raises(ValueError, match="SHA-256"):
        validate_checkpoint(model, 10, "0" * 64)


@pytest.mark.parametrize(
    ("detector_id", "detector_name", "expected"),
    [
        (0, "person", (4, "pedestrian")),
        (1, "bicycle", (5, "cyclist")),
        (2, "car", (0, "car")),
        (3, "motorcycle", (6, "motorcyclist")),
        (5, "bus", (2, "bus")),
        (7, "truck", (1, "truck")),
    ],
)
def test_detector_mapping_is_exact(detector_id, detector_name, expected):
    assert map_detector_class(detector_id, detector_name, COCO_TRAFFIC_CLASS_MAP) == expected


def test_detector_mapping_rejects_unknown_or_mismatched_names():
    with pytest.raises(ValueError, match="unknown detector class"):
        map_detector_class(9, "traffic light", COCO_TRAFFIC_CLASS_MAP)
    with pytest.raises(ValueError, match="class name mismatch"):
        map_detector_class(2, "automobile", COCO_TRAFFIC_CLASS_MAP)


def test_detection_and_config_reject_malformed_values():
    with pytest.raises(ValueError, match="positive area"):
        Detection(0, (10, 10, 10, 20), 2, "car", 0, "car", 0.9)
    with pytest.raises(ValueError, match="confidence"):
        Detection(0, (10, 10, 20, 20), 2, "car", 0, "car", 1.1)
    with pytest.raises(ValueError, match="batch_size"):
        DetectorConfig(batch_size=0)


def test_detector_runtime_normalizes_string_subclasses_for_safe_serialization():
    class VersionString(str):
        pass

    runtime = DetectorRuntime(
        VersionString("model"),
        VersionString("digest"),
        VersionString("0"),
        VersionString("8.4"),
        VersionString("2.11+cu130"),
        VersionString("13.0"),
        VersionString("RTX 5090"),
    )

    rendered = yaml.safe_dump(asdict(runtime))
    assert "2.11+cu130" in rendered
    assert all(type(value) is str for key, value in asdict(runtime).items() if key != "model_size")


def test_checkpoint_identity_reports_real_size_and_digest(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")

    identity = checkpoint_identity(model)

    assert identity.size == 5
    assert identity.sha256 == hashlib.sha256(b"model").hexdigest()

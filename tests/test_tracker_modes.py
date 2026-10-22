from types import SimpleNamespace

import pytest

from tools.track import make_parser
from yolox.evaluators.mot_evaluator import build_tracker
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.fasttracker import Fasttracker as FastTracker
from yolox.tracker.fasttracker_cls import Fasttracker as ClassAwareFastTracker
from yolox.tracker.kalman_filter_cls import KalmanFilter as ClassAwareKalmanFilter


CONFIG = {
    "track_thresh": 0.6,
    "track_buffer": 30,
    "match_thresh": 0.9,
    "min_box_area": 100,
    "reset_velocity_offset_occ": 5,
    "reset_pos_offset_occ": 3,
    "enlarge_bbox_occ": 1.2,
    "dampen_motion_occ": 0.85,
    "active_occ_to_lost_thresh": 15,
    "init_iou_suppress": 0.8,
}


def tracker_args():
    return SimpleNamespace(
        track_thresh=0.6,
        track_buffer=30,
        match_thresh=0.9,
        mot20=False,
    )


def test_class_aware_tracker_uses_class_aware_kalman_filter():
    tracker = ClassAwareFastTracker(tracker_args(), CONFIG)

    assert isinstance(tracker.kalman_filter, ClassAwareKalmanFilter)
    assert isinstance(tracker.tracked_stracks, list)


@pytest.mark.parametrize(
    ("mode", "expected_type"),
    [
        ("byte", BYTETracker),
        ("fast", FastTracker),
        ("fast-cls", ClassAwareFastTracker),
    ],
)
def test_tracker_factory_selects_explicit_mode(mode, expected_type):
    assert isinstance(build_tracker(mode, tracker_args(), CONFIG), expected_type)


def test_cli_uses_explicit_tracker_choice_and_rejects_false_like_values():
    parser = make_parser()

    assert parser.parse_args([]).tracker == "fast"
    assert parser.parse_args(["--tracker", "byte"]).tracker == "byte"
    with pytest.raises(SystemExit):
        parser.parse_args(["--tracker", "false"])


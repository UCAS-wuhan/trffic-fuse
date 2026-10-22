from types import SimpleNamespace

import numpy as np
import pytest

from tools.track import make_parser
from yolox.evaluators.mot_evaluator import build_tracker
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.fasttracker import Fasttracker as FastTracker
from yolox.tracker.basetrack import TrackState
from yolox.tracker.fasttracker_cls import Fasttracker as ClassAwareFastTracker
from yolox.tracker.fasttracker_cls import STrack as ClassAwareTrack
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


def test_class_aware_batch_prediction_applies_each_tracks_time_step():
    tracks = [
        ClassAwareTrack([0, 0, 10, 10], 0.9, cls_id=0),
        ClassAwareTrack([0, 0, 10, 10], 0.9, cls_id=4),
    ]
    for track in tracks:
        track.mean = np.array([0.0, 0.0, 1.0, 10.0, 5.0, 0.0, 0.0, 0.0])
        track.covariance = np.eye(8)
        track.kalman_filter = ClassAwareKalmanFilter()
        track.state = TrackState.Tracked
    tracks[0].dt = 0.2
    tracks[1].dt = 1.0

    ClassAwareTrack.multi_predict(tracks)

    assert tracks[0].mean[0] == pytest.approx(1.0)
    assert tracks[1].mean[0] == pytest.approx(5.0)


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


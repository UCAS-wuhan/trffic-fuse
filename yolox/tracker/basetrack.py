import numpy as np
from collections import OrderedDict


class TrackState(object):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack(object):
    _count = 0

    track_id = 0
    is_activated = False
    state = TrackState.New

    history = OrderedDict()
    features = []
    curr_feature = None
    score = 0
    start_frame = 0
    frame_id = 0
    time_since_update = 0

    # multi-camera
    location = (np.inf, np.inf)

    @property
    def end_frame(self):
        return self.frame_id

    @staticmethod
    def next_id():
        """分配进程内递增的轨迹编号。
        输入：共享 BaseTrack._count；输出：新的正整数 ID。
        重建视频跟踪器不等于重置该全局计数；MOT 只要求各视频内部 ID 一致。
        """
        BaseTrack._count += 1
        return BaseTrack._count

    def activate(self, *args):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def mark_lost(self):
        """将轨迹状态标为 Lost。
        输入：self；输出：None，只更新 state，轨迹池移交由上层 update 负责。
        """
        self.state = TrackState.Lost

    def mark_removed(self):
        """将轨迹状态标为 Removed。
        输入：self；输出：None，只更新 state，不直接删除对象或写结果。
        """
        self.state = TrackState.Removed

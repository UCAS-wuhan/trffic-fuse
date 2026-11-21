import numpy as np
from collections import deque
import os
import os.path as osp
import copy
import torch
import torch.nn.functional as F
import json
import math

from .kalman_filter_cls import KalmanFilter
from yolox.tracker import matching
from .basetrack import BaseTrack, TrackState

DT_CLASS = {
    0: 0.20,  # person
    1: 0.35,  # bike
    2: 0.40,  # pm/scooter
    3: 0.55,  # motorbike
    4: 1.00,  # car
    5: 0.85,  # truck small
    6: 0.80,  # truck big
    7: 0.75,  # bus small
    8: 0.70,  # bus big
}

class STrack(BaseTrack):
    shared_kalman = KalmanFilter()
    def __init__(self, tlwh, score, cls_id):

        # wait activate
        """由检测框创建遮挡感知轨迹候选。
        输入：原图 tlwh=[4]、score；类感知版本另需 cls_id=0..8。
        输出：None，初始化遮挡计数/历史，mean/covariance 等待 activate 创建。
        """
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0
        self.dt = None
        self.class_id = cls_id

        self.not_matched = 0
        self.is_occluded = False
        self.occluded_len = 0
        self.last_occluded_frame = -1
        self.was_recently_occluded = False
        self.mean_history = []

    def predict(self):
        """按恒速模型预测当前轨迹一帧后的状态。
        输入：self.mean=[8]、covariance=[8,8]；输出：None，原地更新两者。
        非 Tracked 状态将高度速度 vh 置零再预测。
        """
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        # apply class-aware dt
        self.kalman_filter.set_dt(self.dt)
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        """按每轨迹 dt 分组，批量预测并写回原对象。
        输入：list[STrack]，每条含 mean=[8]、covariance=[8,8] 和类别 dt。
        输出：None；每组在共享滤波器上先 set_dt，再调用 multi_predict。
        避免把各实例 dt 设置后却使用默认 dt 的共享滤波器预测；None 按 1.0。
        """
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0

            predicted_mean = multi_mean.copy()
            predicted_covariance = multi_covariance.copy()
            time_steps = np.asarray([st.dt if st.dt is not None else 1.0 for st in stracks])
            for time_step in np.unique(time_steps):
                indices = np.flatnonzero(time_steps == time_step)
                STrack.shared_kalman.set_dt(time_step)
                means, covariances = STrack.shared_kalman.multi_predict(
                    multi_mean[indices], multi_covariance[indices]
                )
                predicted_mean[indices] = means
                predicted_covariance[indices] = covariances
            multi_mean, multi_covariance = predicted_mean, predicted_covariance
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """将一个检测候选初始化为新轨迹。
        输入：kalman_filter、frame_id；输出：None，分配 ID 并创建 mean/covariance。
        首帧创建的轨迹立即确认；后续帧创建的轨迹需要再匹配才对外输出。
        """
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.dt = DT_CLASS.get(self.class_id, 1.0)

        self.mean_history.append(self.mean.copy())
        if len(self.mean_history) > 100:  # limit history length
            self.mean_history.pop(0)


        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        # self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        """用重现的检测重新激活 Lost 轨迹。
        输入：new_track 检测对象、frame_id、new_id；输出：None，更新卡尔曼状态与分数。
        new_id=False 时沿用既有 track_id，保留身份连续性。
        """
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.dt = DT_CLASS.get(self.class_id, 1.0)

        self.mean_history.append(self.mean.copy())
        if len(self.mean_history) > 100:  # limit history length
            self.mean_history.pop(0)

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        """用已关联的检测对当前轨迹执行观测校正。
        输入：new_track（tlwh/score）、frame_id；输出：None。
        更新 mean/covariance、最近匹配帧、Tracked 状态与 is_activated 确认标志。
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        self.dt = DT_CLASS.get(self.class_id, 1.0)

        self.mean_history.append(self.mean.copy())
        if len(self.mean_history) > 100:  # limit history length
            self.mean_history.pop(0)

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

    @property
    # @jit(nopython=True)
    def tlwh(self):
        """读取当前框的左上角与宽高。
        输入：self.mean（或未初始化的 _tlwh）；输出：新数组 [x,y,w,h]，原图像素单位。
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    # @jit(nopython=True)
    def tlbr(self):
        """读取当前框的两个角点。
        输入：self.tlwh；输出：新数组 [x1,y1,x2,y2]，原图像素单位。
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_xyah(tlwh):
        """把左上角尺寸框转为卡尔曼观测。
        输入：tlwh=[x,y,w,h]；输出：副本 [cx,cy,a,h]，a=w/h，要求 h>0。
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        """读取当前轨迹的四维卡尔曼观测。
        输入：self.tlwh；输出：[cx,cy,w/h,h] 新数组。
        """
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    # @jit(nopython=True)
    def tlbr_to_tlwh(tlbr):
        """把角点框转为左上角尺寸框。
        输入：[x1,y1,x2,y2]；输出：副本 [x1,y1,x2-x1,y2-y1]。
        """
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_tlbr(tlwh):
        """把左上角尺寸框转为角点框。
        输入：[x,y,w,h]；输出：副本 [x,y,x+w,y+h]。
        """
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


def is_occluded_by(box_a, box_b, iou_thresh=0.7):
    """判断 box_a 是否被 box_b 大面积覆盖。
    输入：两组 xyxy 框和 iou_thresh（默认 0.7）；输出：bool。
    实际计算 inter/area_a，而非交并比 IoU；该覆盖关系有方向性。

    使用时，利用了A 是连续匹配失败的轨迹，B 是本帧匹配成功的已确认轨迹，
    作出的启发式推断是：A 没被检测匹配到，而它的预测框又被可见目标 B 的框大面积覆盖，于是把 A 当作可能被遮挡的目标
    """
    inter = (
        max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])) *
        max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    )
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    if area_a == 0:
        return False
    iou = inter / area_a
    return iou > iou_thresh

def _iou(a, b):
    """计算两个 xyxy 框的交并比。
    输入：a/b 各为四元素数组；输出：float，使用连续坐标面积并在分母加小量。
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)

class Fasttracker(object):
    def __init__(self, args, config, frame_rate=30):
        """创建视频级遮挡感知跟踪状态机。
        输入：args、config 跟踪/遮挡/可选 ROI 字典、frame_rate；输出：None。
        初始化 tracked/lost/removed 三池、帧计数、卡尔曼滤波器和像素 ROI 约束。
        """
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]

        self.frame_id = 0
        self.args = args

        self.det_thresh = config["track_thresh"]
        self.match_thresh = config["match_thresh"]
        self.buffer_size = int(frame_rate / 30.0 * config["track_buffer"])
        self.max_time_lost = self.buffer_size

        self.reset_velocity_offset_occ = config["reset_velocity_offset_occ"]
        self.reset_pos_offset_occ = config["reset_pos_offset_occ"]
        self.enlarge_bbox_occ = config["enlarge_bbox_occ"]
        self.dampen_motion_occ = config["dampen_motion_occ"]
        self.active_occ_to_lost_thresh = config["active_occ_to_lost_thresh"]
        self.init_iou_suppress = config["init_iou_suppress"]

        # --- Dynamic ROI loading ---
        self.roi_points = []
        self.theta_values = []
        rois = config.get("ROIs", {})

        for name, pts in rois.items():
            try:
                roi_np = np.array(pts)
                self.roi_points.append(roi_np)
                theta = self.compute_theta(roi_np)
                self.theta_values.append(theta)
                print(f"[ROI] {name} loaded with theta = {theta:.2f} degrees.")
            except Exception as e:
                print(f"[Warning] Failed to load {name}: {e}")

        self.roi_repair_max_gap = config.get("roi_repair_max_gap", 15)
        self.dir_window_N = config.get("dir_window_N", 10)
        self.dir_margin_deg = config.get("dir_margin_deg", 2.0)

        self.kalman_filter = KalmanFilter()

        # Print config in terminal
        print("=== FastTracker Config ===")
        print(json.dumps(config, indent=2))
        print("=============================")

    def update(self, output_results, img_info, img_size):
        """以类别相关时间步执行遮挡感知跟踪。
        输入：postprocess 输出的 Tensor [N,7]，最后一列必须为 0..8 类别；
        img_info 前两项为原高宽，img_size=(网络高,网络宽)；输出：list[STrack]。
        类别进入 STrack.class_id 决定 DT_CLASS 时间步；关联代价仍是 IoU/分数，
        没有类别硬门控。通用五列检测不足以表达本分支所需类别，应使用七列路径。
        """
        # 【1. 本帧临时容器】这些列表只记录本次 update 的变化，最后合并到 self 的持久轨迹池。
        # self.frame_id 是跟踪器内部计数；调用方跳过空检测帧时，它不等于数据集真实帧号。
        self.frame_id += 1
        # activated_starcks：本帧匹配更新/确认或新建的轨迹（变量名沿用原代码拼写）。
        activated_starcks = []
        # refind_stracks：此前 Lost、本帧重新匹配成功的轨迹，沿用原 track_id。
        refind_stracks = []
        # lost_stracks / removed_stracks：本帧新变为 Lost / Removed 的轨迹。
        lost_stracks = []
        removed_stracks = []

        # 【2. 解析检测结果并还原原图坐标】正常路径输入为 YOLOX 后处理的 [N,7] Tensor。
        # 七列为 [x1,y1,x2,y2,obj_conf,cls_conf,class_id]；联合分数为两种置信度之积。
        # 下方五列分支是遗留通用入口，但不足以提供本类所需类别，不应用于 fast-cls。
        if output_results.shape[1] == 5:
            scores = output_results[:, 4]
            bboxes = output_results[:, :4]
        else:
            output_results = output_results.cpu().numpy()
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]  # x1y1x2y2
        img_h, img_w = img_info[0], img_info[1]
        # class_ids：每个检测的零基类别编号，用于 STrack 的类别相关运动时间步 dt。
        class_ids = output_results[:, -1].astype(int)
        # class_ids = np.random.randint(0, 9, size=output_results.shape[0])
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        # bboxes：[N,4]，由网络缩放后的 xyxy 还原为原图像素 xyxy。
        bboxes /= scale

        # 【3. 检测分组】高分框用于首次关联和新轨迹初始化；中低分框只用于补救关联。
        # remain_inds / inds_second 是布尔掩码，对应原始 N 个检测。
        remain_inds = scores > self.det_thresh
        inds_low = scores > 0.25
        inds_high = scores < self.det_thresh

        inds_second = np.logical_and(inds_low, inds_high)
        # dets：score > det_thresh；dets_second：0.25 < score < det_thresh。
        # 当前比较均为严格不等号，刚好等于边界的框不会进入相应分组。
        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]
        scores_keep = scores[remain_inds]
        scores_second = scores[inds_second]

        if len(dets) > 0:
            # 将高分检测包装为 STrack 候选：xyxy → 左上角 xywh，保存分数和类别。
            # 此时还没有分配新轨迹 ID，也没有初始化卡尔曼状态。
            '''Detections'''
            detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s, cls_id) 
              for (tlbr, s, cls_id) in zip(dets, scores_keep, class_ids[remain_inds])]
        else:
            detections = []

        # 【4. 分离已有轨迹】读取上一帧保留在 self.tracked_stracks 中的对象。
        # is_activated 是“是否确认”；它与 state=Tracked 不是同一个概念。
        # 后续帧新建的轨迹通常要再次匹配才能确认，首帧新建轨迹可立即确认。
        unconfirmed = []
        # tracked_stracks：已确认轨迹；unconfirmed：等待进一步检测确认的轨迹。
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # 【5. 第一轮关联：已确认/历史丢失轨迹 ↔ 高分检测】
        # strack_pool 合并已确认轨迹和历史 Lost 轨迹，并按轨迹 ID 去重。
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        # 类别感知运动预测入口： multi_predict 按每条轨迹的 dt 分组进行卡尔曼预测。
        # dt 在 activate/update/re_activate 内由轨迹 class_id 查 DT_CLASS 得到。
        STrack.multi_predict(strack_pool)
        # dists：[轨迹数,检测数] 的匹配代价矩阵，IoU 距离越小越容易匹配。
        dists = matching.iou_distance(strack_pool, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        # fuse_score 将检测分数融入代价；这里没有“类别不同就禁止匹配”的硬限制。
        # matches 为 (轨迹索引,检测索引)；u_track/u_detection 为未匹配行/列索引。
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                # 连续跟踪成功：用检测观测校正运动预测，保留 ID。
                track.update(detections[idet], self.frame_id)
                activated_starcks.append(track)
            else:
                # Lost 轨迹重新出现：恢复为 Tracked，new_id=False 保留原 ID。
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)
            track.is_occluded = False
            track.not_matched =0
            track.occluded_len =0

        # 【6. 第二轮关联：第一轮未匹配且仍为 Tracked 的轨迹 ↔ 中低分检测】
        # 低分框可能来自遮挡或模糊，允许维持旧轨迹，但不会在此直接创建新 ID。
        # association the untrack to the low score detections
        if len(dets_second) > 0:
            '''Detections'''
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s, cls_id)
                    for (tlbr, s, cls_id) in zip(dets_second, scores_second, class_ids[inds_second])]
        else:
            detections_second = []
        # r_tracked_stracks 不包含历史 Lost 轨迹；Lost 的重找只使用第一轮高分检测。
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        # 此处重用 matches/u_track：现在索引的是第二轮矩阵，不再是 strack_pool。
        # 第一轮的 u_detection 仍保留，稍后用于未确认轨迹匹配；低分剩余框被忽略。
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

            ## The tracklet is rematched with one DET, so it is not occluded    
            track.is_occluded = False
            track.not_matched =0
            track.occluded_len =0

        # 【7. 遮挡处理：针对两轮关联后仍未匹配的 Tracked 轨迹】
        # not_matched：自最近一次成功匹配以来的未匹配计数；匹配成功时重置为 0。
        for it in u_track:
            track = r_tracked_stracks[it]
            track.not_matched += 1

            # 用本帧已更新/确认轨迹作为遮挡参照，调用 is_occluded_by 的几何判定。
            # 这是框几何启发式，不是图像分割或深度估计得到的真实遮挡标签。
            if not track.is_occluded and track.state == TrackState.Tracked:
                for other in activated_starcks:
                    if track.track_id == other.track_id:
                        continue
                    if not other.is_activated or other.is_occluded:
                        continue

                    if is_occluded_by(track.tlbr, other.tlbr):
                        # is_occluded：当前遮挡标志；occluded_len：遮挡计数。
                        # last_occluded_frame / was_recently_occluded：记录最近遮挡事件，
                        # 后面清理历史 Lost 轨迹时会用到，用于暂缓移除。
                        track.is_occluded = True
                        track.occluded_len += 1
                        track.last_occluded_frame = self.frame_id
                        track.was_recently_occluded = True

                        # 从历史状态回退速度，减少遮挡后预测漂移。
                        # mean=[cx,cy,a,h,vx,vy,va,vh]；a 为宽高比，h 为高度。
                        if len(track.mean_history) >= self.reset_velocity_offset_occ:
                            old_mean = track.mean_history[-self.reset_velocity_offset_occ]
                            track.mean[4:8] = old_mean[4:8]

                        # 从历史回退位置和框形状；历史不足时不执行回退。
                        if len(track.mean_history) >= self.reset_pos_offset_occ:
                            old_mean = track.mean_history[-self.reset_pos_offset_occ]
                            track.mean[0:4] = old_mean[0:4]

                        # 初次判为遮挡时放大高度；a 不变，因此框宽也同比放大。
                        if track.occluded_len == 1:
                            track.mean[3] *= self.enlarge_bbox_occ  # increase height
                            # track.mean[2] = track.mean[2] / track.mean[3]  # adjust aspect ratio

                        # 缩小速度分量，使后续运动预测更保守。
                        track.mean[4:8] *= self.dampen_motion_occ
                        break

            # 维护遮挡标志及计数；进入遮挡时上方已加一次，此处遮挡分支还会再加一次，
            # 所以 occluded_len 不能直接解释为精确的“连续遮挡帧数”。
            if not track.is_occluded:
                track.occluded_len = 0
            else:
                track.occluded_len += 1

            if track.was_recently_occluded and (self.frame_id - track.last_occluded_frame > 40):
                track.was_recently_occluded = False

            # 连续未匹配超过 2 次，且未遮挡或遮挡计数超限时，将轨迹标为 Lost。
            # 未超限的遮挡轨迹可继续留在 Tracked，等待后续检测重新关联。
            if track.state != TrackState.Lost:
                if track.not_matched > 2 and (
                    not track.is_occluded or track.occluded_len > self.active_occ_to_lost_thresh
                ):
                    track.mark_lost()
                    lost_stracks.append(track)

        # 【8. 第三轮关联：未确认轨迹 ↔ 第一轮剩余的高分检测】
        # 这里重新筛选 detections；本轮输出的 u_detection 随后用于新轨迹初始化。
        detections = [detections[i] for i in u_detection]
        dists = matching.iou_distance(unconfirmed, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            # 未确认轨迹仍未匹配时，本实现将其标为 Lost（不是立即 Removed）。
            track = unconfirmed[it]
            track.mark_lost()
            lost_stracks.append(track)
            
        # 【9. 道路结构约束】对本帧更新、重找以及仍保持 Tracked 的其余轨迹施加约束。
        # enforce_environment_constraints 内做 ROI 历史修补和方向锥限制；无 ROIs 时直接返回。
        # 新 ID 在下一阶段才初始化，因此此处尚不处理本帧即将新建的轨迹。
        for t in activated_starcks:
            self.enforce_environment_constraints(t)
        for t in refind_stracks:
            self.enforce_environment_constraints(t)
        for t in self.tracked_stracks:
            if t.state == TrackState.Tracked and t not in activated_starcks and t not in refind_stracks:
                self.enforce_environment_constraints(t)

        # 【10. 将剩余高分检测初始化为新轨迹，同时抑制重复 ID】
        # active_now：用于重叠检查的当前 Tracked 轨迹集合，先按 track_id 去重。
        active_now = {t.track_id: t for t in self.tracked_stracks if t.state == TrackState.Tracked}
        for t in activated_starcks:
            active_now[t.track_id] = t
        active_now = list(active_now.values())

        # init_iou_thr：新检测与现有轨迹最大 IoU 的抑制阈值。
        init_iou_thr = getattr(self, "init_iou_suppress", None)
        if init_iou_thr is None:
            print("Warn, init not found")
            init_iou_thr = 0.8

        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue

            # max_iou：该检测与 active_now 中轨迹的最大重叠度，比较的是原图 xyxy 框。
            det_box = STrack.tlwh_to_tlbr(track.tlwh)
            max_iou = 0.0
            for at in active_now:
                at_box = at.tlbr  # already tlbr
                max_iou = max(max_iou, _iou(det_box, at_box))
                if max_iou >= init_iou_thr:
                    break

            # 重叠不足阈值才分配新 ID，并初始化卡尔曼状态及类别时间步 dt。
            # 此处 active_now 不随本循环新增轨迹更新；检查针对的是上面收集的集合。
            if max_iou < init_iou_thr:
                track.activate(self.kalman_filter, self.frame_id)
                activated_starcks.append(track)

        # 【11. 清理过期 Lost 轨迹】检查的是此前已有的 self.lost_stracks。
        # end_frame 为轨迹最近一次匹配/激活的帧；超出保留时长且无近期遮挡则 Removed。
        for track in self.lost_stracks:
            recently_occluded = (
                track.was_recently_occluded and
                (self.frame_id - track.last_occluded_frame <= 40)  # configurable if needed
            )

            if not recently_occluded and (self.frame_id - track.end_frame > self.max_time_lost):
                track.mark_removed()
                removed_stracks.append(track)

        # print('Ramained match {} s'.format(t4-t3))

        # 【12. 合并持久轨迹池并去重】self 中的列表会保留到下一帧。
        # Tracked 池：保留仍在跟踪的旧对象，合并本帧更新/新建和重新找回的对象。
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        # Lost 池：去掉已回到 Tracked 的 ID，加入本帧刚丢失的轨迹。
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        # Removed 池：累积本帧已过期的对象；下面再消除 Tracked/Lost 间高度重叠的重复轨迹。
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        # 【13. 返回给评测器】只输出 Tracked 池中已确认的轨迹对象，不输出 Lost 池。
        # 对象含 track_id/tlwh/score；仍保持 Tracked 的遮挡轨迹可能没有本帧检测匹配。
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]

        return output_stracks

    def enforce_environment_constraints(self, t):
        """根据已配置的 ROI 修补中心历史并约束位移方向。
        输入：t 轨迹对象；输出：None，可能原地改 mean/mean_history/center_history。
        ROI 使用原图像素坐标；未配置 ROI 时立即返回，本机四组消融未启用此分支。
        """
        if not self.roi_points:
            return

        # Ensure we have a minimal trajectory history (store centers per frame)
        if not hasattr(t, "center_history"):
            t.center_history = []
        curr_center = self._get_center_from_tlwh(t.tlwh)
        t.center_history.append(curr_center.copy())

        # 1) Determine which ROI contains the current center (if any)
        roi_idx = -1
        for i, roi in enumerate(self.roi_points):
            if len(roi) >= 3 and self._point_in_polygon(curr_center, roi):
                roi_idx = i
                break
        if roi_idx < 0:
            # Not inside any ROI -> no constraint
            return

        roi = self.roi_points[roi_idx]

        # ==========================================================
        # ROI History Repair: if the track is currently inside ROI,
        # but had a short out-of-ROI excursion in the past few frames,
        # project those out-of-bound points back onto the ROI boundary.
        # ==========================================================

        if self._point_in_polygon(curr_center, roi):
            # Track is inside ROI -> check its recent history
            if len(t.center_history) > 2:
                last_inside_idx = None
                last_outside_idx = None

                # Iterate backward through history to find last in/out transitions
                for i in range(len(t.center_history) - 2, -1, -1):
                    pt = t.center_history[i]
                    inside = self._point_in_polygon(pt, roi)

                    if inside and last_outside_idx is not None:
                        # Found transition from outside -> inside
                        last_inside_idx = i
                        break
                    if not inside and last_outside_idx is None:
                        # First time we see an outside segment
                        last_outside_idx = i

                # If we found an out-of-ROI segment that ended recently
                if last_outside_idx is not None and last_inside_idx is not None:
                    gap = last_outside_idx - last_inside_idx
                    if 0 < gap <= self.roi_repair_max_gap:
                        # Repair the short outside segment
                        for j in range(last_inside_idx + 1, last_outside_idx + 1):
                            pt_out = t.center_history[j]
                            # Clamp each point back to the ROI boundary
                            clamped_point = self._clamp_point_to_polygon(pt_out, roi)

                            # Update both geometric and KF mean history
                            t.center_history[j] = clamped_point
                            if hasattr(t, "mean_history") and j < len(t.mean_history):
                                t.mean_history[j][:2] = clamped_point

                        # Update the track’s current center (last frame)
                        curr_center = t.center_history[-1]
                        x, y, w, h = t.tlwh
                        new_x = curr_center[0] - 0.5 * w
                        new_y = curr_center[1] - 0.5 * h
                        t.mean[0:2] = np.array([new_x, new_y], dtype=float)

                        print(f"[ROI-Repair] Track {t.track_id}: repaired short excursion ({gap} frames).")

        # 2) Direction cone enforcement
        if len(roi) == 4:
            axis_u, theta_deg = self._cone_axis_and_theta(roi)
        else:
            # If not a quad, skip direction constraint
            return

        N = self.dir_window_N
        if len(t.center_history) >= (N + 1):
            pk   = t.center_history[-1]
            pk_N = t.center_history[-1 - N]
            delta = pk - pk_N
            if np.linalg.norm(delta) > 1e-6:
                # Compare phi vs theta/2 -> if violated, rotate last step to boundary
                prev = t.center_history[-2]
                adjusted = self._clamp_to_cone(pk_N, pk, axis_u, theta_deg)
                if not np.allclose(adjusted, pk, atol=1e-3):
                    # Apply adjusted position
                    t.center_history[-1] = adjusted
                    if hasattr(t, "mean_history") and len(t.mean_history) > 0:
                        t.mean_history[-1][:2] = adjusted
                    # Reflect to tlwh (keep size; shift position)
                    x, y, w, h = t.tlwh
                    new_x = adjusted[0] - 0.5*w
                    new_y = adjusted[1] - 0.5*h
                    # t.tlwh = np.array([new_x, new_y, w, h], dtype=float)
                    t.mean[0:2] = np.array([new_x, new_y], dtype=float)

    @staticmethod
    def compute_theta(roi):
        """由四个有序 ROI 顶点计算两侧方向夹角。
        输入：roi=[E1,E2,O2,O1]，形状 [4,2]；输出：theta（度）。
        """
        E1, E2, O2, O1 = roi
        v1 = np.array(O2) - np.array(E1)
        v2 = np.array(O1) - np.array(E2)
        dot = np.dot(v1, v2)
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        theta = np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0)))
        return theta
    
    @staticmethod
    def _get_center_from_tlwh(tlwh):
        """计算框中心。
        输入：[x,y,w,h]；输出：float 数组 [x+w/2,y+h/2]。
        """
        x, y, w, h = tlwh
        return np.array([x + 0.5*w, y + 0.5*h], dtype=float)

    @staticmethod
    def _point_in_polygon(pt, poly):
        """使用水平射线交点奇偶性判断点是否位于多边形内。
        输入：pt=[x,y]、poly=[M,2]；输出：bool；边界行为依射线实现，不作稳健几何保证。
        """
        x, y = pt
        inside = False
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            # Check intersection with horizontal ray
            cond = ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ( (y2 - y1) + 1e-9 ) + x1)
            if cond:
                inside = not inside
        return inside

    @staticmethod
    def _closest_point_on_segment(p, a, b):
        """将点投影到有限线段。
        输入：p/a/b 为二维数组；输出：线段 ab 上距离 p 最近的二维点。
        """
        ap = p - a
        ab = b - a
        t = np.dot(ap, ab) / (np.dot(ab, ab) + 1e-9)
        t = max(0.0, min(1.0, t))
        return a + t * ab

    @classmethod
    def _clamp_point_to_polygon(cls, pt, poly):
        """寻找多边形边界上离给定点最近的位置。
        输入：pt=[2]、poly=[M,2]；输出：[2] 数组；即使点在内部也会投影到边界。
        """
        best = None
        best_d2 = 1e18
        n = len(poly)
        for i in range(n):
            a = poly[i].astype(float)
            b = poly[(i + 1) % n].astype(float)
            q = cls._closest_point_on_segment(pt, a, b)
            d2 = np.sum((q - pt)**2)
            if d2 < best_d2:
                best_d2 = d2
                best = q
        return best if best is not None else pt

    @staticmethod
    def _normalize(v):
        """将向量除以模长加 1e-9。
        输入：向量数组 v；输出：同形状数组，零向量保持为零。
        """
        n = np.linalg.norm(v)
        return v / (n + 1e-9)

    @staticmethod
    def _angle_of(vec):
        """计算二维向量方向角。
        输入：vec=[x,y]；输出：atan2(y,x) 弧度值。
        """
        return math.atan2(vec[1], vec[0])

    @staticmethod
    def _angle_diff(a, b):
        """把两个方向角之差环绕到 [-pi,pi)。
        输入：a/b 弧度值；输出：最短有符号角差。
        """
        d = (a - b + math.pi) % (2*math.pi) - math.pi
        return d

    @staticmethod
    def _cone_axis_and_theta(roi):
        """从四点 ROI 推导运动锥轴向和开角。
        输入：roi=[E1,E2,O2,O1]；输出：(二维轴向单位向量, 开角度数)。
        """
        E1, E2, O2, O1 = roi
        v1 = Fasttracker._normalize(np.array(O2) - np.array(E1))
        v2 = Fasttracker._normalize(np.array(O1) - np.array(E2))
        axis = Fasttracker._normalize(v1 + v2)  # average direction
        dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        theta = math.degrees(math.acos(dot))    # opening angle
        return axis, theta

    def _clamp_to_cone(self, anchor_pt, curr_pt, axis_u, theta_deg):
        """把超出允许方向锥的位移旋转到最近边界。
        输入：anchor_pt/curr_pt、axis_u 二维向量、theta_deg 开角；
        输出：修正后的二维当前点，保持位移长度；长度小于 3 像素时直接返回原点。
        """
        delta = np.asarray(curr_pt, dtype=float) - np.asarray(anchor_pt, dtype=float)
        mag = np.linalg.norm(delta)
        if mag < 3.0: # configurable
            return curr_pt  # no displacement, nothing to adjust

        # Normalize vectors
        delta_u = delta / mag
        axis_u  = self._normalize(np.asarray(axis_u, dtype=float))

        # Angle between delta and axis_u (0..pi)
        cosang = float(np.clip(np.dot(delta_u, axis_u), -1.0, 1.0))
        ang = math.acos(cosang)
        half = math.radians(theta_deg) * 0.5

        if ang <= half:
            # Already within cone
            return curr_pt

        # Determine which side to clamp to (sign via 2D cross product z-component)
        cross_z = axis_u[0] * delta_u[1] - axis_u[1] * delta_u[0]
        sign = 1.0 if cross_z > 0 else -1.0  # +half on left side, -half on right side

        # Build the boundary direction by rotating axis_u by -+half
        c, s = math.cos(sign * half), math.sin(sign * half)

        # Rotation matrix R(theta/2) = [ [c -s], [s  c] ]
        # rotate axis_u by this matrix to get boundary direction
        boundary_dir = np.array([axis_u[0]*c - axis_u[1]*s, axis_u[0]*s + axis_u[1]*c], dtype=float)

        # Preserve the magnitude of delta
        # New point = pk_N + boundary_dir * |mag|
        clamped = np.asarray(anchor_pt, dtype=float) + boundary_dir * mag
        return clamped

def joint_stracks(tlista, tlistb):
    """按 track_id 合并两组轨迹并去重。
    输入：两个 list[STrack]；输出：合并列表，ID 冲突时保留前一列表对象。
    """
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    """从第一组轨迹中排除第二组已有 ID。
    输入：两个 list[STrack]；输出：按 track_id 差集得到的列表。
    """
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    """剔除活动池与丢失池之间高度重叠的重复轨迹。
    输入：两组轨迹；输出：(保留的活动列表,保留的丢失列表)。
    以 IoU 距离小于 0.15 判重，并比较 frame_id-start_frame 决定保留项。
    """
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb

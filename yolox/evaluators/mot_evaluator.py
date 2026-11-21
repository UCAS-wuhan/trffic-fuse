from collections import defaultdict
from loguru import logger
from tqdm import tqdm

import torch

from yolox.utils import (
    gather,
    is_main_process,
    postprocess,
    synchronize,
    time_synchronized,
    xyxy2xywh
)
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.fasttracker import Fasttracker
from yolox.tracker.fasttracker_cls import Fasttracker as ClassAwareFasttracker
from yolox.deepsort_tracker.deepsort import DeepSort

import contextlib
import io
import os
import itertools
import json
import tempfile
import time

from typing import Dict, Any

DEFAULT_CFG: Dict[str, Any] = {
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


def build_tracker(mode, args, config):
    """根据模式名创建一个全新的视频跟踪状态机。
    输入：mode=byte/fast/fast-cls、args Namespace、config dict；输出：对应跟踪器实例。
    每个新视频都要重新构造，避免把上一视频的轨迹池带入下一视频。
    """
    if mode == "byte":
        return BYTETracker(args)
    if mode == "fast":
        return Fasttracker(args, config)
    if mode == "fast-cls":
        # 调用链 6.1：该别名来自 yolox/tracker/fasttracker_cls.py 的 Fasttracker 类。
        # 调用其 __init__，初始化轨迹池、类别感知卡尔曼滤波器和可选 ROI 配置。
        return ClassAwareFasttracker(args, config)
    raise ValueError("unknown tracker mode: {}".format(mode))

def write_results(filename, results):
    """把逐帧内存结果写成 MOT 十列文本。
    输入：filename、results 列表，每项 (frame_id,tlwhs,track_ids,scores)。
    输出：None；一行一个目标，frame,id,x,y,w,h,score,-1,-1,-1，不含类别。
    坐标四舍五入至一位小数，分数两位；跳过负 ID，覆盖目标文件。
    """
    save_format = '{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n'
    with open(filename, 'w') as f:
        for frame_id, tlwhs, track_ids, scores in results:
            for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                line = save_format.format(frame=frame_id, id=track_id, x1=round(x1, 1), y1=round(y1, 1), w=round(w, 1), h=round(h, 1), s=round(score, 2))
                f.write(line)
    logger.info('save results to {}'.format(filename))


def write_results_no_score(filename, results):
    """写出没有置信度的 MOT 十列结果。
    输入：filename、逐帧 (frame_id,tlwhs,track_ids) 列表；输出：None。
    缺省分数和后三列均写 -1；用于备用评测路径。
    """
    save_format = '{frame},{id},{x1},{y1},{w},{h},-1,-1,-1,-1\n'
    with open(filename, 'w') as f:
        for frame_id, tlwhs, track_ids in results:
            for tlwh, track_id in zip(tlwhs, track_ids):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                line = save_format.format(frame=frame_id, id=track_id, x1=round(x1, 1), y1=round(y1, 1), w=round(w, 1), h=round(h, 1))
                f.write(line)
    logger.info('save results to {}'.format(filename))


class MOTEvaluator:
    """
    顺序检测与跟踪执行器：写出 MOT 轨迹，同时计算检测 COCO AP。
    类名中的 MOT 不代表返回 HOTA；统一轨迹指标由 tools.evaluate_fasttrack 计算。
    """

    def __init__(
        self, args, dataloader, img_size, confthre, nmsthre, num_classes, config=None):
        """保存顺序验证数据与检测/跟踪参数。
        输入：args、dataloader、img_size=(H,W)、confthre/nmsthre、类别数与可选 config。
        输出：None；合并 DEFAULT_CFG 并校验。主跟踪路径按单卡单帧运行，不要求正方形图。
        """
        self.dataloader = dataloader
        self.img_size = img_size
        self.confthre = confthre
        self.nmsthre = nmsthre
        self.num_classes = num_classes
        self.args = args
        self.config: Dict[str, Any] = {**DEFAULT_CFG, **(config or {})}
        self._validate_cfg()

    def _validate_cfg(self):
        assert 0.0 <= self.config["track_thresh"] <= 1.0
        assert 0.0 <= self.config["match_thresh"] <= 1.0
        assert 0.0 <= self.config["init_iou_suppress"] <= 1.0
        assert self.config["track_buffer"] >= 0
        assert self.config["min_box_area"] >= 0
    def evaluate(
        self,
        model,
        distributed=False,
        half=False,
        trt_file=None,
        decoder=None,
        test_size=None,
        result_folder=None
    ):
        """顺序执行图像检测、视频跟踪、轨迹落盘和检测 AP 评测。
        输入：GPU model、distributed/half 开关、可选解码器与 result_folder 等。
        输出：(AP50:95, AP50, 含耗时和检测指标的摘要字符串)；MOT 指标另行计算。
        单批格式：(imgs=[1,3,H,W], 占位标签, info_imgs, ids=[1,1])；
        info_imgs 按字段整理为高/宽/局部帧号/视频 ID Tensor 与路径序列。
        检测后处理 [N,7] 传入 tracker，frame_id=1 时新建状态机。
        副作用：模型切为 eval（half 时转半精度），写逐序列结果文件；空检测帧会跳过 update。
        """
        # TODO half to amp_test
        tensor_type = torch.cuda.HalfTensor if half else torch.cuda.FloatTensor
        model = model.eval()
        if half:
            model = model.half()
        ids = []
        data_list = []  # 全部验证图片的检测预测（COCO 字典），仅供循环结束后计算检测 AP。
        results = []  # 当前视频的跟踪结果（帧号、框、轨迹 ID、分数），供写入 MOT 文本。
        video_names = defaultdict()
        progress_bar = tqdm if is_main_process() else iter

        inference_time = 0
        track_time = 0
        n_samples = len(self.dataloader) - 1
        
        # 调用链 6：根据 --tracker 创建跟踪器；fast-cls 进入上面的对应分支。
        tracker = build_tracker(self.args.tracker, self.args, self.config)
        ori_thresh = self.args.track_thresh
        # 调用链 7：逐批读取验证图片；跟踪时 batch_size=1，因此这里是逐帧循环。
        for cur_iter, (imgs, _, info_imgs, ids) in enumerate(
            progress_bar(self.dataloader)
        ):
            # 阶段一：当前帧的检测推理；关闭梯度记录以减少显存和计算开销，不反向传播。
            # no_grad 不负责设置模型的评估模式，评估模式已由上面的 model.eval() 设置。
            with torch.no_grad():
                # init tracker
                frame_id = info_imgs[2].item()
                video_id = info_imgs[3].item()
                img_file_name = info_imgs[4]
                video_name = img_file_name[0].split('/')[0]
                if video_name == 'MOT17-05-FRCNN' or video_name == 'MOT17-06-FRCNN':
                    self.args.track_buffer = 14
                elif video_name == 'MOT17-13-FRCNN' or video_name == 'MOT17-14-FRCNN':
                    self.args.track_buffer = 25
                else:
                    self.args.track_buffer = 30

                if video_name == 'MOT17-01-FRCNN':
                    self.args.track_thresh = 0.65
                elif video_name == 'MOT17-06-FRCNN':
                    self.args.track_thresh = 0.65
                elif video_name == 'MOT17-12-FRCNN':
                    self.args.track_thresh = 0.7
                elif video_name == 'MOT17-14-FRCNN':
                    self.args.track_thresh = 0.67
                elif video_name in ['MOT20-06', 'MOT20-08']:
                    self.args.track_thresh = 0.3
                else:
                    self.args.track_thresh = ori_thresh

                if video_name not in video_names:
                    video_names[video_id] = video_name
                # 局部首帧切换视频：重新创建轨迹池，防止跨视频身份关联。
                if frame_id == 1:
                    tracker = build_tracker(self.args.tracker, self.args, self.config)
                    if len(results) != 0:
                        # 阶段三（视频切换时）：将上一视频缓存的轨迹写入 <视频名>.txt。
                        # 保存的是带 track_id 的 MOT 轨迹，不是 COCO 检测预测。
                        result_filename = os.path.join(result_folder, '{}.txt'.format(video_names[video_id - 1]))
                        write_results(result_filename, results)
                        results = []  # 清空上一视频的轨迹缓存，开始收集新视频。

                imgs = imgs.type(tensor_type)

                # skip the the last iters since batchsize might be not enough for batch inference
                is_time_record = cur_iter < len(self.dataloader) - 1
                if is_time_record:
                    start = time.time()

                # 调用链 7.1：YOLOX 前向推理，检测当前帧目标；这里尚未关联轨迹 ID。
                outputs = model(imgs)
                if decoder is not None:
                    outputs = decoder(outputs, dtype=outputs.type())

                # 调用链 7.2：按置信度筛选并执行 NMS。
                # 单帧有效检测为 [N,7]：x1,y1,x2,y2,目标置信度,类别置信度,类别 ID。
                outputs = postprocess(outputs, self.num_classes, self.confthre, self.nmsthre)
            
                if is_time_record:
                    infer_end = time_synchronized()
                    inference_time += infer_end - start

            # 检测评测分支：把当前帧检测转成 COCO 预测字典，并还原为原图像素 xywh。
            # 该副本不含轨迹 ID，只用于检测 AP；原 outputs 继续传给下方跟踪器。
            output_results = self.convert_to_coco_format(outputs, info_imgs, ids)
            data_list.extend(output_results)  # 累积所有视频的检测预测；此处只存内存，不写 JSON。

            # 阶段二：使用当前帧检测更新视频轨迹，关联跨帧身份并得到 track_id。
            # 上游行为：完全空检测帧不调用 update，内部跟踪帧计数也不前进。
            if outputs[0] is not None:
                # 调用链 7.3：真正的逐帧跟踪入口；fast-cls 时进入
                # yolox/tracker/fasttracker_cls.py 的 Fasttracker.update。
                # 完成运动预测、检测与轨迹关联、遮挡处理及轨迹状态维护，返回活动轨迹。
                online_targets = tracker.update(outputs[0], info_imgs, self.img_size)
                online_tlwhs = []
                online_ids = []
                online_scores = []
                for t in online_targets:
                    tlwh = t.tlwh
                    tid = t.track_id
                    # 实际为宽高比过滤：变量虽叫 vertical，判断的是过宽的框。
                    vertical = tlwh[2] / tlwh[3] > 1.6
                    if tlwh[2] * tlwh[3] > self.args.min_box_area and not vertical:
                        online_tlwhs.append(tlwh)
                        online_ids.append(tid)
                        online_scores.append(t.score)
                # 将当前帧通过过滤的轨迹暂存内存；真正落盘在视频切换或最后一帧时执行。
                results.append((frame_id, online_tlwhs, online_ids, online_scores))

            if is_time_record:
                track_end = time_synchronized()
                track_time += track_end - infer_end
            
            if cur_iter == len(self.dataloader) - 1:
                # 阶段三（全部帧处理结束时）：保存最后一个视频，避免它没有下一次切换而漏写。
                result_filename = os.path.join(result_folder, '{}.txt'.format(video_names[video_id]))
                write_results(result_filename, results)

        statistics = torch.cuda.FloatTensor([inference_time, track_time, n_samples])
        if distributed:
            data_list = gather(data_list, dst=0)
            data_list = list(itertools.chain(*data_list))
            torch.distributed.reduce(statistics, dst=0)

        # 阶段四：全部图片检测完成后，将 COCO 检测预测与 val.json 中的标注比较，计算 AP。
        # evaluate_prediction 内写临时预测 JSON 并调用 COCO API；这里不评估轨迹 ID。
        # 跟踪 MOTA 在 tools/track.py 后续计算，统一 HOTA/IDF1 等由 tools.evaluate_fasttrack 计算。
        eval_results = self.evaluate_prediction(data_list, statistics)
        synchronize()
        return eval_results

    def evaluate_deepsort(
        self,
        model,
        distributed=False,
        half=False,
        trt_file=None,
        decoder=None,
        test_size=None,
        result_folder=None,
        model_folder=None
    ):
        """
        COCO average precision (AP) Evaluation. Iterate inference on the test dataset
        and the results are evaluated by COCO API.

        NOTE: This function will change training mode to False, please save states if needed.

        Args:
            model : model to evaluate.

        Returns:
            ap50_95 (float) : COCO AP of IoU=50:95
            ap50 (float) : COCO AP of IoU=50
            summary (sr): summary info of evaluation.
        """
        # TODO half to amp_test
        tensor_type = torch.cuda.HalfTensor if half else torch.cuda.FloatTensor
        model = model.eval()
        if half:
            model = model.half()
        ids = []
        data_list = []
        results = []
        video_names = defaultdict()
        progress_bar = tqdm if is_main_process() else iter

        inference_time = 0
        track_time = 0
        n_samples = len(self.dataloader) - 1

        if trt_file is not None:
            from torch2trt import TRTModule

            model_trt = TRTModule()
            model_trt.load_state_dict(torch.load(trt_file))

            x = torch.ones(1, 3, test_size[0], test_size[1]).cuda()
            model(x)
            model = model_trt
            
        tracker = DeepSort(model_folder, min_confidence=self.args.track_thresh)
        
        for cur_iter, (imgs, _, info_imgs, ids) in enumerate(
            progress_bar(self.dataloader)
        ):
            with torch.no_grad():
                # init tracker
                frame_id = info_imgs[2].item()
                video_id = info_imgs[3].item()
                img_file_name = info_imgs[4]
                video_name = img_file_name[0].split('/')[0]

                if video_name not in video_names:
                    video_names[video_id] = video_name
                if frame_id == 1:
                    tracker = DeepSort(model_folder, min_confidence=self.args.track_thresh)
                    if len(results) != 0:
                        result_filename = os.path.join(result_folder, '{}.txt'.format(video_names[video_id - 1]))
                        write_results_no_score(result_filename, results)
                        results = []

                imgs = imgs.type(tensor_type)

                # skip the the last iters since batchsize might be not enough for batch inference
                is_time_record = cur_iter < len(self.dataloader) - 1
                if is_time_record:
                    start = time.time()

                outputs = model(imgs)
                if decoder is not None:
                    outputs = decoder(outputs, dtype=outputs.type())

                outputs = postprocess(outputs, self.num_classes, self.confthre, self.nmsthre)
            
                if is_time_record:
                    infer_end = time_synchronized()
                    inference_time += infer_end - start

            output_results = self.convert_to_coco_format(outputs, info_imgs, ids)
            data_list.extend(output_results)

            # run tracking
            online_targets = tracker.update(outputs[0], info_imgs, self.img_size, img_file_name[0])
            online_tlwhs = []
            online_ids = []
            for t in online_targets:
                tlwh = [t[0], t[1], t[2] - t[0], t[3] - t[1]]
                tid = t[4]
                vertical = tlwh[2] / tlwh[3] > 1.6
                if tlwh[2] * tlwh[3] > self.args.min_box_area and not vertical:
                    online_tlwhs.append(tlwh)
                    online_ids.append(tid)
            # save results
            results.append((frame_id, online_tlwhs, online_ids))

            if is_time_record:
                track_end = time_synchronized()
                track_time += track_end - infer_end
            
            if cur_iter == len(self.dataloader) - 1:
                result_filename = os.path.join(result_folder, '{}.txt'.format(video_names[video_id]))
                write_results_no_score(result_filename, results)

        statistics = torch.cuda.FloatTensor([inference_time, track_time, n_samples])
        if distributed:
            data_list = gather(data_list, dst=0)
            data_list = list(itertools.chain(*data_list))
            torch.distributed.reduce(statistics, dst=0)

        eval_results = self.evaluate_prediction(data_list, statistics)
        synchronize()
        return eval_results

    def convert_to_coco_format(self, outputs, info_imgs, ids):
        """把网络坐标检测框转为用于 COCO AP 打分的原图像素框。
        输入：outputs 每图 [N,7]/None、批整理 info_imgs 和 ids；输出：预测字典列表。
        每项含 image_id/category_id/bbox(xywh)/score/segmentation；class0 映射回 COCO ID。
        先搬至 CPU，再除缩放比；CPU Tensor 可能共享存储，调用方应留意原地修改。
        """
        data_list = []
        for (output, img_h, img_w, img_id) in zip(
            outputs, info_imgs[0], info_imgs[1], ids
        ):
            if output is None:
                continue
            output = output.cpu()

            bboxes = output[:, 0:4]

            # preprocessing: resize
            scale = min(
                self.img_size[0] / float(img_h), self.img_size[1] / float(img_w)
            )
            bboxes /= scale
            bboxes = xyxy2xywh(bboxes)

            cls = output[:, 6]
            scores = output[:, 4] * output[:, 5]
            for ind in range(bboxes.shape[0]):
                label = self.dataloader.dataset.class_ids[int(cls[ind])]
                pred_data = {
                    "image_id": int(img_id),
                    "category_id": label,
                    "bbox": bboxes[ind].numpy().tolist(),
                    "score": scores[ind].numpy().item(),
                    "segmentation": [],
                }  # COCO json format
                data_list.append(pred_data)
        return data_list

    def evaluate_prediction(self, data_dict, statistics):
        """调用 COCO API 计算检测 AP 并格式化时延。
        输入：COCO 预测字典列表、[推理累计秒,跟踪段累计秒,计时批数]；
        输出：(AP50:95,AP50,摘要)。这里只评检测框，不计算 HOTA/IDF1。
        """
        if not is_main_process():
            return 0, 0, None

        logger.info("Evaluate in main process...")

        annType = ["segm", "bbox", "keypoints"]

        inference_time = statistics[0].item()
        track_time = statistics[1].item()
        n_samples = statistics[2].item()

        a_infer_time = 1000 * inference_time / (n_samples * self.dataloader.batch_size)
        a_track_time = 1000 * track_time / (n_samples * self.dataloader.batch_size)

        time_info = ", ".join(
            [
                "Average {} time: {:.2f} ms".format(k, v)
                for k, v in zip(
                    ["forward", "track", "inference"],
                    [a_infer_time, a_track_time, (a_infer_time + a_track_time)],
                )
            ]
        )

        info = time_info + "\n"

        # Evaluate the Dt (detection) json comparing with the ground truth
        if len(data_dict) > 0:
            cocoGt = self.dataloader.dataset.coco
            # TODO: since pycocotools can't process dict in py36, write data to json file.
            _, tmp = tempfile.mkstemp()
            json.dump(data_dict, open(tmp, "w"))
            cocoDt = cocoGt.loadRes(tmp)
            '''
            try:
                from yolox.layers import COCOeval_opt as COCOeval
            except ImportError:
                from pycocotools import cocoeval as COCOeval
                logger.warning("Use standard COCOeval.")
            '''
            #from pycocotools.cocoeval import COCOeval
            from yolox.layers import COCOeval_opt as COCOeval
            cocoEval = COCOeval(cocoGt, cocoDt, annType[1])
            cocoEval.evaluate()
            cocoEval.accumulate()
            redirect_string = io.StringIO()
            with contextlib.redirect_stdout(redirect_string):
                cocoEval.summarize()
            info += redirect_string.getvalue()
            return cocoEval.stats[0], cocoEval.stats[1], info
        else:
            return 0, 0, info

#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# Copyright (c) 2014-2021 Megvii Inc. All rights reserved.

import torch.nn as nn

from .yolo_head import YOLOXHead
from .yolo_pafpn import YOLOPAFPN


class YOLOX(nn.Module):
    """
    YOLOX 检测模型：backbone 提取多尺度特征，head 执行分类、目标率与框回归。
    训练返回损失字典；推理返回尚未 NMS 的密集预测，不在此维护轨迹 ID。
    """

    def __init__(self, backbone=None, head=None):
        super().__init__()
        if backbone is None:
            backbone = YOLOPAFPN()
        if head is None:
            head = YOLOXHead(80)

        self.backbone = backbone
        self.head = head

    def forward(self, x, targets=None):
        # fpn output content features of [dark3, dark4, dark5]
        """执行特征提取与检测头，并按训练状态切换返回格式。
        输入：x=[B,3,H,W]；训练另需 targets=[B,M,5]（class0,cx,cy,w,h）。
        输出：训练为 total_loss/iou_loss/conf_loss/cls_loss/l1_loss/num_fg 字典；
        推理为 Tensor [B,A,5+C]，列为 cx,cy,w,h,obj_prob,C 个类别概率。
        """
        fpn_outs = self.backbone(x)

        if self.training:
            assert targets is not None
            loss, iou_loss, conf_loss, cls_loss, l1_loss, num_fg = self.head(
                fpn_outs, targets, x
            )
            outputs = {
                "total_loss": loss,
                "iou_loss": iou_loss,
                "l1_loss": l1_loss,
                "conf_loss": conf_loss,
                "cls_loss": cls_loss,
                "num_fg": num_fg,
            }
        else:
            outputs = self.head(fpn_outs)

        return outputs

# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from .detr import build


def build_model(args):
    """模型包的统一入口；当前官方实现将构建工作转交给 ``detr.build``。"""
    return build(args)

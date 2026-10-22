# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch.utils.data
import torchvision

from .coco import build as build_coco


def get_coco_api_from_dataset(dataset):
    """从可能被 ``Subset`` 包裹的数据集中取出 pycocotools 的 COCO 对象。

    【通用基础】训练时可能只抽取原数据集的一部分形成 Subset；评估器仍需要
    最底层 CocoDetection 持有的 ``dataset.coco`` 来读取类别、图片和标注索引。
    """
    for _ in range(10):
        # if isinstance(dataset, torchvision.datasets.CocoDetection):
        #     break
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
    if isinstance(dataset, torchvision.datasets.CocoDetection):
        return dataset.coco


def build_dataset(image_set, args):
    """数据集工厂：依据配置把字符串选择转换成具体 Dataset 对象。

    普通目标检测走 ``datasets/coco.py::build``；全景分割是论文扩展功能，
    为避免只做检测时也强制安装 panopticapi，这里采用延迟 import。
    """
    if args.dataset_file == 'coco':
        return build_coco(image_set, args)
    if args.dataset_file == 'coco_panoptic':
        # to avoid making panopticapi required for coco
        from .coco_panoptic import build as build_coco_panoptic
        return build_coco_panoptic(image_set, args)
    raise ValueError(f'dataset {args.dataset_file} not supported')

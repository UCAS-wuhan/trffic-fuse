# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""把磁盘上的 COCO 2017 转换成 DETR 能直接训练的数据。

磁盘输入有两部分：

* ``train2017/*.jpg`` 或 ``val2017/*.jpg``：PIL 读取的 RGB 图片；
* ``annotations/instances_*.json``：每个目标的 category_id、bbox、area 等。

COCO JSON 的 bbox 是像素坐标 ``[x左上, y左上, 宽, 高]``。本文件先变为
像素 ``[x0,y0,x1,y1]``，同步做裁剪/缩放/翻转；最后 ``Normalize`` 再变成
DETR 损失使用的归一化 ``[cx,cy,w,h]``。

【来源】Dataset 包装与大部分预处理来自 torchvision detection reference；
它是通用检测基础设施，不是 DETR 的论文创新。
"""
from pathlib import Path

import torch
import torch.utils.data
import torchvision
from pycocotools import mask as coco_mask

import datasets.transforms as T


class CocoDetection(torchvision.datasets.CocoDetection):
    """在 torchvision COCO 数据集之上增加 DETR 所需的 target 预处理。"""
    def __init__(self, img_folder, ann_file, transforms, return_masks):
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks)

    def __getitem__(self, idx):
        """读取一张图片，并返回 ``(image_tensor, target_dict)``。

        调用链：父类读取 JPEG/原始标注 -> prepare 整理字段 -> transforms 同步
        修改图片与框。训练变换结束后的 image 为 [3,H,W] float32；target 中：
        ``boxes``=[N,4]、``labels``=[N]、``image_id``=[1]，N 可因图片而不同。
        """
        img, target = super(CocoDetection, self).__getitem__(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
        img, target = self.prepare(img, target)
        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target


def convert_coco_poly_to_mask(segmentations, height, width):
    """把 COCO 多边形/RLE 解码为 [N,H,W] 二值 mask；仅 ``--masks`` 使用。"""
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ConvertCocoPolysToMask(object):
    """把 pycocotools 返回的标注列表整理为张量字典。

    类名沿用官方源码，实际即使不返回 mask，也负责 boxes/labels 等检测字段。
    """
    def __init__(self, return_masks=False):
        self.return_masks = return_masks

    def __call__(self, image, target):
        # PIL.Image.size 的顺序是 (W,H)，而张量空间维度通常写作 (H,W)。
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]

        # crowd 区域不是一个边界清晰的单实例，普通 bbox 训练中将其排除。
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        # COCO 原始格式 xywh -> 检测增强常用的 xyxy。
        boxes = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        # 裁到图像边界后，宽或高为 0 的退化框必须删除；所有逐目标字段必须用
        # 同一个 keep 同步过滤，否则标签会与框错位。
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        # orig_size 永远保留原图 [H,W]，最终恢复预测框使用；size 会随增强更新。
        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target


def make_coco_transforms(image_set):
    """建立论文中的训练增强与确定性的验证预处理。

    【为什么多尺度】让同一物体以不同像素尺度出现，提高尺度鲁棒性。
    【为什么随机裁剪】论文报告它有助于模型学习物体间的全局关系。
    【通用基础】翻转、缩放、裁剪、ImageNet 归一化都是常见视觉增强。
    """

    # ToTensor: PIL [0,255] -> float [0,1]、通道前置 [3,H,W]；
    # Normalize: 用 ImageNet 统计量标准化，并把框转为归一化 cxcywh。
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]

    if image_set == 'train':
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomSelect(
                T.RandomResize(scales, max_size=1333),
                T.Compose([
                    T.RandomResize([400, 500, 600]),
                    T.RandomSizeCrop(384, 600),
                    T.RandomResize(scales, max_size=1333),
                ])
            ),
            normalize,
        ])

    if image_set == 'val':
        return T.Compose([
            T.RandomResize([800], max_size=1333),
            normalize,
        ])

    raise ValueError(f'unknown {image_set}')


def build(image_set, args):
    """把 ``--coco_path`` 与 train/val 名称解析成真正的数据集对象。"""
    root = Path(args.coco_path)
    assert root.exists(), f'provided COCO path {root} does not exist'
    mode = 'instances'
    # 本项目宿主机路径是 /data/datasets/COCO，容器内映射为 /datasets/COCO。
    # 目录结构必须是 train2017/、val2017/、annotations/。
    PATHS = {
        "train": (root / "train2017", root / "annotations" / f'{mode}_train2017.json'),
        "val": (root / "val2017", root / "annotations" / f'{mode}_val2017.json'),
    }

    img_folder, ann_file = PATHS[image_set]
    dataset = CocoDetection(img_folder, ann_file, transforms=make_coco_transforms(image_set), return_masks=args.masks)
    return dataset

import cv2
import numpy as np
from pycocotools.coco import COCO

import os

from ..dataloading import get_yolox_datadir
from .datasets_wrapper import Dataset


class MOTDataset(Dataset):
    """
    读取含 frame_id/video_id/track_id 扩展的 COCO 标注和逐帧图像。
    训练与验证共用此数据集，返回格式由传入的 preproc 决定。
    """

    def __init__(
        self,
        data_dir=None,
        json_file="train_half.json",
        name="train",
        img_size=(608, 1088),
        preproc=None,
    ):
        """缓存 COCO 标注和图像顺序。
        输入：data_dir、annotations 下的 json_file、图像子目录 name、(H,W)、preproc。
        输出：None；self.ids 保留 COCO 图像顺序，class_ids 保存排序后的类别 ID。
        """
        super().__init__(img_size)
        if data_dir is None:
            data_dir = os.path.join(get_yolox_datadir(), "mot")
        self.data_dir = data_dir
        self.json_file = json_file

        self.coco = COCO(os.path.join(self.data_dir, "annotations", self.json_file))
        self.ids = self.coco.getImgIds()
        self.class_ids = sorted(self.coco.getCatIds())
        cats = self.coco.loadCats(self.coco.getCatIds())
        self._classes = tuple([c["name"] for c in cats])
        self.annotations = self._load_coco_annotations()
        self.name = name
        self.img_size = img_size
        self.preproc = preproc

    def __len__(self):
        return len(self.ids)

    def _load_coco_annotations(self):
        return [self.load_anno_from_ids(_ids) for _ids in self.ids]

    def load_anno_from_ids(self, id_):
        """将一幅图的 COCO 标注转换为加载器内部格式。
        输入：全局 image_id；输出：(res, img_info, file_name)。
        res 为 float64 [N,6]：[x1,y1,x2,y2,class0,track_id]，原图像素坐标；
        img_info=(原高,原宽,局部帧号,video_id,相对图像路径)，class0 为 0..8。
        """
        im_ann = self.coco.loadImgs(id_)[0]
        width = im_ann["width"]
        height = im_ann["height"]
        frame_id = im_ann["frame_id"]
        video_id = im_ann["video_id"]
        anno_ids = self.coco.getAnnIds(imgIds=[int(id_)], iscrowd=False)
        annotations = self.coco.loadAnns(anno_ids)
        objs = []
        for obj in annotations:
            x1 = obj["bbox"][0]
            y1 = obj["bbox"][1]
            x2 = x1 + obj["bbox"][2]
            y2 = y1 + obj["bbox"][3]
            if obj["area"] > 0 and x2 >= x1 and y2 >= y1:
                obj["clean_bbox"] = [x1, y1, x2, y2]
                objs.append(obj)

        num_objs = len(objs)

        res = np.zeros((num_objs, 6))

        for ix, obj in enumerate(objs):
            cls = self.class_ids.index(obj["category_id"])
            res[ix, 0:4] = obj["clean_bbox"]
            res[ix, 4] = cls
            res[ix, 5] = obj["track_id"]

        file_name = im_ann["file_name"] if "file_name" in im_ann else "{:012}".format(id_) + ".jpg"
        img_info = (height, width, frame_id, video_id, file_name)

        del im_ann, annotations

        return (res, img_info, file_name)

    def load_anno(self, index):
        return self.annotations[index][0]

    def pull_item(self, index):
        """读取尚未增强的单张图像和标注副本。
        输入：数据集索引 index（不是 image_id）；输出：(img,res,img_info,img_id)。
        img 为 OpenCV BGR uint8 [H0,W0,3]；res 为 [N,6]；img_id 为 [1] 整数数组。
        """
        id_ = self.ids[index]

        res, img_info, file_name = self.annotations[index]
        # load image and preprocess
        img_file = os.path.join(
            self.data_dir, self.name, file_name
        )
        img = cv2.imread(img_file)
        assert img is not None

        return img, res.copy(), img_info, np.array([id_])

    @Dataset.resize_getitem
    def __getitem__(self, index):
        """加载单帧并应用训练或验证变换。
        输入：index（由 resize_getitem 装饰器兼容动态输入尺寸）；
        输出：(img,target,img_info,img_id)，默认批整理再转为 Tensor。
        训练 target=[M,6]，列为 [class0,cx,cy,w,h,track_id]，像素坐标而非 0..1；
        验证 target=[1,5] 全零占位。img_info 始终是原高/原宽/帧号/视频 ID/文件名。
        """
        img, target, img_info, img_id = self.pull_item(index)

        if self.preproc is not None:
            img, target = self.preproc(img, target, self.input_dim)
        return img, target, img_info, img_id

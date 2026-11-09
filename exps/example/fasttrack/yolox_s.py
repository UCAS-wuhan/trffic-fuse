from pathlib import Path

import torch
import torch.distributed as dist

from yolox.exp import Exp as YOLOXExp


class Exp(YOLOXExp):
    def __init__(self):
        """配置本机九类 YOLOX-S 实验。
        输入：无；输出：None，设置模型深宽、数据路径、608×1088 尺寸和训练日程。
        本文件覆盖数据加载；模型、优化器和学习率策略继承 YOLOXExp。
        """
        super().__init__()
        self.num_classes = 9
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = Path(__file__).stem
        self.data_dir = str(Path(__file__).resolve().parents[3] / "data/fasttrack")
        self.train_ann = "train.json"
        self.val_ann = "val.json"
        self.input_size = (608, 1088)
        self.test_size = (608, 1088)
        self.random_size = (12, 26)
        self.max_epoch = 10
        self.print_interval = 20
        self.eval_interval = 5
        self.test_conf = 0.001
        self.nmsthre = 0.7
        self.no_aug_epochs = 2
        self.basic_lr_per_img = 0.001 / 64.0
        self.warmup_epochs = 1
        self.data_num_workers = 8
        self.seed = 42

    def get_data_loader(self, batch_size, is_distributed, no_aug=False):
        """构造带 Mosaic/MixUp 的训练 DataLoader。
        输入：总 batch_size、is_distributed、no_aug；输出：自定义 DataLoader。
        每批为图像 [B,3,H,W]、标签 [B,1000,6] 及元信息/图像 ID。
        标签列为 [class0,cx,cy,w,h,track_id]，框为增强后像素坐标，空行补零。
        """
        from yolox.data import (
            DataLoader,
            InfiniteSampler,
            MOTDataset,
            MosaicDetection,
            TrainTransform,
            YoloBatchSampler,
        )

        dataset = MOTDataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="",
            img_size=self.input_size,
            preproc=TrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=500,
            ),
        )
        dataset = MosaicDetection(
            dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=1000,
            ),
            degrees=self.degrees,
            translate=self.translate,
            scale=self.scale,
            shear=self.shear,
            perspective=self.perspective,
            enable_mixup=self.enable_mixup,
        )
        self.dataset = dataset

        if is_distributed:
            batch_size //= dist.get_world_size()
        sampler = InfiniteSampler(len(dataset), seed=self.seed)
        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            input_dimension=self.input_size,
            mosaic=not no_aug,
        )
        return DataLoader(
            dataset,
            num_workers=self.data_num_workers,
            pin_memory=True,
            batch_sampler=batch_sampler,
        )

    def get_eval_loader(self, batch_size, is_distributed, testdev=False):
        """按 COCO images 顺序构造验证 DataLoader。
        输入：总 batch_size、分布式开关、兼容参数 testdev；输出：PyTorch DataLoader。
        验证不做随机增强；跟踪入口要求单卡 batch_size=1，保持视频与帧顺序。
        """
        from yolox.data import MOTDataset, ValTransform

        dataset = MOTDataset(
            data_dir=self.data_dir,
            json_file=self.val_ann,
            name="",
            img_size=self.test_size,
            preproc=ValTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        )
        if is_distributed:
            batch_size //= dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset, shuffle=False
            )
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=self.data_num_workers,
            pin_memory=True,
        )

    def get_evaluator(self, batch_size, is_distributed, testdev=False):
        """构造训练期间的检测 AP 评测器。
        输入：batch_size/is_distributed/testdev；输出：COCOEvaluator，不运行跟踪。
        """
        from yolox.evaluators import COCOEvaluator

        return COCOEvaluator(
            dataloader=self.get_eval_loader(batch_size, is_distributed, testdev),
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
            testdev=testdev,
        )


#!/usr/bin/env python3
from __future__ import annotations

import argparse
import configparser
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Category:
    id: int
    name: str


# Raw MOT class ID -> contiguous COCO category in the order expected by DT_CLASS.
CLASS_MAP = {
    1: Category(1, "person"),
    7: Category(2, "bike"),
    14: Category(3, "pm"),
    8: Category(4, "motorbike"),
    6: Category(5, "car"),
    4: Category(6, "truck_small"),
    5: Category(7, "truck_big"),
    2: Category(8, "bus_small"),
    3: Category(9, "bus_big"),
}
EXCLUDED_CLASSES = {9: "ignore_region", 13: "heavy_equipment"}


@dataclass(frozen=True)
class SequenceManifest:
    name: str
    total_frames: int
    train_frames: int
    val_frames: int
    included_annotations: int


@dataclass(frozen=True)
class Manifest:
    source: str
    train_ratio: float
    categories: list[dict[str, int | str]]
    sequences: list[SequenceManifest]
    total_frames: int
    total_included_annotations: int
    excluded_rows: dict[str, int]

    def to_dict(self) -> dict:
        """将清单数据类递归转为可写入 JSON 的字典。
        输入：self 中的分区、类别和计数；输出：dict，不写文件。
        """
        return asdict(self)


@dataclass(frozen=True)
class GroundTruth:
    frame: int
    track_id: int
    x: float
    y: float
    width: float
    height: float
    confidence: float
    raw_class: int
    visibility: float


def _sequence_info(sequence: Path) -> tuple[int, int, int, int, str]:
    """读取一个 MOT 序列的图像尺寸、帧数和帧率。
    输入：sequence 序列目录 Path；输出：(总帧数, 宽, 高, FPS, 图像扩展名)。
    副作用：读取 seqinfo.ini；文件缺失时抛出 ValueError。
    """
    config = configparser.ConfigParser()
    path = sequence / "seqinfo.ini"
    if not config.read(path):
        raise ValueError(f"missing or unreadable sequence metadata: {path}")
    section = config["Sequence"]
    return (
        int(section["seqLength"]),
        int(section["imWidth"]),
        int(section["imHeight"]),
        int(section.get("frameRate", "30")),
        section.get("imExt", ".jpg"),
    )


def _parse_gt(path: Path, total_frames: int) -> list[GroundTruth]:
    """解析并校验原始九列 GT。
    输入：gt.txt 路径、序列总帧数；输出：list[GroundTruth]，框为原图像素 xywh。
    检查列数、帧范围、正尺寸和已知类别；此处保留待排除类别，由转换主流程过滤。
    """
    parsed: list[GroundTruth] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if len(row) != 9:
                raise ValueError(f"{path}:{line_number}: expected 9 fields, got {len(row)}")
            try:
                item = GroundTruth(
                    frame=int(row[0]),
                    track_id=int(row[1]),
                    x=float(row[2]),
                    y=float(row[3]),
                    width=float(row[4]),
                    height=float(row[5]),
                    confidence=float(row[6]),
                    raw_class=int(row[7]),
                    visibility=float(row[8]),
                )
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid numeric field") from error
            if not 1 <= item.frame <= total_frames:
                raise ValueError(f"{path}:{line_number}: frame {item.frame} outside 1..{total_frames}")
            if item.width <= 0 or item.height <= 0:
                raise ValueError(f"{path}:{line_number}: bounding box must have positive size")
            if item.raw_class not in CLASS_MAP and item.raw_class not in EXCLUDED_CLASSES:
                raise ValueError(f"{path}:{line_number}: unknown raw class {item.raw_class}")
            parsed.append(item)
    return parsed


def _categories() -> list[dict[str, int | str]]:
    """生成按 COCO ID 排序的九类元数据。
    输入：模块 CLASS_MAP；输出：list[dict]，每项含 id/name/supercategory，ID 为 1..9。
    """
    return [
        {"id": category.id, "name": category.name, "supercategory": "traffic"}
        for category in sorted(CLASS_MAP.values(), key=lambda value: value.id)
    ]


def _new_coco(split: str) -> dict:
    """创建带视频扩展字段的空 COCO 容器。
    输入：split 描述字符串；输出：含 info/images/annotations/videos/categories 的 dict。
    """
    return {
        "info": {"description": f"FastTrack-Benchmark temporal {split} split"},
        "images": [],
        "annotations": [],
        "videos": [],
        "categories": _categories(),
    }


def _write_json(path: Path, value: object) -> None:
    """创建父目录并写出确定格式的 UTF-8 JSON。
    输入：目标 Path、可序列化对象；输出：None，磁盘文件会被覆盖。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _link_sequence(sequence: Path, target: Path) -> None:
    """建立指向原始视频序列的目录符号链接。
    输入：原始 sequence 和目标 target Path；输出：None。
    相同链接保持不变；不同链接替换；目标为实体目录或文件时拒绝覆盖。
    """
    if target.is_symlink():
        if target.resolve() == sequence.resolve():
            return
        target.unlink()
    elif target.exists():
        raise ValueError(f"prepared sequence path already exists and is not a symlink: {target}")
    target.symlink_to(sequence.resolve(), target_is_directory=True)


def _mot_row(frame: int, item: GroundTruth) -> str:
    """把一个验证目标编码为 TrackEval 所需九列 GT 字符串。
    输入：验证段局部帧号、GroundTruth；输出：frame,id,x,y,w,h,1,1,visibility。
    原始 track_id 和像素框不变；类别统一为 1，用于类无关轨迹评测。
    """
    return ",".join(
        [
            str(frame),
            str(item.track_id),
            str(item.x),
            str(item.y),
            str(item.width),
            str(item.height),
            "1",
            "1",
            str(item.visibility),
        ]
    )


def _sequence_directories(source: Path) -> Iterable[Path]:
    """发现可转换的序列目录并按名称排序。
    输入：source 数据集 train 目录；输出：含 seqinfo.ini 和 gt/gt.txt 的 Path 列表。
    """
    return sorted(
        path
        for path in source.iterdir()
        if path.is_dir() and (path / "seqinfo.ini").is_file() and (path / "gt" / "gt.txt").is_file()
    )


def prepare_dataset(source: Path, output: Path, train_ratio: float = 0.8) -> Manifest:
    """按每序列时间切分生成检测训练标注与跟踪验证 GT。
    输入：source 原始 train 目录、output 输出目录、train_ratio（默认 0.8）。
    输出：Manifest；同时写 annotations/{train,val}.json、val_gt/、manifest.json。
    图像目录只建立符号链接；验证帧号从 1 重排，文件名保留原帧号。
    原始类别映射为 COCO 1..9，排除 ignore_region 和 heavy_equipment。
    """
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise ValueError(f"dataset source does not exist: {source}")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between zero and one")

    sequences = list(_sequence_directories(source))
    if not sequences:
        raise ValueError(f"no MOT sequences found under {source}")

    output.mkdir(parents=True, exist_ok=True)
    train = _new_coco("training")
    val = _new_coco("validation")
    sequence_manifests: list[SequenceManifest] = []
    excluded_rows = {name: 0 for name in EXCLUDED_CLASSES.values()}
    image_id = 1
    annotation_id = 1

    for video_id, sequence in enumerate(sequences, start=1):
        total_frames, width, height, frame_rate, image_extension = _sequence_info(sequence)
        if total_frames < 2:
            raise ValueError(f"sequence must contain at least two frames: {sequence}")
        train_frames = max(1, min(total_frames - 1, math.floor(total_frames * train_ratio)))
        rows = _parse_gt(sequence / "gt" / "gt.txt", total_frames)
        _link_sequence(sequence, output / sequence.name)

        train["videos"].append({"id": video_id, "file_name": sequence.name})
        val["videos"].append({"id": video_id, "file_name": sequence.name})
        image_ids: dict[int, int] = {}

        for original_frame in range(1, total_frames + 1):
            is_train = original_frame <= train_frames
            frame_id = original_frame if is_train else original_frame - train_frames
            image_path = sequence / "img1" / f"{original_frame:06d}{image_extension}"
            if not image_path.is_file():
                raise ValueError(f"missing frame declared by seqinfo.ini: {image_path}")
            record = {
                "id": image_id,
                "video_id": video_id,
                "frame_id": frame_id,
                "file_name": f"{sequence.name}/img1/{image_path.name}",
                "width": width,
                "height": height,
            }
            (train if is_train else val)["images"].append(record)
            image_ids[original_frame] = image_id
            image_id += 1

        val_mot_rows: list[str] = []
        included = 0
        for item in rows:
            if item.raw_class in EXCLUDED_CLASSES:
                excluded_rows[EXCLUDED_CLASSES[item.raw_class]] += 1
                continue
            category = CLASS_MAP[item.raw_class]
            is_train = item.frame <= train_frames
            annotation = {
                "id": annotation_id,
                "image_id": image_ids[item.frame],
                "category_id": category.id,
                "track_id": item.track_id,
                "bbox": [item.x, item.y, item.width, item.height],
                "area": item.width * item.height,
                "iscrowd": 0,
            }
            (train if is_train else val)["annotations"].append(annotation)
            annotation_id += 1
            included += 1
            if not is_train:
                val_mot_rows.append(_mot_row(item.frame - train_frames, item))

        gt_directory = output / "val_gt" / sequence.name / "gt"
        gt_directory.mkdir(parents=True, exist_ok=True)
        (gt_directory / "gt.txt").write_text("\n".join(val_mot_rows) + "\n", encoding="utf-8")
        (output / "val_gt" / sequence.name / "seqinfo.ini").write_text(
            "\n".join(
                [
                    "[Sequence]",
                    f"name={sequence.name}",
                    "imDir=img1",
                    f"frameRate={frame_rate}",
                    f"seqLength={total_frames - train_frames}",
                    f"imWidth={width}",
                    f"imHeight={height}",
                    f"imExt={image_extension}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        sequence_manifests.append(
            SequenceManifest(
                name=sequence.name,
                total_frames=total_frames,
                train_frames=train_frames,
                val_frames=total_frames - train_frames,
                included_annotations=included,
            )
        )

    _write_json(output / "annotations" / "train.json", train)
    _write_json(output / "annotations" / "val.json", val)
    (output / "val_gt" / "seqmap.txt").write_text(
        "name\n" + "\n".join(item.name for item in sequence_manifests) + "\n",
        encoding="utf-8",
    )
    manifest = Manifest(
        source=str(source),
        train_ratio=train_ratio,
        categories=_categories(),
        sequences=sequence_manifests,
        total_frames=sum(item.total_frames for item in sequence_manifests),
        total_included_annotations=sum(item.included_annotations for item in sequence_manifests),
        excluded_rows=excluded_rows,
    )
    _write_json(output / "manifest.json", manifest.to_dict())
    return manifest


def main() -> None:
    """数据准备命令行入口。
    输入：--source/--output/--train-ratio；输出：None，在标准输出打印清单 JSON。
    """
    parser = argparse.ArgumentParser(description="Prepare FastTracker-Benchmark for YOLOX")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()
    manifest = prepare_dataset(args.source, args.output, args.train_ratio)
    print(json.dumps(manifest.to_dict(), indent=2))


if __name__ == "__main__":
    main()

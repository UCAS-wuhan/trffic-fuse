import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    """流式计算一个文件的内容摘要。
    输入：path；输出：64 位十六进制 SHA-256 字符串；每次读取 1 MiB。
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ground_truth_sha256(gt_root):
    """按相对路径排序，联合哈希各序列 GT 文本内容。
    输入：gt_root（含 */gt/gt.txt）；输出：SHA-256 字符串；无 GT 时抛 ValueError。
    包含相对路径、零字节分隔符和文件内容；不包含图像、seqinfo.ini 或 seqmap。
    """
    gt_root = Path(gt_root)
    paths = sorted(gt_root.glob("*/gt/gt.txt"))
    if not paths:
        raise ValueError("no ground-truth files found in {}".format(gt_root))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(gt_root).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def normalize_mot_results(source, target):
    """校验、排序并把轨迹文本统一为 MOT 十列。
    输入：source 七列或十列结果路径、target 路径；输出：None，写规范化 CSV。
    按帧号/ID 排序，七列行补三个 -1；检查帧号、ID 和正宽高，异常抛 ValueError。
    """
    rows = []
    with Path(source).open(newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            if len(row) not in (7, 10):
                raise ValueError(
                    "{}:{}: expected 7 or 10 MOT fields, got {}".format(
                        source, line_number, len(row)
                    )
                )
            values = [float(value) for value in row]
            if len(values) == 7:
                values.extend([-1.0, -1.0, -1.0])
            if values[0] < 1 or values[1] < 0 or values[4] <= 0 or values[5] <= 0:
                raise ValueError("{}:{}: invalid MOT row".format(source, line_number))
            rows.append(values)
    rows.sort(key=lambda values: (values[0], values[1]))
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for values in rows:
            writer.writerow(["{:g}".format(value) for value in values])


def validate_sequence_coverage(gt_root, results_dir):
    """检查预测文件名与 GT 序列集合严格一致。
    输入：gt_root、results_dir；输出：排序后的序列名列表。
    缺失、多余序列或空 GT 集合抛 ValueError；不要求每帧都有预测目标。
    """
    gt_root = Path(gt_root)
    results_dir = Path(results_dir)
    expected = sorted(
        path.parent.parent.name for path in gt_root.glob("*/gt/gt.txt")
    )
    actual = sorted(path.stem for path in results_dir.glob("*.txt"))
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError("sequence coverage mismatch; missing={}, extra={}".format(missing, extra))
    if not expected:
        raise ValueError("no ground-truth sequences found in {}".format(gt_root))
    return expected


def make_run_manifest(checkpoint, split_manifest, gt_root, tracker, config):
    """生成一次评测的输入证据清单。
    输入：checkpoint、split_manifest、gt_root、tracker 名称、config 字典；
    输出：含绝对路径、模型/划分/GT 内容 SHA-256 与配置的 dict，不写盘。
    """
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(checkpoint),
        "split_manifest": str(Path(split_manifest).resolve()),
        "split_sha256": file_sha256(split_manifest),
        "gt_root": str(Path(gt_root).resolve()),
        "gt_sha256": ground_truth_sha256(gt_root),
        "tracker": tracker,
        "config": config,
    }


def validate_comparable_manifests(manifests):
    """核对各消融的模型、划分清单和 GT 内容摘要一致。
    输入：非空 manifest 字典列表；输出：None；不一致时抛 ValueError。
    本函数供显式调用，main 和批处理脚本未自动调用跨运行比较。
    """
    if not manifests:
        raise ValueError("at least one manifest is required")
    checkpoint = manifests[0]["checkpoint_sha256"]
    split = manifests[0]["split_sha256"]
    ground_truth = manifests[0]["gt_sha256"]
    for manifest in manifests[1:]:
        if manifest["checkpoint_sha256"] != checkpoint:
            raise ValueError("checkpoint hashes differ across ablations")
        if manifest["split_sha256"] != split:
            raise ValueError("split hashes differ across ablations")
        if manifest["gt_sha256"] != ground_truth:
            raise ValueError("ground-truth hashes differ across ablations")


def summarize_trackeval_result(result):
    """把 TrackEval 嵌套结果转为可读指标表。
    输入：按 sequence/person/metric 组织的结果字典；输出：list[dict]。
    HOTA 对不同 IoU 阈值取均值后乘 100；MOTA/IDF1 也乘 100，FP/FN/IDSW 为整数。
    COMBINED_SEQ 使用 TrackEval 的聚合结果，不是逐序列百分数算术平均。
    """
    rows = []
    sequence_names = sorted(name for name in result if name != "COMBINED_SEQ")
    if "COMBINED_SEQ" in result:
        sequence_names.append("COMBINED_SEQ")
    for sequence in sequence_names:
        metrics = result[sequence]["person"]
        clear = metrics["CLEAR"]
        rows.append(
            {
                "sequence": sequence,
                "HOTA": round(float(np.mean(metrics["HOTA"]["HOTA"])) * 100, 3),
                "MOTA": round(float(clear["MOTA"]) * 100, 3),
                "IDF1": round(float(metrics["Identity"]["IDF1"]) * 100, 3),
                "FP": int(clear["CLR_FP"]),
                "FN": int(clear["CLR_FN"]),
                "IDSW": int(clear["IDSW"]),
            }
        )
    return rows


def run_trackeval(gt_root, results_dir, output_dir, tracker_name):
    """规范化轨迹并调用仓库内置 TrackEval。
    输入：gt_root、results_dir、output_dir、tracker_name；输出：逐序列及总体指标列表。
    副作用：写 input/<tracker>/data、metrics/ 与 metrics.json；局部兼容旧 NumPy 别名。
    固定类 person、DO_PREPROC=False，对全部九类目标做类无关轨迹评测。
    """
    sequences = validate_sequence_coverage(gt_root, results_dir)
    output_dir = Path(output_dir)
    staged = output_dir / "input" / tracker_name / "data"
    for sequence in sequences:
        normalize_mot_results(
            Path(results_dir) / (sequence + ".txt"),
            staged / (sequence + ".txt"),
        )

    # The bundled TrackEval predates NumPy 1.24 aliases. Keep the compatibility
    # local to this adapter rather than changing its metric implementation.
    for name, value in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, value)
    sys.path.insert(0, str(PROJECT_ROOT / "TrackEval"))
    import trackeval

    metric_output = output_dir / "metrics"
    eval_config = {
        **trackeval.Evaluator.get_default_eval_config(),
        "PRINT_RESULTS": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "PLOT_CURVES": False,
        "OUTPUT_FOLDER": str(metric_output),
    }
    dataset_config = {
        **trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),
        "GT_FOLDER": str(Path(gt_root).resolve()),
        "TRACKERS_FOLDER": str((output_dir / "input").resolve()),
        "OUTPUT_FOLDER": str(metric_output.resolve()),
        "TRACKERS_TO_EVAL": [tracker_name],
        "CLASSES_TO_EVAL": ["person"],
        "BENCHMARK": "FastTrack",
        "SPLIT_TO_EVAL": "val",
        "DO_PREPROC": False,
        "SKIP_SPLIT_FOL": True,
        "SEQMAP_FILE": str((Path(gt_root) / "seqmap.txt").resolve()),
    }
    metrics_config = {"THRESHOLD": 0.5}
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    metrics = [
        trackeval.metrics.HOTA(metrics_config),
        trackeval.metrics.CLEAR(metrics_config),
        trackeval.metrics.Identity(metrics_config),
    ]
    raw, messages = evaluator.evaluate([dataset], metrics)
    if messages[dataset.get_name()][tracker_name] != "Success":
        raise RuntimeError(messages[dataset.get_name()][tracker_name])
    result = raw[dataset.get_name()][tracker_name]
    summary = summarize_trackeval_result(result)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def make_parser():
    """构造统一评测命令行接口。
    输入：无；输出：ArgumentParser，要求 GT/轨迹/输出/模型/划分及跟踪器名称。
    """
    parser = argparse.ArgumentParser("Evaluate FastTrack MOT results with TrackEval")
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tracker-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--config", type=Path)
    return parser


def main():
    """写输入证据清单并执行统一 TrackEval。
    输入：命令行参数；输出：None，保存 run_manifest.json、metrics.json 和详细指标。
    """
    args = make_parser().parse_args()
    config = json.loads(args.config.read_text()) if args.config else {}
    output = Path(args.output)
    manifest = make_run_manifest(
        args.checkpoint, args.split_manifest, args.gt_root, args.tracker_name, config
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    run_trackeval(args.gt_root, args.results, output, args.tracker_name)


if __name__ == "__main__":
    main()

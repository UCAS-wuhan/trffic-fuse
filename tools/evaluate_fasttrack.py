import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ground_truth_sha256(gt_root):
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

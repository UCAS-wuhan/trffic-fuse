"""Run with PYTHONPATH=src python -m trafficfuse.tracking."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from .data import read_sequence
from .long_gap import LongGapTracker
from .pipeline import evaluate, load_checkpoint, preview, train
from .runtime import StreamingTracker
from .synthetic import sequence


def main():
    parser = argparse.ArgumentParser(
        description="Recurrent radar–vision tracking research baseline"
    )
    parser.add_argument("command", choices=["train", "infer", "evaluate"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="outputs/recurrent-tracker-smoke/full.pt")
    parser.add_argument("--output", default="outputs/recurrent-tracker-eval")
    parser.add_argument("--manifest")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--wait", type=int, default=120)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--births", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--max-seconds", type=int, default=180)
    parser.add_argument("--resume")
    parser.add_argument("--no-relations", action="store_true")
    parser.add_argument("--no-relation-checkpoint")
    parser.add_argument("--mode", choices=["network", "long-gap"], default="network")
    parser.add_argument("--retention-seconds", type=float, default=180.0)
    parser.add_argument("--birth-positive-weight", type=float, default=8.0)
    args = parser.parse_args()
    if args.config:
        config = yaml.safe_load(Path(args.config).read_text())
        for key, value in config.items():
            if not hasattr(args, key):
                raise ValueError(f"unknown config key {key}")
            # Explicit CLI values take precedence over ordinary YAML defaults.
            import sys

            if "--" + key.replace("_", "-") not in sys.argv:
                setattr(args, key, value)
    torch.set_num_threads(2)
    if args.command == "train":
        result = train(
            args.checkpoint,
            epochs=args.epochs,
            wait=args.wait,
            dim=args.dim,
            device=args.device,
            chunk=args.chunk,
            resume=args.resume,
            relations=not args.no_relations,
            manifest=args.manifest,
            max_seconds=args.max_seconds,
            slots=args.slots,
            births=args.births,
            birth_positive_weight=args.birth_positive_weight,
        )
    else:
        model, _ = load_checkpoint(args.checkpoint, args.device)
        if args.command == "evaluate":
            ablation = (
                load_checkpoint(args.no_relation_checkpoint, args.device)[0]
                if args.no_relation_checkpoint
                else None
            )
            result = evaluate(
                model,
                args.wait,
                args.output,
                ablation,
                args.manifest,
                args.mode,
                args.retention_seconds,
            )
        else:
            tracker = (
                LongGapTracker(model, retention_seconds=args.retention_seconds)
                if args.mode == "long-gap"
                else StreamingTracker(model)
            )
            source = (
                read_sequence(args.manifest, args.device)
                if args.manifest
                else sequence(args.wait, device=args.device)
            )
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            count = 0
            with (output / "tracks.jsonl").open("w") as stream:
                for frame, _ in source:
                    records = tracker.step(frame)
                    stream.write(
                        json.dumps(
                            dict(
                                timestamp=frame["timestamp"],
                                sequence_id=frame["sequence_id"],
                                tracks=records,
                            )
                        )
                        + "\n"
                    )
                    if count == 10:
                        preview(frame, records, output / "preview.png")
                    count += 1
            if args.mode == "long-gap":
                (output / "retention-events.json").write_text(
                    json.dumps(list(tracker.events), indent=2)
                )
            result = dict(frames=count, output=str(output), mode=args.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

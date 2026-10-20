"""Fixed-state memory probe; observations only, no history retained by the tracker."""

import argparse
import json
import os
from pathlib import Path

import torch

from trafficfuse.tracking.model import FusionTracker
from trafficfuse.tracking.pipeline import load_checkpoint
from trafficfuse.tracking.runtime import StreamingTracker
from trafficfuse.tracking.synthetic import sequence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = load_checkpoint(args.checkpoint, "cuda:0")
    tracker = StreamingTracker(model)
    initial = sequence(wait=12, device="cuda:0")
    for frame, _ in initial[:10]:
        tracker.step(frame)
    frame = initial[10][0]
    del initial
    samples = []
    for i in range(600):
        frame["timestamp"] = float(10 + i)
        tracker.step(frame)
        if i % 100 == 99:
            torch.cuda.synchronize()
            rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            samples.append(
                dict(
                    step=i + 1,
                    cuda_allocated=torch.cuda.memory_allocated(),
                    rss=rss,
                    state_numel=sum(
                        getattr(tracker.state, f).numel()
                        for f in ("memory", "position", "velocity", "existence", "valid", "age")
                    ),
                )
            )
    del model, tracker
    default = FusionTracker().cuda()
    with torch.no_grad():
        output = default(frame, default.initial_state(1))
    report = dict(
        samples=samples, default_D256_finite=bool(torch.isfinite(output["position"]).all())
    )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()

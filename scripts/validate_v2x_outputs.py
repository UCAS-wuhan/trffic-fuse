#!/usr/bin/env python3
"""Validate a paired V2X-Radar-I detection and fusion run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficfuse.v2x.validation import validate_v2x_outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detection_dir", type=Path)
    parser.add_argument("fusion_dir", type=Path)
    parser.add_argument("--expected-frames", type=int, required=True)
    args = parser.parse_args()
    result = validate_v2x_outputs(
        args.detection_dir,
        args.fusion_dir,
        expected_frames=args.expected_frames,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

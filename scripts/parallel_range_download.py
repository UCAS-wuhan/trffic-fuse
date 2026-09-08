#!/usr/bin/env python3
"""Resumable parallel HTTP Range downloader for large public files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


def build_ranges(total_size: int, chunk_size: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + chunk_size, total_size) - 1)
        for start in range(0, total_size, chunk_size)
    ]


def valid_content_range(value: str | None, start: int, end: int, total: int) -> bool:
    return value == f"bytes {start}-{end}/{total}"


def part_path(parts_dir: Path, index: int) -> Path:
    return parts_dir / f"{index:06d}.part"


def download_part(
    url: str,
    path: Path,
    start: int,
    end: int,
    total_size: int,
    timeout: int,
) -> None:
    expected = end - start + 1
    attempt = 0
    while True:
        existing = path.stat().st_size if path.exists() else 0
        if existing == expected:
            return
        if existing > expected:
            raise RuntimeError(f"oversized part {path}: {existing} > {expected}")

        request_start = start + existing
        request = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={request_start}-{end}",
                "User-Agent": "TrafficFuse/1.0 parallel-range-downloader",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", response.getcode())
                content_range = response.headers.get("Content-Range")
                if status != 206 or not valid_content_range(
                    content_range, request_start, end, total_size
                ):
                    raise RuntimeError(
                        f"server ignored range {request_start}-{end}: "
                        f"status={status}, content-range={content_range!r}"
                    )
                with path.open("ab") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            attempt = 0
        except Exception as error:
            attempt += 1
            delay = min(30, 2 ** min(attempt, 5))
            print(
                f"retrying {path.name} at byte {request_start} in {delay}s: {error}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


def write_status(path: Path | None, downloaded: int, total: int) -> None:
    if path is None:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "status": "downloading",
                "downloaded_bytes": downloaded,
                "expected_bytes": total,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    os.replace(temporary, path)


def downloaded_bytes(parts_dir: Path, range_count: int) -> int:
    return sum(
        path.stat().st_size
        for index in range(range_count)
        if (path := part_path(parts_dir, index)).exists()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("total_size", type=int)
    parser.add_argument("--chunk-size", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--status", type=Path)
    args = parser.parse_args()

    ranges = build_ranges(args.total_size, args.chunk_size)
    parts_dir = Path(str(args.output) + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                download_part,
                args.url,
                part_path(parts_dir, index),
                start,
                end,
                args.total_size,
                args.timeout,
            )
            for index, (start, end) in enumerate(ranges)
        }
        while pending:
            done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            current = downloaded_bytes(parts_dir, len(ranges))
            write_status(args.status, current, args.total_size)
            print(
                f"downloaded {current}/{args.total_size} "
                f"({current / args.total_size:.2%})",
                flush=True,
            )

    with args.output.open("wb") as output:
        for index in range(len(ranges)):
            with part_path(parts_dir, index).open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)

    if args.output.stat().st_size != args.total_size:
        raise RuntimeError("assembled file size does not match expected size")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

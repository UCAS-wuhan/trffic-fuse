from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_container_runner_exposes_gpu_project_and_read_only_inputs() -> None:
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "fasttracker_container.sh"),
            "--dry-run",
            "python",
            "-c",
            "print('ok')",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    invocation = json.loads(result.stdout)
    assert invocation[0:3] == ["docker", "run", "--rm"]
    assert "-i" in invocation
    assert "--gpus" in invocation
    assert "all" in invocation
    assert f"{ROOT.parent}:/workspace/TrafficFuse" in invocation
    assert "/data/datasets/FastTracker-Benchmark:/datasets/FastTracker-Benchmark:ro" in invocation
    assert "/data/docker/artifacts/torch/torch-2.11.0-cu130-py310:/torch-wheels:ro" in invocation
    assert invocation[-3:] == ["python", "-c", "print('ok')"]


def test_generated_artifacts_are_ignored() -> None:
    generated = [
        ".container-home/cache/runtime",
        ".venv/bin/python",
        "data/fasttrack/manifest.json",
        "data/pretrained/yolox_s.pth",
        "YOLOX_outputs/fasttrack/best_ckpt.pth.tar",
        "outputs/fasttrack/metrics.json",
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=ROOT,
        input="\n".join(generated) + "\n",
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == generated


def test_project_python_uses_local_prefix_and_gpu_torch() -> None:
    code = """
import json, pathlib, sklearn, sys, torch, yolox._C
print(json.dumps({
    'executable': sys.executable,
    'prefix': sys.prefix,
    'torch': torch.__version__,
    'cuda': torch.cuda.is_available(),
    'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'extension': pathlib.Path(yolox._C.__file__).suffix == '.so',
    'sklearn': sklearn.__version__,
}))
"""
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "fasttracker_container.sh"),
            ".venv/bin/python",
            "-c",
            code,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    environment = json.loads(result.stdout)
    assert environment["executable"] == "/workspace/TrafficFuse/FastTracker/.venv/bin/python"
    assert environment["prefix"] == "/workspace/TrafficFuse/FastTracker/.venv"
    assert environment["torch"] == "2.11.0+cu130"
    assert environment["cuda"] is True
    assert environment["device"] == "NVIDIA GeForce RTX 5090"
    assert environment["extension"] is True
    assert environment["sklearn"] == "1.5.2"

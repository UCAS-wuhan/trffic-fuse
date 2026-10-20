"""Read-only reproducibility check, never installs or downloads packages."""

import json
import platform
from importlib.metadata import version

import torch


def main():
    report = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            name: version(name)
            for name in (
                "torch",
                "numpy",
                "scipy",
                "Pillow",
                "PyYAML",
                "pandas",
                "pyarrow",
                "pytest",
            )
        },
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
    )
    if torch.cuda.is_available():
        report["gpus"] = [
            dict(
                index=i,
                name=torch.cuda.get_device_name(i),
                free_bytes=torch.cuda.mem_get_info(i)[0],
            )
            for i in range(torch.cuda.device_count())
        ]
        x = torch.ones(2, device="cuda:0", requires_grad=True)
        x.square().sum().backward()
        torch.cuda.synchronize()
        report["cuda_backward_ok"] = bool(torch.equal(x.grad, torch.full_like(x, 2)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

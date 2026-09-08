import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "parallel_range_download.py"


def load_module():
    assert SCRIPT.exists(), "parallel range downloader must exist"
    spec = importlib.util.spec_from_file_location("parallel_range_download", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_ranges_covers_file_without_overlap():
    module = load_module()

    assert module.build_ranges(total_size=10, chunk_size=4) == [
        (0, 3),
        (4, 7),
        (8, 9),
    ]


def test_content_range_matches_requested_interval():
    module = load_module()

    assert module.valid_content_range("bytes 4-7/10", 4, 7, 10)
    assert not module.valid_content_range("bytes 0-9/10", 4, 7, 10)

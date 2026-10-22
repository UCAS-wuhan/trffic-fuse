from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_report_records_reproducibility_evidence() -> None:
    report = (ROOT / "docs" / "reproduction-report.md").read_text()

    required_evidence = [
        "AP50:95",
        "68.704",
        "67.354",
        "67.415",
        "67.338",
        "bc0c60b6067d661d81d111c54082f7ad82820f85fb66fadad22d55837184dbd3",
        "74ad706406ec2e2ba78d08b98a73012378207a89493b76413da1924d1e238c48",
        "0903555170d6e0464c655c70e4835e5f080a0e763b1c10ed0634f810e1f19573",
        "10.10 ms",
    ]
    for evidence in required_evidence:
        assert evidence in report


def test_report_distinguishes_local_results_from_paper_results() -> None:
    report = (ROOT / "docs" / "reproduction-report.md").read_text()

    assert "不应与论文表格直接比较" in report
    assert "ByteTrack 基线在本协议下优于三个 FastTracker 变体" in report

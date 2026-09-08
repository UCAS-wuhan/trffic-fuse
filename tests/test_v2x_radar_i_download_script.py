from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "download_v2x_radar_i.sh"


def test_download_script_has_integrity_and_safe_extraction_guards():
    text = SCRIPT.read_text()

    assert 'EXPECTED_SIZE="27104025676"' in text
    assert (
        'EXPECTED_SHA256="7629c36f072b749ef318a08f1d02d0d728f99762e91ef4e4da894fd056f32f53"' in text
    )
    assert "wget" in text and "--continue" in text
    assert "hf_hub_download" in text
    assert "V2X_RADAR_USE_HF_XET" in text
    assert "parallel_range_download.py" in text
    assert "V2X_RADAR_USE_PARALLEL_RANGE" in text
    assert 'python3 "${PROJECT_ROOT}/scripts/parallel_range_download.py"' in text
    assert 'tar -tzf "${ARCHIVE}"' in text
    assert "path traversal" in text
    assert '"status":"complete"' in text

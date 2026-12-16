import subprocess
import sys
from pathlib import Path


def test_model_info_script_reports_expected_size():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/model_info.py",
            "--config",
            "configs/nova-0.8b.json",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "801,443,328 parameters" in result.stdout

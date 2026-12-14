"""Run the standalone lesson in an isolated interpreter, as a learner would."""

import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "lessons/e02/minimind"


def test_offline_rmsnorm_lesson():
    subprocess.run([sys.executable, "-S", "-m", "unittest", "-v", "test_lab"], cwd=LAB, check=True)


def test_minimind_guide_and_checked_in_figures(tmp_path):
    subprocess.run(
        [sys.executable, "-S", "analyze.py", "--out", str(tmp_path)], cwd=LAB, check=True
    )
    assert (tmp_path / "RMSNorm-Lab.html").is_file()
    exported = {p.name: p.read_bytes() for p in tmp_path.glob("*.svg")}
    assert len(exported) == 5
    assert exported == {p.name: p.read_bytes() for p in (LAB / "figures").glob("*.svg")}

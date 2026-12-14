"""Exercise the standalone RunPod case without installing provider dependencies."""

import json
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "lessons/l13/runpod"


def test_standalone_lesson():
    subprocess.run([sys.executable, "-S", "-m", "unittest", "-v", "test_lab"], cwd=LAB, check=True)


def test_interactive_case(tmp_path):
    page = tmp_path / "lesson.html"
    subprocess.run(
        [sys.executable, "-S", str(LAB / "replay.py"), "--html", str(page)],
        cwd=tmp_path,
        check=True,
    )
    html = page.read_text(encoding="utf-8")
    match = re.search(r'<script id="evidence" type="application/json">(.*?)</script>', html)
    assert match and "__REPORT__" not in html
    report = json.loads(match[1])
    assert report["record"] == json.loads((LAB / "incident.json").read_bytes())
    assert report["scores"]["fixed"] == {"unsafe_allows": 0, "false_refusals": 0}
    assert "实验跑完了" in html and "The work finished" in html
    assert "default-src 'none'" in html

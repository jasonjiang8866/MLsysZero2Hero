"""Run the standalone lesson in an isolated interpreter, as a learner would."""

import csv
import json
import shutil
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


def test_graph_replay_lesson(tmp_path):
    lab = LAB / "graph_replay"
    subprocess.run(
        [sys.executable, "-S", "-m", "unittest", "-v", "test_lab", "test_exercises"],
        cwd=lab,
        check=True,
    )
    subprocess.run([sys.executable, "-S", "build.py", "--out", str(tmp_path)], cwd=lab, check=True)
    html = (tmp_path / "E02-CUDA-Graph-Lab.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="evidence">')[1].split("</script>")[0]
    report = json.loads(payload)
    assert report["run_id"] == "49439121855"
    assert not report["raw_archive_checked"]
    assert len(report["inventory"]) == 20
    assert "traceEvents" not in html
    assert "__EVIDENCE_JSON__" not in html
    with (tmp_path / "pairs.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 300
    for i, pair in enumerate(pairs):
        assert int(pair["pair_index"]) == i % 30
        assert pair["order"] == ("AB" if i % 2 == 0 else "BA")
        wall = report["results"][pair["S"]][pair["workload"]][pair["mode"]]["wall"]
        assert float(pair["native_minus_triton_us"]) == wall["deltas_us"][i % 30]
    with (tmp_path / "trace_inventory.csv").open(newline="") as stream:
        assert [r["sha256"] for r in csv.DictReader(stream)] == [
            row["sha256"] for row in report["inventory"]
        ]
    compact = json.loads((tmp_path / "results.json").read_text())
    assert compact["results"]["128"]["prefill"]["graph"]["kernels_removed_per_unit"] == 112
    if node := shutil.which("node"):
        subprocess.run(
            [node, "test_controls.cjs", str(tmp_path / "E02-CUDA-Graph-Lab.html")],
            cwd=lab,
            check=True,
        )

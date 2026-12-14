import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def report():
    subprocess.run([sys.executable, "train.py"], cwd=ROOT, check=True, capture_output=True)
    return json.loads((ROOT / "demo" / "report.json").read_text())


def test_model_tells_faults_apart_on_pumps_it_never_saw(report):
    assert report["model_accuracy_unseen_pumps"] >= 0.9


def test_plain_cutoff_calls_air_locks_and_chokes_dry_runs(report):
    alarms = report["cutoff_false_dry_run_alarms_by_true_class"]
    assert alarms["air_lock"] >= 100      # nearly every air lock looks like a dry run
    assert alarms["capacitor"] == 0       # and a dying capacitor never trips it


def test_header_matches_python_model(report):
    exe = ROOT / "firmware" / "check_header"
    subprocess.run(["gcc", "-O2", "-o", str(exe), str(ROOT / "firmware" / "check_header.c")], check=True)
    rows, wrong = map(int, subprocess.run([str(exe), str(ROOT / "firmware" / "test_vectors.csv")],
                                          capture_output=True, text=True, check=True).stdout.split())
    assert rows == 40
    assert wrong == 0

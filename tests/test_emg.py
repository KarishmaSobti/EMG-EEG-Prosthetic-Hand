"""Runs the whole EMG pipeline on artificial recordings."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEVEL = {0: (150, 400), 1: (6000, 1200), 2: (250, 9000), 3: (700, 2500)}


def recording(path, plan, rng):
    y = np.repeat([c for c, _ in plan], [n for _, n in plan])
    amp = np.array([LEVEL[c] for c in y], float)
    x = 32768 + amp * rng.standard_normal(amp.shape)
    rows = np.column_stack([np.arange(len(y)) % 16, np.zeros(len(y)), x])
    np.savetxt(path, rows, header="OpenSignals\nartificial\nEndOfHeader", fmt="%.1f")
    return y


def test_train_and_playback(tmp_path):
    rng = np.random.default_rng(0)
    data, labels = tmp_path / "data", tmp_path / "labels"
    data.mkdir(); labels.mkdir()
    plan = [(0, 3000), (1, 2500), (0, 2000), (2, 2500), (0, 2000)]
    for name in ("REC-1", "REC-2", "REC-3"):
        np.save(labels / f"{name}_labels.npy", recording(data / f"{name}.txt", plan, rng))
    recording(data / "NOISE.txt", [(3, 30000)], rng)
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    run("emg/train.py", "--data", data, "--labels", labels, "--model", tmp_path / "m.pkl", "--out", tmp_path / "r.json")
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["accuracy_held_out_live_path"] > 0.9 and not r["auto_labelled_recordings"]
    out = run("emg/playback.py", data / "REC-1.txt", "--model", tmp_path / "m.pkl", "--speed", 0)
    assert [line.split("->")[1].split()[0] for line in out.splitlines()] == ["I", "R", "T", "R"]

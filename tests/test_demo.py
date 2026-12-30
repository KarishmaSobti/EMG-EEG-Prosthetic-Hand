"""The website's JavaScript must give the same features and answers as the Python."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import build_demo_model as demo

JS = """
const P = require('./docs/pipeline.js'), M = require('./docs/model.js');
const rows = require('fs').readFileSync(0, 'utf8').trim().split('\\n').map(JSON.parse);
console.log(JSON.stringify(rows.map(r => {
  const f = r.kind === 'emg' ? P.emgFeatures(M.filters, r.x[0], r.x[1]) : P.eegFeatures(M.filters, r.x.map(c => Float64Array.from(c)));
  return { f, p: P.lda(M[r.kind], f) };
})));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_javascript_matches_python():
    rows = demo.signals(3, 10)
    out = subprocess.run(["node", "-e", JS], input="\n".join(map(json.dumps, rows)), cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    train = demo.signals(1)
    models = {k: demo.fit(train, k) for k in ("emg", "eeg")}
    for row, got in zip(rows, json.loads(out)):
        want = demo.features(row)
        np.testing.assert_allclose(got["f"], want, rtol=1e-3, atol=1e-6)  # narrow filters amplify rounding
        np.testing.assert_allclose(got["p"], models[row["kind"]].predict_proba([want])[0], atol=1e-3)

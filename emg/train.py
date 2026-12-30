"""Train the EMG gesture classifier and score it honestly.

    python emg/train.py --data DATASETS --labels LABELS/.NPY

Every *.txt in --data is a gesture recording, except NOISE.txt, which holds
random movements (class OTHER). Labels are per-sample .npy files called
<recording>_labels.npy.

Scores printed and saved to results/emg_results.json:
  shuffled   5-fold CV over shuffled windows. Windows overlap by 83 %, so nearly
             identical windows land in train and test: this number is optimistic.
  held-out   leave-one-recording-out. The recording being scored was never seen.
  held-out, live path   the same, but the test windows go through the causal
             filter used on the real hand. This is the number to quote.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import emg_core as core

THRESH_BICEP, THRESH_WRIST = 2500, 3000   # only for the auto-label fallback
MIN_PURITY = 0.80                         # share of a window that must agree on its label
NOISE_TAIL_S = 15                         # end of NOISE.txt is not used
NOISE_BLOCKS = 5                          # contiguous blocks, so OTHER can be held out too


def auto_label(f1, f2):
    """Fallback: threshold the RMS envelope when no manual labels exist."""
    k = np.ones(core.WINDOW) / core.WINDOW
    e1 = np.sqrt(np.convolve(f1 ** 2, k, "valid"))
    e2 = np.sqrt(np.convolve(f2 ** 2, k, "valid"))
    y = np.zeros(len(e1), int)
    y[(e1 > THRESH_BICEP) & (e1 > e2)] = 1
    y[(e2 > THRESH_WRIST) & (e2 > e1)] = 2
    return y


def windows(raw1, raw2, labels):
    """Yield (offline features, live-path features, label) for each usable window."""
    f1, f2 = core.filter_offline(raw1), core.filter_offline(raw2)
    if labels is None:
        labels = auto_label(f1, f2)
    for i in range(0, min(len(f1), len(labels)) - core.WINDOW, core.STEP):
        s = slice(i, i + core.WINDOW)
        counts = np.bincount(labels[s].astype(int), minlength=4)
        if counts.max() / core.WINDOW < MIN_PURITY:
            continue
        yield (core.extract_features(f1[s], f2[s]),
               core.extract_features(core.filter_live(raw1[s]), core.filter_live(raw2[s])),
               int(counts.argmax()))


def build(data_dir, label_dir):
    X, X_live, y, groups, auto = [], [], [], [], []

    def add(name, raw1, raw2, labels):
        n = 0
        for a, b, c in windows(raw1, raw2, labels):
            X.append(a); X_live.append(b); y.append(c); groups.append(name); n += 1
        print(f"  {name:24s} {n:5d} windows")

    for path in sorted(Path(data_dir).glob("*.txt")):
        r1, r2 = core.load_opensignals(path)
        if path.stem == "NOISE":
            end = len(r1) - NOISE_TAIL_S * core.FS
            for k, idx in enumerate(np.array_split(np.arange(end), NOISE_BLOCKS)):
                add(f"NOISE block {k + 1}", r1[idx], r2[idx], np.full(len(idx), 3))
            continue
        label_file = Path(label_dir) / f"{path.stem}_labels.npy"
        labels = np.load(label_file) if label_file.exists() else None
        if labels is None:
            auto.append(path.stem)
        add(path.stem, r1, r2, labels)
    if not y:
        sys.exit(f"No recordings found in {data_dir}")
    if auto:
        print(f"  WARNING: no manual labels for {auto}; threshold labels were used instead")
    return np.array(X), np.array(X_live), np.array(y), np.array(groups), auto


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="DATASETS")
    p.add_argument("--labels", default="LABELS/.NPY")
    p.add_argument("--model", default="emg_model.pkl")
    p.add_argument("--out", default="results/emg_results.json")
    a = p.parse_args()

    print("Loading recordings")
    X, X_live, y, groups, auto = build(a.data, a.labels)
    model = Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())])

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    shuffled = cross_val_score(model, X, y, cv=cv).mean()

    pred, pred_live = np.empty_like(y), np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        pred[te], pred_live[te] = m.predict(X[te]), m.predict(X_live[te])

    to_cmd = np.vectorize(core.COMMANDS.get)
    names, ids = list(core.CLASSES.values()), list(core.CLASSES)
    out = {
        "windows": int(len(y)),
        "recordings": sorted(set(groups.tolist())),
        "auto_labelled_recordings": auto,
        "accuracy_shuffled_cv_optimistic": float(shuffled),
        "accuracy_held_out": float(accuracy_score(y, pred)),
        "accuracy_held_out_live_path": float(accuracy_score(y, pred_live)),
        "command_accuracy_held_out_live_path": float(accuracy_score(to_cmd(y), to_cmd(pred_live))),
        "class_order": names,
        "confusion_held_out_live_path": confusion_matrix(y, pred_live, labels=ids).tolist(),
    }
    print(f"\nshuffled windows (optimistic) : {shuffled:.1%}")
    print(f"held-out recordings           : {out['accuracy_held_out']:.1%}")
    print(f"held-out, live signal path    : {out['accuracy_held_out_live_path']:.1%}")
    print(f"  ... correct motor command   : {out['command_accuracy_held_out_live_path']:.1%}")
    print("\nHeld-out, live path:")
    print(classification_report(y, pred_live, labels=ids, target_names=names, zero_division=0))

    model.fit(X, y)
    with open(a.model, "wb") as f:
        pickle.dump({"pipeline": model, "window_size": core.WINDOW, "fs": core.FS,
                     "classes": core.CLASSES, "commands": core.COMMANDS}, f)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"Saved {a.model} and {a.out}")


if __name__ == "__main__":
    main()

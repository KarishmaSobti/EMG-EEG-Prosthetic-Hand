"""
Evaluates eeg_model.pkl on a labeled TEST file (never used in training).

Slides the same fixed window across the WHOLE file (this is what real-time
deployment will actually do), classifies every window using the confidence-
reject rule (falls back to 'rest' when the model isn't confident), then
compares against the hand-made labels to build a full confusion
matrix across all 4 classes.

Usage:
    python test_model.py <test_file_name_without_extension>

Expects <test_file_name>.eeg/.vhdr/.vmrk in ../data/raw/ and
<test_file_name>-annotations.csv in ../annotations/ (ANNOTATIONS_DIR below).
"""
import os
import sys
import time
import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from bv_loader import load_brainvision
import features_eeg as fx

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
ANNOTATIONS_DIR = os.path.join(os.path.dirname(__file__), '..', 'annotations')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'eeg_model.pkl')
EPOCH = datetime.datetime(1970, 1, 1)

# how test-file CSV description strings map to model class names
DESC_TO_CLASS = {
    'single blink': 'single',
    'single-eye':   'single',
    'double blink': 'double',
    'double-eye':   'double',
    'jaw clench':   'jaw',
    'jaw':          'jaw',
    'rest':         'rest',
    'noise':        'rest',
}

SCAN_STEP_SEC = 0.2  # how far the window slides each step during evaluation
                      # (finer than training extraction -- this mimics
                      # continuous real-time scanning)


def ground_truth_label(t_sec, df, tolerance=0.1):
    """What's the true class at time t? Falls back to 'rest' if uncovered."""
    for _, row in df.iterrows():
        if row['onset_sec'] - tolerance <= t_sec <= row['onset_sec'] + row['duration'] + tolerance:
            return DESC_TO_CLASS.get(row['description'].strip().lower(), 'rest')
    return 'rest'


def evaluate(test_fname):
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle['pipeline']
    threshold = bundle.get('confidence_threshold', fx.CONFIDENCE_THRESHOLD)
    print(f"Loaded model: {bundle['model_name']}  (trained CV acc: {bundle['cv_accuracy']*100:.1f}%, "
          f"confidence threshold: {threshold})")

    rec = load_brainvision(os.path.join(DATA_DIR, test_fname))
    data, fs, ch_names = rec['data'], rec['fs'], rec['ch_names']

    csv_path = os.path.join(ANNOTATIONS_DIR, f'{test_fname}-annotations.csv')
    df = pd.read_csv(csv_path)
    df['onset_sec'] = (pd.to_datetime(df['onset']) - EPOCH).dt.total_seconds()

    step = int(SCAN_STEP_SEC * fs)
    n_samples = data.shape[1]

    y_true, feats_list, centers = [], [], []
    pos = 0
    while pos + fx.WIN_SAMPLES <= n_samples:
        window = data[:, pos:pos + fx.WIN_SAMPLES]
        feats_list.append(fx.extract_features(window, ch_names))
        center_sec = (pos + fx.WIN_SAMPLES / 2) / fs
        centers.append(center_sec)
        y_true.append(ground_truth_label(center_sec, df))
        pos += step

    X = np.array(feats_list)
    t0 = time.perf_counter()
    y_pred = fx.predict_with_reject(pipeline, X, threshold=threshold)
    proba_all = pipeline.predict_proba(X)
    clf_classes = np.array(pipeline.named_steps['clf'].classes_)
    elapsed = time.perf_counter() - t0
    n_windows = len(X)

    acc = accuracy_score(y_true, y_pred)
    labels_sorted = fx.CLASSES
    print(f'\n{n_windows} windows scanned '
          f'({elapsed/n_windows*1000:.3f} ms/window for classification, features already extracted)')
    print(f'\n=== WINDOW-LEVEL accuracy: {acc*100:.1f}% ===')
    print('(every sliding window is scored on its own, including off-centre ones)')
    print(f'\nConfusion matrix (rows=true, cols=predicted), labels={labels_sorted}:')
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    print(cm)
    print()
    print(classification_report(y_true, y_pred, labels=labels_sorted, zero_division=0))

    # ---- EVENT-LEVEL scoring: majority vote across each event's overlapping windows ----
    # Uses the labelled start and end of each event, including windows after it, so
    # this is an offline score. Live accuracy has to be measured separately.
    centers = np.array(centers)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    event_true, event_pred = [], []
    for _, row in df.iterrows():
        mask = (centers >= row['onset_sec'] - 0.1) & (centers <= row['onset_sec'] + row['duration'] + 0.1)
        if not mask.any():
            continue
        true_cls = DESC_TO_CLASS.get(row['description'].strip().lower(), 'rest')
        preds_here = y_pred_arr[mask]
        vals, counts = np.unique(preds_here, return_counts=True)
        majority = vals[np.argmax(counts)]
        event_true.append(true_cls)
        event_pred.append(majority)

    if event_true:
        event_acc = accuracy_score(event_true, event_pred)
        print(f'=== EVENT-LEVEL accuracy (HARD majority vote per labeled event): {event_acc*100:.1f}% ===')
        print(f'({len(event_true)} real labeled events)')
        print(f'\nConfusion matrix (rows=true, cols=predicted), labels={labels_sorted}:')
        print(confusion_matrix(event_true, event_pred, labels=labels_sorted))
        print()
        print(classification_report(event_true, event_pred, labels=labels_sorted, zero_division=0))

    # ---- SOFT-vote comparison: average predicted probabilities across an event's
    # windows, then pick the argmax -- uses more information than a hard vote,
    # so a couple of confidently-wrong windows can be outweighed by several
    # moderately-confident correct ones, rather than each window only getting
    # an equal, all-or-nothing vote.
    event_true_soft, event_pred_soft = [], []
    for _, row in df.iterrows():
        mask = (centers >= row['onset_sec'] - 0.1) & (centers <= row['onset_sec'] + row['duration'] + 0.1)
        if not mask.any():
            continue
        true_cls = DESC_TO_CLASS.get(row['description'].strip().lower(), 'rest')
        avg_proba = proba_all[mask].mean(axis=0)
        soft_pred = clf_classes[np.argmax(avg_proba)]
        event_true_soft.append(true_cls)
        event_pred_soft.append(soft_pred)

    if event_true_soft:
        soft_acc = accuracy_score(event_true_soft, event_pred_soft)
        print(f'=== EVENT-LEVEL accuracy (SOFT probability-averaged vote): {soft_acc*100:.1f}% ===')
        print(f'\nConfusion matrix (rows=true, cols=predicted), labels={labels_sorted}:')
        print(confusion_matrix(event_true_soft, event_pred_soft, labels=labels_sorted))
        print()
        print(classification_report(event_true_soft, event_pred_soft, labels=labels_sorted, zero_division=0))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python test_model.py <test_file_name_without_extension>')
        sys.exit(1)
    evaluate(sys.argv[1])

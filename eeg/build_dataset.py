"""Build the EEG training set from the raw recordings and their hand labels.

  - single / double / jaw recordings: one 0.8 s window centred on each labelled
    event. Everything else in those files is discarded, because it contains
    natural, unlabelled blinks that would teach the model the wrong thing.
  - noise recordings: overlapping windows inside the stretches labelled "noise"
    become the rest class.

Expected layout:
    data/raw/<name>.eeg/.vhdr/.vmrk        BrainVision recordings
    annotations/<name>-annotations.csv     onset, duration, description

Writes eeg/dataset.npz, which train_model.py loads.
"""
import os
import sys
import datetime
import numpy as np
import pandas as pd
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from bv_loader import load_brainvision
import features_eeg as fx

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
ANNOTATIONS_DIR = os.path.join(os.path.dirname(__file__), '..', 'annotations')
EPOCH = datetime.datetime(1970, 1, 1)

# ---------------------------------------------------------------------------
# (filename without extension, class, subject)
# Subjects A, B and C performed the gestures; N1 and N2 recorded rest only.
# ---------------------------------------------------------------------------
FILES = [
    ('A-single',          'single', 'A'),
    ('B-single',     'single', 'B'),
    ('C-single',        'single', 'C'),
    ('A-double',        'double', 'A'),
    ('B-double',     'double', 'B'),
    ('C-double',        'double', 'C'),
    ('A-jaw',          'jaw',    'A'),
    ('B-jaw',  'jaw',    'B'),
    ('C-jaw',          'jaw',    'C'),
]

NOISE_FILES = [
    # (filename without extension, subject tag used for leave-one-subject-out grouping)
    ('noise-1', 'N1'),
    ('noise-2', 'N2'),
]
NOISE_LABEL_TEXT = 'noise'   # the description string used in the noise CSVs
NOISE_WINDOW_STEP_SEC = 0.4  # 50% overlap with the 0.8s window


def load_annotations(fname):
    df = pd.read_csv(os.path.join(ANNOTATIONS_DIR, f'{fname}-annotations.csv'))
    df['onset_sec'] = (pd.to_datetime(df['onset']) - EPOCH).dt.total_seconds()
    return df.sort_values('onset_sec').reset_index(drop=True)


def build():
    X, y, groups = [], [], []

    # ---- single / double / jaw: one window per labeled event, centered on it ----
    for fname, label, subj in FILES:
        rec = load_brainvision(os.path.join(DATA_DIR, fname))
        data, fs, ch_names = rec['data'], rec['fs'], rec['ch_names']
        df = load_annotations(fname)
        n_used = 0
        for _, row in df.iterrows():
            center_sec = row['onset_sec'] + row['duration'] / 2
            center = int(center_sec * fs)
            s, e = center - fx.WIN_SAMPLES // 2, center + fx.WIN_SAMPLES // 2
            if s < 0 or e > data.shape[1]:
                continue
            X.append(fx.extract_features(data[:, s:e], ch_names))
            y.append(label)
            groups.append(subj)
            n_used += 1
        print(f'  {fname:16s} {label:7s} subj={subj}  -> {n_used} windows')

    # ---- noise files: slide overlapping windows across labeled REST stretches ----
    for fname, subj in NOISE_FILES:
        rec = load_brainvision(os.path.join(DATA_DIR, fname))
        data, fs, ch_names = rec['data'], rec['fs'], rec['ch_names']
        df = load_annotations(fname)
        rest_rows = df[df['description'].str.strip().str.lower() == NOISE_LABEL_TEXT]
        n_used = 0
        step = int(NOISE_WINDOW_STEP_SEC * fs)
        for _, row in rest_rows.iterrows():
            seg_start = int(row['onset_sec'] * fs)
            seg_end = int((row['onset_sec'] + row['duration']) * fs)
            pos = seg_start
            while pos + fx.WIN_SAMPLES <= seg_end:
                X.append(fx.extract_features(data[:, pos:pos + fx.WIN_SAMPLES], ch_names))
                y.append('rest')
                groups.append(subj)
                n_used += 1
                pos += step
        print(f'  {fname:16s} rest    subj={subj}  -> {n_used} windows')

    if not NOISE_FILES:
        print('  ** NOISE_FILES is empty -- no "rest" class in the dataset yet. **')

    X, y, groups = np.array(X), np.array(y), np.array(groups)
    print(f'\nTotal: {X.shape[0]} windows, {X.shape[1]} features/window')
    print(f'Class counts: {dict(Counter(y))}')
    print(f'Subject counts: {dict(Counter(groups))}')

    out_path = os.path.join(os.path.dirname(__file__), 'dataset.npz')
    np.savez(out_path, X=X, y=y, groups=groups, feature_names=fx.FEATURE_NAMES)
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    build()

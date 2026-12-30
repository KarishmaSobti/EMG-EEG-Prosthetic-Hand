"""Train LDA and random forest on the EEG data and compare them.

Validation is leave-one-subject-out: each person's windows are predicted by a
model trained only on the other groups. Three people recorded gestures and two
recordings hold only rest, so the overall accuracy is dominated by rest windows.
The gesture-only accuracy printed next to it is the harder, more telling number.

LDA uses equal class priors, because rest makes up 65 % of the windows and the
default priors would push uncertain windows towards rest. Low-confidence windows
are turned into rest during validation, exactly as in live use.

LDA is kept unless random forest is more than 2 points better, because it is
about 40 times faster per window. Saves the winner to eeg_model.pkl and the
scores to results/eeg_results.json.
"""
import json
import os
import sys
import time
import numpy as np
from collections import Counter
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

sys.path.insert(0, os.path.dirname(__file__))
import features_eeg as fx

ACCURACY_MARGIN = 0.02  # RF must beat LDA by more than this to be worth the extra lag

dataset_path = os.path.join(os.path.dirname(__file__), 'dataset.npz')
d = np.load(dataset_path, allow_pickle=True)
X, y, groups = d['X'], d['y'], d['groups']

print(f'Loaded {X.shape[0]} windows, {X.shape[1]} features, classes: {dict(Counter(y))}\n')

# Equal priors: see the note at the top of this file.
n_classes = len(set(y))
uniform_priors = [1.0 / n_classes] * n_classes

models = {
    'LDA': Pipeline([('sc', StandardScaler()),
                      ('clf', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                                          priors=uniform_priors))]),
    'RF':  Pipeline([('sc', StandardScaler()),
                      ('clf', RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                                      random_state=0))]),
}

logo = LeaveOneGroupOut()
results = {}
summary = {}
print('=== Leave-one-subject-out validation (with confidence-reject applied) ===')
for name, clf in models.items():
    y_true_all, y_pred_all = [], []
    for train_idx, test_idx in logo.split(X, y, groups):
        clf.fit(X[train_idx], y[train_idx])
        preds = fx.predict_with_reject(clf, X[test_idx])
        y_true_all.extend(y[test_idx])
        y_pred_all.extend(preds)
    y_true_all, y_pred_all = np.array(y_true_all), np.array(y_pred_all)
    acc = accuracy_score(y_true_all, y_pred_all)
    results[name] = (acc, y_true_all, y_pred_all)
    gesture = y_true_all != 'rest'
    gesture_acc = accuracy_score(y_true_all[gesture], y_pred_all[gesture])
    summary[name] = {'accuracy': float(acc), 'gesture_accuracy': float(gesture_acc)}
    print(f'\n{name}: {acc*100:.1f}% accuracy ({gesture_acc*100:.1f}% on gesture windows only)')
    labels_sorted = sorted(set(y))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_sorted)
    print(f'  labels order: {labels_sorted}')
    print('  ' + str(cm).replace('\n', '\n  '))
    print(classification_report(y_true_all, y_pred_all, labels=labels_sorted, zero_division=0))

# ---- inference speed benchmark (classifier only, per window) ----
print('=== Inference speed (classifier only, per window) ===')
timing = {}
for name, clf in models.items():
    clf.fit(X, y)  # fit once on everything just for timing purposes here
    t0 = time.perf_counter()
    for _ in range(200):
        clf.predict(X[0:1])
    per_ms = (time.perf_counter() - t0) / 200 * 1000
    timing[name] = per_ms
    print(f'  {name}: {per_ms:.4f} ms/window')

# ---- selection rule ----
lda_acc = results['LDA'][0]
rf_acc = results['RF'][0]
if rf_acc - lda_acc > ACCURACY_MARGIN:
    chosen = 'RF'
    reason = f'RF beats LDA by {(rf_acc-lda_acc)*100:.1f} points (> {ACCURACY_MARGIN*100:.0f}pt margin) -- worth the extra lag'
else:
    chosen = 'LDA'
    reason = f'RF only beats LDA by {(rf_acc-lda_acc)*100:.1f} points -- not worth trading away LDA\'s speed'

print(f'\n>>> SELECTED: {chosen}  ({results[chosen][0]*100:.1f}% acc, {timing[chosen]:.4f} ms/window)')
print(f'    reason: {reason}')

# ---- retrain chosen model on ALL data, save ----
final = models[chosen]
final.fit(X, y)
bundle = {
    'pipeline': final,
    'classes': list(final.named_steps['clf'].classes_),
    'feature_names': list(d['feature_names']),
    'channels_needed': fx.CHANNELS_NEEDED,
    'sfreq': fx.SFREQ,
    'window_sec': fx.WIN_SEC,
    'model_name': chosen,
    'cv_accuracy': results[chosen][0],
    'confidence_threshold': fx.CONFIDENCE_THRESHOLD,
}
out_path = os.path.join(os.path.dirname(__file__), '..', 'eeg_model.pkl')
joblib.dump(bundle, out_path)
print(f'\nSaved -> {out_path}')
results_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'eeg_results.json')
os.makedirs(os.path.dirname(results_path), exist_ok=True)
with open(results_path, 'w') as f:
    json.dump({'selected': chosen, 'models': summary}, f, indent=2)
print(f'Saved -> {results_path}')

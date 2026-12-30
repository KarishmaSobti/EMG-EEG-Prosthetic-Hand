"""
Shared feature extraction for the 4-class EEG classifier: single / double / jaw / rest.

Window size and channel choice are based on what we actually measured in this
project, not defaults:
  - Jaw clenches: sustained bursts of 300-480ms
  - Double blinks: two blinks with gaps up to ~250ms, each blink itself
    150-300ms wide -> full event can span up to ~700ms
  - Single blinks: short, 150-300ms
A window of 0.8s comfortably contains any of these with margin on both sides,
so every class gets ONE fixed window length. That's what makes it possible to
slide the exact same window across a continuous test file at inference time.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, find_peaks

SFREQ = 500
WIN_SEC = 0.8
WIN_SAMPLES = int(WIN_SEC * SFREQ)

CHANNELS_NEEDED = ['Fp1', 'Fp2', 'AF7', 'AF8', 'Fpz']

CLASSES = ['single', 'double', 'jaw', 'rest']

# Windows whose top class is less certain than this are treated as rest, so an
# unfamiliar movement does not trigger the hand. Chosen up front, not tuned.
CONFIDENCE_THRESHOLD = 0.60


def preprocess_channel(sig, fs=SFREQ):
    """DC removal (fixes floating-A2-reference issue) + bandpass + notch."""
    sig = sig - np.mean(sig)
    b, a = butter(4, [1.0, 40.0], btype='bandpass', fs=fs)
    sig = filtfilt(b, a, sig)
    bn, an = iirnotch(50, 30, fs)
    sig = filtfilt(bn, an, sig)
    return sig


def _hf_lf_ratio(sig, fs=SFREQ):
    """
    Ratio of high-frequency (15-45Hz, muscle/EMG-like -- jaw clench) to
    low-frequency (1-8Hz, smooth eyelid-movement-like -- blink) energy.
    This is the feature that actually separates jaw from blink cleanly --
    confirmed on a real jaw-clench recording, where amplitude alone did not
    reliably separate the two.
    """
    b_hf, a_hf = butter(4, [15.0, 45.0], btype='bandpass', fs=fs)
    b_lf, a_lf = butter(4, [1.0, 8.0], btype='bandpass', fs=fs)
    hf = filtfilt(b_hf, a_hf, sig)
    lf = filtfilt(b_lf, a_lf, sig)
    hf_rms = np.sqrt(np.mean(hf ** 2))
    lf_rms = np.sqrt(np.mean(lf ** 2))
    return hf_rms / lf_rms if lf_rms > 1e-9 else 0.0


def _peak_count(sig):
    """
    Counts distinct amplitude peaks in the window. This is the feature that
    directly targets the single-vs-double blink confusion: summary stats like
    MAV/RMS/VAR describe overall energy but don't directly say "one bump" vs
    "two bumps" -- this does. height_frac is relative to this window's own
    peak, so it adapts to each event's amplitude rather than using a fixed
    microvolt threshold. distance=0.1s prevents counting noisy wiggles on the
    same blink as separate peaks. (Verified against the real double-blink
    files: this distance setting correctly finds 2 peaks in all 79 confirmed
    events, so it's not the bottleneck -- kept as-is.)
    """
    peak_abs = np.max(np.abs(sig))
    if peak_abs <= 0:
        return 0
    thresh = 0.5 * peak_abs
    peaks, _ = find_peaks(np.abs(sig), height=thresh, distance=int(0.1 * SFREQ))
    return len(peaks)


def _zero_crossings(sig):
    return np.sum(np.diff(np.sign(sig)) != 0)


def _slope_sign_changes(sig):
    d = np.diff(sig)
    return np.sum(np.diff(np.sign(d)) != 0)


FEATURE_NAMES = []
for ch in CHANNELS_NEEDED:
    FEATURE_NAMES += [f'{ch}_MAV', f'{ch}_RMS', f'{ch}_VAR', f'{ch}_WL',
                      f'{ch}_ZC', f'{ch}_SSC', f'{ch}_HFLF', f'{ch}_PEAKS']
# Sub-window features: LDA is a linear model and the features above only
# describe the window as a whole -- they can't say "the big peak was in the
# first half vs the second half." Splitting the window in two and adding
# MAV+RMS per half gives LDA that positional information explicitly, as a
# number it can linearly combine, instead of hoping whole-window stats
# happen to capture timing differences between classes.
for ch in CHANNELS_NEEDED:
    FEATURE_NAMES += [f'{ch}_MAV_h1', f'{ch}_RMS_h1', f'{ch}_MAV_h2', f'{ch}_RMS_h2']


def extract_features(window_data, ch_names):
    """
    window_data: (n_channels, n_samples) raw uV array for ONE window
    ch_names: full channel name list matching window_data's row order
    returns: 1D feature vector, order matches FEATURE_NAMES
    """
    idx = {ch: i for i, ch in enumerate(ch_names)}
    feats = []
    sigs = {}
    for ch in CHANNELS_NEEDED:
        sig = preprocess_channel(window_data[idx[ch]])
        sigs[ch] = sig
        mav = np.mean(np.abs(sig))
        rms = np.sqrt(np.mean(sig ** 2))
        var = np.var(sig)
        wl = np.sum(np.abs(np.diff(sig)))
        zc = _zero_crossings(sig)
        ssc = _slope_sign_changes(sig)
        hflf = _hf_lf_ratio(sig)
        pk = _peak_count(sig)
        feats += [mav, rms, var, wl, zc, ssc, hflf, pk]

    for ch in CHANNELS_NEEDED:
        sig = sigs[ch]
        mid = len(sig) // 2
        h1, h2 = sig[:mid], sig[mid:]
        feats += [np.mean(np.abs(h1)), np.sqrt(np.mean(h1 ** 2)),
                  np.mean(np.abs(h2)), np.sqrt(np.mean(h2 ** 2))]

    return np.array(feats)


def predict_with_reject(pipeline, X, threshold=CONFIDENCE_THRESHOLD):
    """
    Shared by train_model.py (for honest CV numbers) and test_model.py (for
    real evaluation): instead of always taking the top predicted class,
    check its confidence. If the model isn't at least `threshold` sure,
    fall back to 'rest' rather than forcing a guess among the gesture
    classes. This is the safety net for handling movements that
    aren't any of your trained gestures but still cross the amplitude
    threshold (head turns, posture shifts, etc).
    """
    proba = pipeline.predict_proba(X)
    clf_classes = np.array(pipeline.named_steps['clf'].classes_)
    top_idx = np.argmax(proba, axis=1)
    top_prob = proba[np.arange(len(X)), top_idx]
    preds = clf_classes[top_idx]
    if 'rest' in clf_classes:
        preds = np.where(top_prob < threshold, 'rest', preds)
    return preds

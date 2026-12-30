"""Signal processing shared by every EMG script.

Keeping this in one place guarantees that training, playback and live control
use exactly the same filters and the same 16 features.
"""
from collections import deque

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, lfilter

FS = 1000            # Hz
WINDOW = 300         # samples = 300 ms
STEP = 50            # samples = 50 ms between predictions
CONFIRM = 6          # identical predictions needed before the hand moves
ADC_MID = 32768      # midpoint of the 16-bit converter

CLASSES = {0: "REST", 1: "BICEP", 2: "WRIST", 3: "OTHER"}
COMMANDS = {0: "R", 1: "I", 2: "T", 3: "R"}   # R rest, I index finger, T thumb

BANDPASS = butter(4, [20, 450], btype="bandpass", fs=FS)
NOTCH = iirnotch(50, 30, FS)


def filter_offline(signal):
    """Zero-phase filtering of a whole recording (needs future samples)."""
    signal = signal - np.mean(signal)
    return filtfilt(*NOTCH, filtfilt(*BANDPASS, signal))


def filter_live(raw_window):
    """Causal filtering of one window of raw ADC values, as used on the live hand."""
    return lfilter(*NOTCH, lfilter(*BANDPASS, np.asarray(raw_window, float) - ADC_MID))


def _channel_features(x):
    dx = np.diff(x)
    return [
        np.mean(np.abs(x)),                       # mean absolute value
        np.sqrt(np.mean(x ** 2)),                 # RMS
        np.sum(np.diff(np.sign(x)) != 0),         # zero crossings
        np.sum(np.diff(np.sign(dx)) != 0),        # slope sign changes
        np.var(x),                                # variance
        np.sum(np.abs(dx)),                       # waveform length
    ]


def extract_features(ch1, ch2):
    """6 features per channel + 4 that compare the two muscles = 16."""
    a, b = _channel_features(ch1), _channel_features(ch2)
    return a + b + [
        a[1] / (b[1] + 1e-6),    # RMS ratio
        a[0] / (b[0] + 1e-6),    # MAV ratio
        float(a[2] - b[2]),      # zero-crossing difference
        a[5] - b[5],             # waveform-length difference
    ]


def load_opensignals(path):
    """Return raw CH1, CH2 from an OpenSignals text export (nSeq, DI, CH1, CH2)."""
    data = np.loadtxt(path, skiprows=3)
    return data[:, 2], data[:, 3]


class LiveClassifier:
    """Feed raw samples one at a time; returns a command only when it should change."""

    def __init__(self, pipeline, commands=COMMANDS, confirm=CONFIRM):
        self.pipeline, self.commands, self.confirm = pipeline, commands, confirm
        self.b1, self.b2 = deque(maxlen=WINDOW), deque(maxlen=WINDOW)
        self.n = 0
        self.candidate, self.count, self.command = 0, 0, "R"
        self.prediction = None

    def push(self, ch1, ch2):
        self.b1.append(ch1)
        self.b2.append(ch2)
        self.n += 1
        if len(self.b1) < WINDOW or self.n % STEP:
            return None
        feats = extract_features(filter_live(self.b1), filter_live(self.b2))
        self.prediction = int(self.pipeline.predict([feats])[0])
        if self.prediction == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = self.prediction, 1
        new = self.commands[self.prediction]
        if self.count == self.confirm and new != self.command:
            self.command = new
            return new
        return None

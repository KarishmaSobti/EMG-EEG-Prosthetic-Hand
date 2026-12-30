"""
Real-time EEG -> Arduino prosthetic hand controller.

Pipeline:
  BrainVision Recorder (LSL button ON)
        |  LSL stream, 9 channels incl. Fp1/Fp2/AF7/AF8/Fpz + O1/O2/Oz/A2
        v
  pylsl StreamInlet  ->  rolling raw-sample buffer (per needed channel)
        |
        v
  every STEP_SEC: extract_features() on latest 0.8s window (features_eeg.py)
        |
        v
  pipeline.predict_proba()  ->  probability vector
        |
        v
  short probability history (HISTORY_LEN windows) -> soft-vote average
        |
        v
  edge-trigger state machine (fires ONLY on rest->gesture or
  gesture_A->gesture_B transitions, so rapid single-then-double blinks
  both fire immediately, but a held/repeated same class doesn't spam)
        |
        v
  pyserial -> Arduino COM port -> one command char -> motor moves + auto-returns

Run:
    pip install pylsl pyserial joblib scikit-learn scipy numpy
    python eeg/realtime.py

STATUS: EEG control ran live in the lab, but this reconstructed copy has not been re-run
with the headset and hand since. Before using it, check that
the LSL stream is in microvolts like the training data: the script prints the
signal range at start-up, and resting EEG should span tens to a few hundred.
"""
import sys
import os
import time
from collections import deque

import numpy as np
from pylsl import StreamInlet, resolve_byprop
import serial
import joblib

sys.path.insert(0, os.path.dirname(__file__))
import features_eeg as fx

# ============================== CONFIG ======================================

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'eeg_model.pkl')

# --- LSL ---
LSL_STREAM_TYPE = 'EEG'        # BrainVision's LSL stream is usually type 'EEG'
LSL_RESOLVE_TIMEOUT = 10.0     # seconds to wait for the stream to appear

# --- Arduino ---
ARDUINO_PORT = 'COM5'          # <-- CHANGE to your actual COM port
ARDUINO_BAUD = 9600
ARDUINO_COMMANDS = {
    'single': b'S',
    'double': b'D',
    'jaw':    b'J',
}

# --- classification timing ---
STEP_SEC = 0.1                 # how often we classify (slide the window)
HISTORY_LEN = 5                # how many recent windows to soft-vote across
                                # (5 windows * 0.1s step ~= 0.5s of context,
                                #  overlapping the same 0.8s feature window
                                #  used offline -- same principle as the
                                #  soft-vote that got 95.5% offline)
SOFT_VOTE_THRESHOLD = None     # if None, uses the model's saved confidence_threshold

# buffer needs to hold at least one full feature window + a little slack
BUFFER_SEC = fx.WIN_SEC + 1.0

# =============================================================================


def connect_lsl():
    print(f"Resolving LSL stream (type='{LSL_STREAM_TYPE}')...")
    streams = resolve_byprop('type', LSL_STREAM_TYPE, timeout=LSL_RESOLVE_TIMEOUT)
    if not streams:
        raise RuntimeError(
            f"No LSL stream of type '{LSL_STREAM_TYPE}' found within "
            f"{LSL_RESOLVE_TIMEOUT}s. Is BrainVision Recorder running with "
            f"the LSL output enabled?"
        )
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    fs = info.nominal_srate()
    n_ch = info.channel_count()

    # pull channel labels from the stream description
    ch_names = []
    ch = info.desc().child('channels').child('channel')
    for _ in range(n_ch):
        ch_names.append(ch.child_value('label'))
        ch = ch.next_sibling()

    print(f"Connected: {info.name()}  fs={fs} Hz  channels={n_ch}")
    print(f"Channel labels from stream: {ch_names}")

    missing = [c for c in fx.CHANNELS_NEEDED if c not in ch_names]
    if missing:
        raise RuntimeError(
            f"Stream is missing channels the model needs: {missing}. "
            f"Check electrode labels in BrainVision match exactly "
            f"(case-sensitive): {fx.CHANNELS_NEEDED}"
        )
    if abs(fs - fx.SFREQ) > 1:
        print(f"WARNING: stream fs={fs} does not match model's trained "
              f"SFREQ={fx.SFREQ}. Features will be wrong unless these match.")

    needed_idx = [ch_names.index(c) for c in fx.CHANNELS_NEEDED]
    return inlet, fs, needed_idx


def connect_arduino():
    print(f"Opening Arduino on {ARDUINO_PORT} @ {ARDUINO_BAUD}...")
    ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
    time.sleep(2)  # Arduino resets on serial open; give it time to boot
    print("Arduino connected.")
    return ser


def fire_command(ser, cls):
    cmd = ARDUINO_COMMANDS.get(cls)
    if cmd is None:
        return
    ser.write(cmd)
    print(f"  >>> FIRED: {cls}  (sent {cmd})")


def main():
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle['pipeline']
    threshold = SOFT_VOTE_THRESHOLD or bundle.get('confidence_threshold', fx.CONFIDENCE_THRESHOLD)
    clf_classes = np.array(pipeline.named_steps['clf'].classes_)
    print(f"Loaded model: {bundle['model_name']}  "
          f"(offline cross-validation accuracy: {bundle['cv_accuracy']*100:.1f}%)  "
          f"threshold={threshold}")

    inlet, fs, needed_idx = connect_lsl()
    ser = connect_arduino()

    buf_len = int(BUFFER_SEC * fs)
    n_needed = len(needed_idx)
    ring = np.zeros((n_needed, buf_len), dtype=np.float64)
    filled = 0  # how many samples have been written so far (caps at buf_len)

    proba_history = deque(maxlen=HISTORY_LEN)
    active_class = None  # None == currently at rest / re-armed
    range_shown = False

    next_classify_t = time.perf_counter()

    print("\nRunning. Ctrl+C to stop.\n")
    try:
        while True:
            # pull whatever new samples have arrived
            chunk, timestamps = inlet.pull_chunk(timeout=0.05, max_samples=int(fs))
            if chunk:
                chunk = np.array(chunk).T  # (all_channels, n_new_samples)
                new = chunk[needed_idx, :]  # keep only the 5 needed rows
                n_new = new.shape[1]
                if n_new >= buf_len:
                    ring[:] = new[:, -buf_len:]
                    filled = buf_len
                else:
                    ring[:, :-n_new] = ring[:, n_new:]
                    ring[:, -n_new:] = new
                    filled = min(buf_len, filled + n_new)

            now = time.perf_counter()
            if now < next_classify_t:
                continue
            next_classify_t = now + STEP_SEC

            if filled < fx.WIN_SAMPLES:
                continue  # not enough data yet to fill one 0.8s window

            window = ring[:, -fx.WIN_SAMPLES:]
            if not range_shown:
                print(f'Signal range per channel: {np.ptp(window, axis=1).round(1)} (expected in microvolts)')
                range_shown = True
            feats = fx.extract_features(window, fx.CHANNELS_NEEDED).reshape(1, -1)
            proba = pipeline.predict_proba(feats)[0]
            proba_history.append(proba)

            avg_proba = np.mean(proba_history, axis=0)
            top_idx = np.argmax(avg_proba)
            top_class = clf_classes[top_idx]
            top_conf = avg_proba[top_idx]

            if top_class != 'rest' and top_conf >= threshold:
                if active_class != top_class:
                    fire_command(ser, top_class)
                    active_class = top_class
                # else: same class still showing -> already fired, do nothing
            else:
                active_class = None  # re-armed, ready to fire again next time

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == '__main__':
    main()
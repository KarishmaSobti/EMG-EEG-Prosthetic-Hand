"""Replay a recording through the live logic, sample by sample.

    python emg/playback.py DATASETS/TEST.txt                 # no hardware needed
    python emg/playback.py DATASETS/TEST.txt --port COM3     # also moves the hand
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import emg_core as core

MEANING = {"I": "index finger", "T": "thumb", "R": "rest"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("--model", default="emg_model.pkl")
    p.add_argument("--port", help="Arduino serial port; leave out to run without hardware")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
    a = p.parse_args()

    with open(a.model, "rb") as f:           # only open model files you trust
        bundle = pickle.load(f)
    hand = None
    if a.port:
        import serial
        hand = serial.Serial(a.port, 115200, timeout=2)
        time.sleep(2)                        # the Arduino resets when the port opens

    ch1, ch2 = core.load_opensignals(a.recording)
    clf = core.LiveClassifier(bundle["pipeline"], bundle["commands"])
    start = time.time()
    try:
        for i, (x1, x2) in enumerate(zip(ch1, ch2)):
            cmd = clf.push(x1, x2)
            if cmd:
                print(f"t={i / core.FS:7.2f}s  {core.CLASSES[clf.prediction]:5s} -> {cmd} ({MEANING[cmd]})")
                if hand:
                    hand.write(cmd.encode())
            if a.speed and i % core.STEP == 0:
                time.sleep(max(0, i / core.FS / a.speed - (time.time() - start)))
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        if hand:
            hand.write(b"R")
            time.sleep(0.5)
            hand.close()


if __name__ == "__main__":
    main()

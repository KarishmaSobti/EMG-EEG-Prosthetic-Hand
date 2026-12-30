"""Live control: biosignalsplux -> OpenSignals (LSL) -> classifier -> Arduino.

    python emg/realtime.py --port COM3

In OpenSignals, switch on Settings > Integrations > Lab Streaming Layer and
press record before starting this script.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import emg_core as core

# In the LSL stream, index 0 is CH1 and index 1 is CH2. (In the exported text
# file they are columns 2 and 3; mixing the two up was a real bug here.)
CH1, CH2 = 0, 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    p.add_argument("--model", default="emg_model.pkl")
    a = p.parse_args()

    import serial
    from pylsl import StreamInlet, resolve_byprop

    with open(a.model, "rb") as f:           # only open model files you trust
        bundle = pickle.load(f)
    streams = resolve_byprop("name", "OpenSignals", timeout=15)
    if not streams:
        sys.exit("No OpenSignals stream. Is LSL enabled and is it recording?")
    inlet = StreamInlet(streams[0], recover=True)

    hand = serial.Serial(a.port, 115200, timeout=1)
    time.sleep(2)                            # the Arduino resets when the port opens
    clf = core.LiveClassifier(bundle["pipeline"], bundle["commands"])
    print("Running. Ctrl+C to stop.")
    try:
        while True:
            sample, _ = inlet.pull_sample(timeout=0.5)
            if sample is None:
                print("No data: check that OpenSignals is recording")
                continue
            cmd = clf.push(sample[CH1], sample[CH2])
            if cmd:
                hand.write(cmd.encode())
                print(f"{core.CLASSES[clf.prediction]:5s} -> {cmd}")
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        hand.write(b"R")
        time.sleep(0.5)
        hand.close()


if __name__ == "__main__":
    main()

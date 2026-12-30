# EMG- and EEG-controlled 3D-printed prosthetic hand

By [Karishma Sobti](https://github.com/KarishmaSobti)

Muscle signals from two electrodes on the arm move the fingers of a 3D-printed hand. A second classifier does the same with blinks and jaw clenches from an EEG headset. Both have moved the hand live in the lab.

**[Project website with a live simulation](https://karishmasobti.github.io/EMG-EEG-Prosthetic-Hand/)**

![EMG control in the lab: bending the hand back moves the ring finger, a fist moves the middle finger](docs/img/emg-live.gif)

*EMG control: bending the hand back moves the ring finger, a fist moves the middle finger.*

![EEG control in the lab: single blinks, double blinks and jaw clenches each move a different finger](docs/img/eeg-live.gif)

*EEG control: a single blink moves the ring finger, a double blink the middle finger, a jaw clench the little finger. The wearer is cropped out for privacy.*

## Status

| Part | State |
|---|---|
| EMG control of two fingers | Ran live on the hand (video above); success rate not yet measured |
| EEG control of the hand with blinks and jaw clenches | Ran live on the hand (video above); success rate not yet measured |
| EEG classifier accuracy (single blink, double blink, jaw clench, rest) | Measured on recordings |
| Gaze and 15 Hz flicker control | Test recordings analysed, not in the model |

The original lab scripts were not kept. The live scripts here are reconstructed from earlier versions. The training and playback code passes tests on artificial recordings, but the live scripts have not been re-run on the hand since.

## How it works

| | EMG | EEG |
|---|---|---|
| Device | biosignalsplux, 2 channels, 1000 Hz | CGX Quick-32r, 5 frontal channels, 500 Hz |
| Filter | 20–450 Hz band-pass, 50 Hz notch | 1–40 Hz band-pass, 50 Hz notch |
| Window | 300 ms, new prediction every 50 ms | 800 ms, new prediction every 100 ms |
| Features | 16: amplitude, shape, frequency, muscle-to-muscle ratios | 60: the same ideas, plus peak count and a high/low frequency ratio |
| Classifier | Linear discriminant analysis (LDA) | LDA, chosen over random forest |
| Decision | 6 identical predictions in a row | Average of 5 predictions above 60 % |
| Output | hand back → ring finger, fist → middle finger | single blink → ring finger, double blink → middle finger, jaw clench → little finger |

## Results

### EEG

Three people performed the gestures (297 labelled events). Two further recordings supplied 556 rest windows.

| Test | Score |
|---|---|
| Gestures from a person the model never saw | **82.2 %** (244 of 297 windows) |
| The same test including rest windows | 90.5 % (772 of 853) |
| Separate test recording, every sliding window | 87.1 % (432 of 496) |
| Separate test recording, per event | 95.5 % (42 of 44; 95 % interval about 85–99 %) |

![EEG confusion matrices](results/figures/eeg_confusion.png)

How to read these:

- Rest is easier to recognise and makes up 65 % of the windows, which lifts the 90.5 %. The 82.2 % is the figure for the gestures themselves.
- The per-event score averages predictions over the labelled start and end of each event. A live system does not know those times, so this is not a real-time accuracy. The live runs were not scored.
- In the 18-second lab video, the ring finger moved after five single blinks, the middle finger after three double blinks and the little finger after two jaw clenches. Fingers moved 0.6 to 1.0 seconds after a blink began, read from the video.
- Two ways of combining predictions were compared on the test recording. The simpler majority vote scored 93.2 %.
- Who recorded the test file was not noted, so it may be someone from the training set. One of the rest recordings may also come from a gesture participant.

The original outputs are in [`results/logs`](results/logs).

### EMG

In the lab video, all four gestures moved the right finger. The delay from the start of the gesture to the first finger movement was 0.7, 0.7, 0.7 and 1.0 seconds, read from a 30 fps video. One short clip does not measure accuracy.

![A hand-labelled EMG recording](docs/img/emg-labelled-recording.png)

The final model has no trustworthy accuracy figure yet. Earlier cross-validation gave 82.8 %, but it shuffled overlapping windows, so near-copies appeared in both training and test data. Most of its errors confused random movement with rest. Both send the same command, so those errors do not move the hand.

`emg/train.py` now leaves out whole recordings and also scores them through the causal filter used live.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests                       # checks everything on artificial signals

# EMG
python emg/train.py --data DATASETS --labels LABELS/.NPY
python emg/playback.py DATASETS/TEST.txt     # replay a recording, no hardware needed
python emg/realtime.py --port COM3           # live, with OpenSignals streaming over LSL

# EEG
python eeg/build_dataset.py
python eeg/train_model.py
python eeg/test_model.py test
```

The recordings are not public, because they belong to the people who took part. The expected file formats are described at the top of each script, and wiring is in [`hardware`](hardware/README.md).

## Problems solved along the way

- **Training and live filters differed.** Offline filtering uses future samples, which a live system does not have. The live path uses a causal filter, and the training script now measures the effect.
- **Wrong channel order in the live stream.** The text export has two extra columns, so the electrode channels are 0 and 1 in the stream but 2 and 3 in the file.
- **A model that never learned rest.** A label mismatch (`rest` against `noise`) silently dropped every rest window. The per-file window counts made it visible.
- **A floating reference electrode.** The EEG ear reference had no contact and added a very large offset. Removing the mean and filtering from 1 Hz recovered the signal.
- **EEG headers that MNE could not read.** `eeg/bv_loader.py` reads the BrainVision files directly.

## Limits

- Blinks and jaw clenches are eye and muscle signals picked up by EEG electrodes, not decoded thoughts.
- Three people is a small group, and double blinks are recognised less often (73 %) than the other gestures.
- Live success rate and false triggers have not been measured for either system.

## Repository

```
emg/        shared signal processing, training, playback, live control
eeg/        file reader, features, training, testing, live script, flicker analysis
results/    logs and figures
docs/       project website and browser demo
demo/       builds the demo's models from artificial signals
hardware/   parts, wiring and serial commands
tests/      end-to-end checks
```

## Credit

I designed the control scheme, recorded and labelled the data, built the hand's electronics, and ran the training and live tests. The code was written with help from an AI assistant (Claude).

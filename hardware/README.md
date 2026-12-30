# Hardware

| Part | Used for |
|---|---|
| biosignalsplux, 2 EMG channels, 1000 Hz, 16-bit | muscle signals |
| CGX Quick-32r headset, 500 Hz | EEG recordings |
| Arduino Uno | receives commands, drives the servos |
| MG90S servos | one per finger; two are used by the live EMG control |
| 3D-printed hand | ring, middle and little fingers move in the lab videos |
| External 5 V, 2 A supply | servo power, sharing ground with the Arduino |

**Electrodes.** CH1: biceps brachii. CH2: extensor carpi radialis (back of the forearm, thumb side).

**Serial protocol (EMG).** 115200 baud, one byte per command:

| Byte | Meaning |
|---|---|
| `I` | bend the index finger |
| `T` | bend the thumb |
| `R` | everything back to rest |

In the EMG lab video, the biceps command drives the middle finger and the wrist command drives the ring finger. The scripts still use the names of the original pair, index and thumb.

In the original setup, the servos were signalled from pins 9 and 10 and move between 0 and 90 degrees.

**Serial protocol (EEG).** 9600 baud, one byte per gesture. The finger returns to rest by itself.

| Byte | Gesture | Finger in the lab video |
|---|---|---|
| `S` | single blink | ring |
| `D` | double blink | middle |
| `J` | jaw clench | little |

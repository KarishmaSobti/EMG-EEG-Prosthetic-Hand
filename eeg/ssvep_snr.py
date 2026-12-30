"""
SSVEP SNR check for a 15 Hz flicker recording (O1 / O2 / Oz).

Method:
  - each marker ('flicker on' / anything else = off) starts a segment that runs to the next marker
    (last marker: +2000 samples); segments shorter than 1.5 s are skipped
  - DC removed, 4th-order Butterworth band-pass 12-35 Hz 
  - Welch PSD (nperseg = 2 s), SNR = PSD at 15 Hz / mean PSD in 12-14 Hz and 16-18 Hz, in dB

This is analysis only. SSVEP is NOT part of the trained classifier or the real-time script.

Usage (from repo root):
    python eeg/ssvep_snr.py data/raw/A-flicker
"""
import os
import sys
import numpy as np
from scipy.signal import butter, filtfilt, welch

sys.path.insert(0, os.path.dirname(__file__))
from bv_loader import load_brainvision


def bandpass(sig, lo, hi, fs):
    b, a = butter(4, [lo, hi], btype='bandpass', fs=fs)
    return filtfilt(b, a, sig)


def get_snr(sig, fs, target=15.0, guard=1.0, span=3.0):
    freqs, psd = welch(sig, fs=fs, nperseg=int(fs * 2))
    t_idx = np.argmin(np.abs(freqs - target))
    noise_idx = np.concatenate([
        np.where((freqs >= target - span) & (freqs < target - guard))[0],
        np.where((freqs > target + guard) & (freqs <= target + span))[0]
    ])
    snr = psd[t_idx] / np.mean(psd[noise_idx])
    return 10 * np.log10(snr)


def run(basepath):
    rec = load_brainvision(basepath)
    data, fs, ch_names = rec['data'], rec['fs'], rec['ch_names']
    idx = {ch_names[i]: i for i in range(len(ch_names))}
    markers = [m for m in rec['markers'] if m['type'] == 'Comment']
    print(f'{basepath}: {len(markers)} markers, {rec["duration_s"]:.1f}s, fs={fs}')
    on_snrs, off_snrs = [], []
    for i, m in enumerate(markers):
        pos = m['pos']
        nxt = markers[i + 1]['pos'] if i + 1 < len(markers) else pos + 2000
        if nxt - pos < fs * 1.5:
            continue
        for ch in ['O1', 'O2', 'Oz']:
            seg = data[idx[ch], pos:nxt]
            seg = seg - np.mean(seg)
            seg = bandpass(seg, 12, 35, fs) if len(seg) > 30 else seg
            snr_db = get_snr(seg, fs)
            (on_snrs if m['desc'] == 'flicker on' else off_snrs).append((ch, snr_db))
    for ch in ['O1', 'O2', 'Oz']:
        on = [v for c, v in on_snrs if c == ch]
        off = [v for c, v in off_snrs if c == ch]
        print(f'  {ch}: ON  n={len(on)} mean={np.mean(on):.2f}dB min={np.min(on):.2f} max={np.max(on):.2f}')
        print(f'  {ch}: OFF n={len(off)} mean={np.mean(off):.2f}dB min={np.min(off):.2f} max={np.max(off):.2f}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python analysis/ssvep_snr.py <path/to/recording_without_extension>')
        sys.exit(1)
    run(sys.argv[1])

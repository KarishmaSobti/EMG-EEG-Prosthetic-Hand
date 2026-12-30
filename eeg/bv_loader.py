import numpy as np
import re
import os

def parse_vhdr(vhdr_path):
    with open(vhdr_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()

    def get(key, block_text):
        m = re.search(rf'^{key}=(.*)$', block_text, re.MULTILINE)
        return m.group(1).strip() if m else None

    data_file = get('DataFile', text)
    marker_file = get('MarkerFile', text)
    n_channels = int(get('NumberOfChannels', text))
    sampling_interval_us = float(get('SamplingInterval', text))
    fs = 1e6 / sampling_interval_us
    binary_format = get('BinaryFormat', text)

    ch_names = []
    ch_resolutions = []
    for i in range(1, n_channels + 1):
        line = get(f'Ch{i}', text)
        parts = line.split(',')
        ch_names.append(parts[0])
        ch_resolutions.append(float(parts[2]) if len(parts) > 2 and parts[2] else 1.0)

    return {
        'data_file': data_file,
        'marker_file': marker_file,
        'n_channels': n_channels,
        'fs': fs,
        'binary_format': binary_format,
        'ch_names': ch_names,
        'ch_resolutions': np.array(ch_resolutions),
    }

def parse_vmrk(vmrk_path):
    markers = []
    if not os.path.exists(vmrk_path):
        return markers
    with open(vmrk_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('Mk') and '=' in line:
                _, rest = line.split('=', 1)
                parts = rest.split(',')
                if len(parts) >= 3:
                    mtype = parts[0]
                    desc = parts[1]
                    pos = int(parts[2]) if parts[2] else None
                    markers.append({'type': mtype, 'desc': desc, 'pos': pos})
    return markers

def load_brainvision(basepath_no_ext):
    """basepath_no_ext: full path without extension, e.g. work/B-double"""
    vhdr_path = basepath_no_ext + '.vhdr'
    hdr = parse_vhdr(vhdr_path)

    folder = os.path.dirname(vhdr_path)
    eeg_path = os.path.join(folder, hdr['data_file']) if not os.path.isabs(hdr['data_file']) else hdr['data_file']
    vmrk_path = os.path.join(folder, hdr['marker_file']) if hdr['marker_file'] else basepath_no_ext + '.vmrk'

    if not os.path.exists(eeg_path):
        raise FileNotFoundError(f"Binary data file not found: {eeg_path}")

    dtype = np.float32 if 'FLOAT_32' in hdr['binary_format'] else np.int16
    raw = np.fromfile(eeg_path, dtype=dtype)
    n_ch = hdr['n_channels']
    n_samples = len(raw) // n_ch
    data = raw[:n_samples * n_ch].reshape(n_samples, n_ch).T  # (channels, samples)
    # apply resolution (unit conversion to uV) -- for FLOAT32 CGX files values are usually already uV-scaled per resolution
    data = data * hdr['ch_resolutions'][:, None]

    markers = parse_vmrk(vmrk_path)

    return {
        'data': data,  # uV, shape (n_channels, n_samples)
        'ch_names': hdr['ch_names'],
        'fs': hdr['fs'],
        'markers': markers,
        'duration_s': n_samples / hdr['fs'],
        'n_samples': n_samples,
    }

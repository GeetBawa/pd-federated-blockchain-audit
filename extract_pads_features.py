"""
Compact feature extraction for the PADS (Parkinson's Disease Smartwatch) dataset.

Reads the *preprocessed* movement files (one <id>_ml.bin per participant, float32,
132 channels x 976 samples) and writes ONE small CSV with clinically interpretable
features per participant, plus the labels and demographics from file_list.csv.

Channel layout (from PADS run_preprocessing.py): 11 tasks x 2 wrists x
[Accelerometer XYZ, Gyroscope XYZ]; sampling rate 100 Hz. Accelerometer signals
already have the gravity offset removed by the dataset authors' preprocessing.

Usage:
    python extract_pads_features.py <movement_dir> <file_list.csv> <out.csv>
Requires: numpy, pandas, scipy
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

FS = 100.0
N_CH, N_SAMP = 132, 976
TASKS = ['Relaxed1', 'Relaxed2', 'RelaxedTask1', 'RelaxedTask2', 'StretchHold',
         'HoldWeight', 'DrinkGlas', 'CrossArms', 'TouchNose',
         'Entrainment1', 'Entrainment2']
WRISTS = ['LeftWrist', 'RightWrist']
SENSORS = ['Accelerometer', 'Gyroscope']
FEATS = ['rms', 'p95', 'jerk', 'domfreq', 'logtremor', 'reltremor', 'sentropy', 'scentroid']


def signal_features(xyz):
    """xyz: (3, n) array for one sensor at one wrist during one task."""
    mag = np.sqrt((xyz ** 2).sum(axis=0))
    rms = np.sqrt((xyz ** 2).sum(axis=0).mean())
    p95 = np.percentile(mag, 95)
    jerk = np.sqrt((np.diff(xyz, axis=1) ** 2).sum(axis=0)).mean() * FS

    # Orientation-invariant spectrum: sum of the three per-axis Welch spectra
    f = welch(xyz[0], fs=FS, nperseg=256, noverlap=128)[0]
    psd = sum(welch(xyz[a], fs=FS, nperseg=256, noverlap=128)[1] for a in range(3))
    band = (f >= 0.5) & (f <= 20.0)
    tre = (f >= 3.0) & (f <= 8.0)
    fb, pb = f[band], psd[band]
    total = pb.sum() + 1e-12
    domband = (fb <= 12.0)
    domfreq = fb[domband][np.argmax(pb[domband])]
    tremor_power = psd[tre].sum()
    reltremor = tremor_power / total
    p = pb / total
    sentropy = -(p * np.log2(p + 1e-12)).sum() / np.log2(len(p))
    scentroid = (fb * pb).sum() / total
    return [rms, p95, jerk, domfreq, np.log10(tremor_power + 1e-12), reltremor, sentropy, scentroid]


def main(movement_dir, file_list, out_csv):
    meta = pd.read_csv(file_list, dtype={'id': str})
    names = [f'{t}_{w}_{s[:3]}_{f}' for t in TASKS for w in WRISTS for s in SENSORS for f in FEATS]
    rows, missing, bad = [], [], []
    for pid in meta['id']:
        path = Path(movement_dir) / f'{pid}_ml.bin'
        if not path.exists():
            missing.append(pid)
            continue
        x = np.fromfile(path, dtype=np.float32)
        if x.size != N_CH * N_SAMP or not np.isfinite(x).all():
            bad.append(pid)
            continue
        x = x.reshape(N_CH, N_SAMP).astype(np.float64)
        feats, c = [], 0
        for _t in TASKS:
            for _w in WRISTS:
                for _s in SENSORS:
                    feats.extend(signal_features(x[c:c + 3]))
                    c += 3
        rows.append([pid] + feats)
    assert not rows or c == N_CH
    feat_df = pd.DataFrame(rows, columns=['id'] + names)
    out = meta.merge(feat_df, on='id', how='inner')
    out.to_csv(out_csv, index=False)
    print(f'processed={len(feat_df)} missing={len(missing)} bad={len(bad)} '
          f'features={len(names)} -> {out_csv}')
    if bad:
        print('BAD FILES:', bad)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

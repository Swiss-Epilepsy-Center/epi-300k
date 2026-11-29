"""Embed a scalp EEG recording with EPI-300K: one 768-d vector per 30 s window.
usage: python embed_recording.py recording.edf [--model epi-250k] [--line-freq 60] [--electrodes]
"""
import argparse
import numpy as np
from epi_eeg import load_model, load_raw, to_regions, electrode_coords, windows

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--model", default="epi-300k"); ap.add_argument("--line-freq", type=float, default=50.0)
ap.add_argument("--electrodes", action="store_true", help="embed each electrode at its 10-05 position instead of 6 regional averages")
ap.add_argument("--out", default="embeddings.npy")
a = ap.parse_args()

model = load_model(a.model)
data, names = load_raw(a.path, line_freq=a.line_freq)            # volts, 250 Hz
if a.electrodes:
    coords = electrode_coords(names); keep = np.linalg.norm(coords, axis=1) > 0.5
    Z = model.embed_electrodes(windows(data[keep]), coords[keep])
else:
    Z = model.embed_regions(windows(to_regions(data, names)))
np.save(a.out, Z)
print(f"{len(Z)} windows -> {Z.shape} saved to {a.out}")

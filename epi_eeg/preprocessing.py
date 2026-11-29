"""Preprocessing identical to the one used to build the pretraining corpus:
4th-order Butterworth band-pass 1-100 Hz (zero-phase), IIR notch at the line frequency and its
first harmonic (Q=30, zero-phase), resampling to 250 Hz, then (for the region path) averaging
electrodes into six scalp regions with the same channel-name rules.
"""
import re
import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch
from .model import REGIONS

SFREQ = 250


def filter_resample(data, sfreq, line_freq=50.0, l_freq=1.0, h_freq=100.0):
    """(C, T) volts at sfreq -> (C, T') float32 volts at 250 Hz."""
    data = np.asarray(data, dtype=np.float32)
    nyq = 0.5 * sfreq
    b, a = butter(4, [l_freq / nyq, min(h_freq, nyq * 0.99) / nyq], btype="bandpass")
    out = filtfilt(b, a, data, axis=-1).astype(np.float32)
    for f0 in (line_freq, 2 * line_freq):
        if f0 < nyq:
            b, a = iirnotch(f0 / nyq, Q=30.0)
            out = filtfilt(b, a, out, axis=-1).astype(np.float32)
    if int(sfreq) != SFREQ:
        import torchaudio.functional as AF
        out = AF.resample(torch.from_numpy(out), int(sfreq), SFREQ).numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def normalize_channel_name(name):
    ch = name.strip().upper()
    ch = re.sub(r"^EEG", "", ch)
    ch = re.sub(r"[-_\s]+", "", ch)
    ch = re.sub(r"(REF|GND|GROUND)", "", ch)
    return re.sub(r"(LE|A[12])$", "", ch)


def classify_channel(name):
    n = normalize_channel_name(name)
    if re.match(r"^FP[12Z]?$|^F[P]?[1-8910Z]$|^AF[Z1-8]?$", n): return "Frontal"
    if re.match(r"^C[Z1-4]$|^FC[Z1-4]$|^CP[Z1-4]$", n): return "Central"
    if re.match(r"^T[1-8]$|^FT[1-8]$|^TP[1-8]$|^M[12]$|^P[78]$", n): return "Temporal"
    if re.match(r"^P[Z1-6]$|^PO[Z1-8]?$", n): return "Parietal"
    if re.match(r"^O[Z12]$|^I[Z12]$", n): return "Occipital"
    return "Other"


def region_groups(ch_names):
    """Channel indices per region in REGIONS order; raises if a region has no electrode."""
    cls = [classify_channel(c) for c in ch_names]
    left, right = [], []
    for i, c in enumerate(ch_names):
        if cls[i] != "Temporal": continue
        u = c.upper()
        if any(k in u for k in ("T3", "T5", "T7", "P7", "FT7", "TP7", "M1")): left.append(i)
        elif any(k in u for k in ("T4", "T6", "T8", "P8", "FT8", "TP8", "M2")): right.append(i)
        else: left.append(i)
    groups = [[i for i, k in enumerate(cls) if k == "Frontal"], [i for i, k in enumerate(cls) if k == "Central"], left, right,
              [i for i, k in enumerate(cls) if k == "Parietal"], [i for i, k in enumerate(cls) if k == "Occipital"]]
    missing = [r for r, g in zip(REGIONS, groups) if not g]
    if missing: raise ValueError(f"no electrode for region(s) {missing}; channels: {list(ch_names)}")
    return groups


def to_regions(data, ch_names):
    """(C, T) or (N, C, T) electrodes -> six regional averages along the channel axis."""
    data = np.asarray(data, dtype=np.float32)
    return np.stack([data[..., g, :].mean(-2) for g in region_groups(ch_names)], axis=-2)


def electrode_coords(ch_names):
    """Unit-sphere 10-05 coordinates (E, 3); unknown names get (0, 0, 0) and should be dropped.
    Positions are MNE's standard_1005 montage (MNE 1.11), frozen in standard_1005.json."""
    pos = _montage()
    alias = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    out = []
    for c in ch_names:
        k = c.upper().replace("EEG ", "").replace("-REF", "").replace("-LE", "").strip()
        out.append(pos.get(alias.get(k, k), [0.0, 0.0, 0.0]))
    out = np.asarray(out, dtype=np.float64); n = np.linalg.norm(out, axis=1, keepdims=True); n[n == 0] = 1
    return (out / n).astype(np.float32)


_POS = None
def _montage():
    global _POS
    if _POS is None:
        import json, os
        _POS = json.load(open(os.path.join(os.path.dirname(__file__), "standard_1005.json")))
    return _POS


def windows(data, length_s=30.0, step_s=None, sfreq=SFREQ):
    """(C, T) -> (N, C, length) non-overlapping (or step_s-strided) windows."""
    n, s = int(length_s * sfreq), int((step_s or length_s) * sfreq)
    starts = range(0, data.shape[-1] - n + 1, s)
    return np.stack([data[:, i:i + n] for i in starts]) if len(starts) else np.zeros((0, data.shape[0], n), np.float32)


def load_raw(path, line_freq=50.0):
    """Read any MNE-supported file (EDF, BDF, BrainVision, FIF, ...) -> (data volts @250 Hz, EEG channel names)."""
    import mne
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    names = [raw.ch_names[i] for i in picks]
    return filter_resample(raw.get_data(picks=picks), raw.info["sfreq"], line_freq), names

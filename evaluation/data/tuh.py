"""Five Temple University Hospital (TUH) tasks -> standardized benchmark cache.

Step 1 (load_*): verbatim from the loaders that built the paper's TUH caches (benchmarks/benchmark.py):
19 referential 10-20 channels, MNE resample, 0.5 Hz high-pass, per-window z-score, float16, eval split.
Step 2 (convert_one): verbatim from archive/code/nb_tuh_convert.py: subsample to <=5000 windows (rng 42),
attach standard_1005 coordinates. TUSZ is built separately by tusz.py.

  python -m evaluation.data.tuh --raw <dir with tuab/ tuev/ tuar/ tusl/> --out <cache dir>
Raw data: https://isip.piconepress.com/projects/nedc/html/tuh_eeg/ (registration required).
"""
import argparse, os
from pathlib import Path
import numpy as np, mne

DATA = None       # set from --raw
CACHE = None      # intermediate per-loader caches (set from --out)

CH19 = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2",
        "F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]

# TUAB → canonical name mapping (case-insensitive matching)
_ALIAS = {"T1":"T3","T2":"T4","T7":"T3","T8":"T4","P7":"T5","P8":"T6"}
_CASE = {c.upper(): c for c in CH19}  # FP1→Fp1, FZ→Fz, etc.

def _norm_ch(raw_name):
    s = raw_name.replace("EEG ","").split("-")[0].strip().strip(".").upper()
    s = _ALIAS.get(s, s)
    return _CASE.get(s, None)


def load_tuab(sfreq=200, seg_sec=10):
    """Load TUAB eval set → X(N,19,T), y(N,), groups(N,) with subject IDs."""
    tag = f"tuab_{sfreq}hz_{seg_sec}s"
    cache_path = CACHE / f"{tag}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[cache] {tag}: X={d['X'].shape} y={np.bincount(d['y'])} subjects={len(np.unique(d['groups']))}")
        return d["X"].astype(np.float32), d["y"], d["groups"]

    import mne; mne.set_log_level("ERROR")

    tuab = DATA / "tuab" / "eval"
    T = int(sfreq * seg_sec)
    segments, labels, groups = [], [], []
    subj_map = {}

    for label_name, label_val in [("normal", 0), ("abnormal", 1)]:
        edfs = sorted((tuab / label_name).rglob("*.edf"))
        print(f"  {label_name}: {len(edfs)} files")
        for ef in edfs:
            try:
                # Subject ID = hash prefix before _s in filename
                subj_str = ef.stem.split("_s")[0]
                if subj_str not in subj_map:
                    subj_map[subj_str] = len(subj_map)
                sid = subj_map[subj_str]

                raw = mne.io.read_raw_edf(str(ef), preload=True, verbose=False)
                ch_map = {}
                for ch in raw.ch_names:
                    canon = _norm_ch(ch)
                    if canon and canon in CH19 and canon not in ch_map.values():
                        ch_map[ch] = canon
                if len(ch_map) < 19:
                    continue
                raw.rename_channels(ch_map)
                raw.pick_channels(CH19, ordered=True)
                raw.resample(sfreq)
                raw.filter(0.5, None, verbose=False)
                data = raw.get_data()
                n_seg = data.shape[1] // T
                for i in range(n_seg):
                    seg = data[:, i*T:(i+1)*T]
                    mu, std = seg.mean(1, keepdims=True), seg.std(1, keepdims=True)
                    std = np.maximum(std, 1e-8)
                    segments.append(((seg - mu) / std).astype(np.float16))
                    labels.append(label_val)
                    groups.append(sid)
            except Exception as e:
                print(f"    skip {ef.name}: {e}")

    X, y, g = np.stack(segments), np.array(labels, dtype=np.int64), np.array(groups, dtype=np.int64)
    print(f"  TUAB: {X.shape}, classes={np.bincount(y)}, subjects={len(subj_map)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, groups=g)
    return X.astype(np.float32), y, g


TUEV_LABELS = {1: "spsw", 2: "pled", 3: "gped", 4: "artf", 5: "eyem", 6: "bckg"}

def load_tuev(sfreq=200, seg_sec=1):
    """Load TUEV eval set → X(N,19,T), y(N,), groups(N,). Labels from .rec files."""
    tag = f"tuev_{sfreq}hz_{seg_sec}s"
    cache_path = CACHE / f"{tag}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[cache] {tag}: X={d['X'].shape} y={np.bincount(d['y'])} subjects={len(np.unique(d['groups']))}")
        return d["X"].astype(np.float32), d["y"], d["groups"]

    import mne; mne.set_log_level("ERROR")
    from collections import Counter

    tuev = DATA / "tuev" / "eval"
    T = int(sfreq * seg_sec)
    label_remap = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
    segments, labels, groups = [], [], []
    subj_map = {}

    edfs = sorted(tuev.rglob("*.edf"))
    print(f"  TUEV: {len(edfs)} EDF files")

    for ef in edfs:
        try:
            # Subject ID = parent directory name (e.g., "000", "001")
            subj_str = ef.parent.name
            if subj_str not in subj_map:
                subj_map[subj_str] = len(subj_map)
            sid = subj_map[subj_str]

            rec_path = ef.with_suffix(".rec")
            if not rec_path.exists():
                continue

            annotations = []
            with open(rec_path) as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) != 4:
                        continue
                    ch_idx, start, end, lbl = int(parts[0]), float(parts[1]), float(parts[2]), int(parts[3])
                    if lbl in label_remap:
                        annotations.append((start, lbl))

            if not annotations:
                continue

            time_votes = {}
            for start, lbl in annotations:
                key = round(start, 1)
                if key not in time_votes:
                    time_votes[key] = Counter()
                time_votes[key][lbl] += 1
            window_labels = {t: c.most_common(1)[0][0] for t, c in time_votes.items()}

            raw = mne.io.read_raw_edf(str(ef), preload=True, verbose=False)
            ch_map = {}
            for ch in raw.ch_names:
                canon = _norm_ch(ch)
                if canon and canon in CH19 and canon not in ch_map.values():
                    ch_map[ch] = canon
            if len(ch_map) < 19:
                continue
            raw.rename_channels(ch_map)
            raw.pick_channels(CH19, ordered=True)
            raw.resample(sfreq)
            raw.filter(0.5, None, verbose=False)
            data = raw.get_data()

            for start_sec, lbl in sorted(window_labels.items()):
                s = int(round(start_sec * sfreq))
                e = s + T
                if e > data.shape[1] or s < 0:
                    continue
                seg = data[:, s:e]
                if seg.shape[1] != T:
                    continue
                mu, std = seg.mean(1, keepdims=True), seg.std(1, keepdims=True)
                std = np.maximum(std, 1e-8)
                segments.append(((seg - mu) / std).astype(np.float16))
                labels.append(label_remap[lbl])
                groups.append(sid)
        except Exception as e:
            print(f"    skip {ef.name}: {e}")

    X, y, g = np.stack(segments), np.array(labels, dtype=np.int64), np.array(groups, dtype=np.int64)
    print(f"  TUEV: {X.shape}, classes={np.bincount(y)}, subjects={len(subj_map)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, groups=g)
    return X.astype(np.float32), y, g


def load_tusl(sfreq=200, seg_sec=10):
    """Load TUH Slowing → X(N,19,T), y(N,), groups(N,). Binary: bckg=0, slow=1.
    Uses ALL annotators to maximize data. Deduplicates by (edf, start, label)."""
    tag = f"tusl_{sfreq}hz_{seg_sec}s"
    cache_path = CACHE / f"{tag}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[cache] {tag}: X={d['X'].shape} y={np.bincount(d['y'])} subjects={len(np.unique(d['groups']))}")
        return d["X"].astype(np.float32), d["y"], d["groups"]

    import mne; mne.set_log_level("ERROR")

    tusl_dir = DATA / "tusl"
    T = int(sfreq * seg_sec)
    _lbl_map = {"bckg": 0, "slow": 1}
    segments, labels, groups = [], [], []
    subj_map = {}

    edfs = sorted(tusl_dir.rglob("*.edf"))
    print(f"  TUSL: {len(edfs)} EDF files")

    for ef in edfs:
        subj_str = ef.parts[len(tusl_dir.parts)]
        if subj_str not in subj_map:
            subj_map[subj_str] = len(subj_map)
        sid = subj_map[subj_str]

        # Collect annotations from ALL annotator .tse files, deduplicate by (start, label)
        seen = set()
        ann = []
        for tse_path in sorted(ef.parent.glob(ef.stem + "*.tse")):
            with open(tse_path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("version"):
                        continue
                    parts = line.split()
                    if len(parts) >= 3 and parts[2] in _lbl_map:
                        key = (float(parts[0]), _lbl_map[parts[2]])
                        if key not in seen:
                            seen.add(key)
                            ann.append((float(parts[0]), float(parts[1]), _lbl_map[parts[2]]))

        if not ann:
            continue

        try:
            raw = mne.io.read_raw_edf(str(ef), preload=True, verbose=False)
            ch_map = {}
            for ch in raw.ch_names:
                canon = _norm_ch(ch)
                if canon and canon in CH19 and canon not in ch_map.values():
                    ch_map[ch] = canon
            if len(ch_map) < 19:
                continue
            raw.rename_channels(ch_map)
            raw.pick_channels(CH19, ordered=True)
            raw.resample(sfreq)
            raw.filter(0.5, None, verbose=False)
            data = raw.get_data()

            for start, end, lbl in ann:
                s = int(round(start * sfreq))
                e = s + T
                if e > data.shape[1] or s < 0:
                    continue
                seg = data[:, s:e]
                if seg.shape[1] != T:
                    continue
                mu, std = seg.mean(1, keepdims=True), seg.std(1, keepdims=True)
                std = np.maximum(std, 1e-8)
                segments.append(((seg - mu) / std).astype(np.float16))
                labels.append(lbl)
                groups.append(sid)
        except Exception as e:
            print(f"    skip {ef.name}: {e}")

    X, y, g = np.stack(segments), np.array(labels, dtype=np.int64), np.array(groups, dtype=np.int64)
    print(f"  TUSL: {X.shape}, classes={np.bincount(y)}, subjects={len(subj_map)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, groups=g)
    return X.astype(np.float32), y, g


# Simplified: majority-vote across channels per 1s window for segment-level label
_TUAR_LABELS = {"eyem": 0, "chew": 1, "musc": 2, "elpp": 3, "bckg": 4}

def load_tuar(sfreq=200, seg_sec=1):
    """Load TUH Artifact → X(N,19,T), y(N,), groups(N,). 5 classes: eyem/chew/musc/elpp/bckg."""
    tag = f"tuar_{sfreq}hz_{seg_sec}s"
    cache_path = CACHE / f"{tag}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[cache] {tag}: X={d['X'].shape} y={np.bincount(d['y'])} subjects={len(np.unique(d['groups']))}")
        return d["X"].astype(np.float32), d["y"], d["groups"]

    import mne; mne.set_log_level("ERROR")
    from collections import Counter

    tuar_dir = DATA / "tuar"
    T = int(sfreq * seg_sec)
    segments, labels, groups = [], [], []
    subj_map = {}

    edfs = sorted(tuar_dir.glob("*.edf"))
    print(f"  TUAR: {len(edfs)} EDF files")

    for ef in edfs:
        subj_str = ef.stem.split("_s")[0]
        if subj_str not in subj_map:
            subj_map[subj_str] = len(subj_map)
        sid = subj_map[subj_str]

        csv_path = ef.with_suffix(".csv")
        if not csv_path.exists():
            continue

        # Parse CSV: aggregate labels per 1s window using majority vote
        window_votes = {}
        with open(csv_path) as f:
            for line in f:
                if line.startswith("#") or line.startswith("channel"):
                    continue
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                start_t, end_t = float(parts[1]), float(parts[2])
                raw_lbl = parts[3].strip()
                # Map compound labels to primary
                if raw_lbl in _TUAR_LABELS:
                    lbl = _TUAR_LABELS[raw_lbl]
                elif "_" in raw_lbl:
                    primary = raw_lbl.split("_")[0]
                    lbl = _TUAR_LABELS.get(primary, None)
                else:
                    lbl = None
                if lbl is None:
                    continue
                # Vote per 1s window
                for ws in range(int(start_t), int(end_t)):
                    if ws not in window_votes:
                        window_votes[ws] = Counter()
                    window_votes[ws][lbl] += 1

        if not window_votes:
            continue

        try:
            raw = mne.io.read_raw_edf(str(ef), preload=True, verbose=False)
            ch_map = {}
            for ch in raw.ch_names:
                canon = _norm_ch(ch)
                if canon and canon in CH19 and canon not in ch_map.values():
                    ch_map[ch] = canon
            if len(ch_map) < 19:
                continue
            raw.rename_channels(ch_map)
            raw.pick_channels(CH19, ordered=True)
            raw.resample(sfreq)
            raw.filter(0.5, None, verbose=False)
            data = raw.get_data()

            for ws, votes in sorted(window_votes.items()):
                s = int(ws * sfreq)
                e = s + T
                if e > data.shape[1] or s < 0:
                    continue
                seg = data[:, s:e]
                if seg.shape[1] != T:
                    continue
                lbl = votes.most_common(1)[0][0]
                mu, std = seg.mean(1, keepdims=True), seg.std(1, keepdims=True)
                std = np.maximum(std, 1e-8)
                segments.append(((seg - mu) / std).astype(np.float16))
                labels.append(lbl)
                groups.append(sid)
        except Exception as e:
            print(f"    skip {ef.name}: {e}")

    X, y, g = np.stack(segments), np.array(labels, dtype=np.int64), np.array(groups, dtype=np.int64)
    print(f"  TUAR: {X.shape}, classes={np.bincount(y)}, subjects={len(subj_map)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, groups=g)
    return X.astype(np.float32), y, g


def get_coords(ch, montage="standard_1005"):
    mp = {k.upper(): v for k, v in mne.channels.make_standard_montage(montage).get_positions()["ch_pos"].items()}
    al = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
    co = []
    for c in ch:
        k = al.get(c.upper(), c.upper()); v = mp.get(k); co.append(v if v is not None else [0.,0.,0.])
    co = np.array(co, float); n = np.linalg.norm(co, axis=1, keepdims=True); n[n==0]=1; return co/n

_coords = get_coords(CH19)


def convert_one(src, dst_path, sf, dl):
    """Convert one _cache npz <src> -> standardized npz at dst_path (keep native sf, store meta)."""
    p = C + src + ".npz"
    if not os.path.exists(p):
        print("SKIP", dst_path, "(missing", src + ")", flush=True); return False
    d = np.load(p); X, y, g = d["X"], d["y"], d["groups"]
    if len(X) > 5000:
        ii = np.sort(np.random.default_rng(42).choice(len(X), 5000, replace=False)); X, y, g = X[ii], y[ii], g[ii]
    X = np.ascontiguousarray(X.astype(np.float16))                 # keep native rate; adapters resample
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    np.savez(dst_path, X=X, y=y.astype(np.int64), groups=g, coords=_coords.astype(np.float32),
             ch_names=np.array(CH19), sf=np.int64(sf), default_len=np.float32(dl))
    print(os.path.basename(dst_path), X.shape, "sf", sf, "cls", np.bincount(y.astype(int)).tolist(),
          "subj", len(np.unique(g)), flush=True); return True


# (loader, kwargs, dst name, native sf, default window seconds) -- as in regenerate_cache.py + nb_tuh_convert.py
SRCS = [("load_tuab", dict(sfreq=250, seg_sec=10), "tuab_250hz_10s", "tuab", 250, 10.0),
        ("load_tuar", dict(sfreq=250, seg_sec=5), "tuar_250hz_5s", "tuar", 250, 5.0),
        ("load_tuev", dict(sfreq=250, seg_sec=5), "tuev_250hz_5s", "tuev", 250, 5.0),
        ("load_tusl", dict(sfreq=256, seg_sec=10), "tusl_256hz_10s", "tusl", 256, 10.0)]


def main():
    global DATA, CACHE, C
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma list of tuab,tuar,tuev,tusl")
    a = ap.parse_args()
    DATA = Path(a.raw); CACHE = Path(a.out) / "_intermediate"; CACHE.mkdir(parents=True, exist_ok=True); C = str(CACHE) + "/"
    for fn, kw, src, dst, sf, dl in SRCS:
        if a.only and dst not in a.only.split(","): continue
        globals()[fn](**kw)
        convert_one(src, os.path.join(a.out, dst + ".npz"), sf, dl)


if __name__ == "__main__":
    main()

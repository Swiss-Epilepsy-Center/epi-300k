"""Extract TUSZ (TUH EEG Seizure Corpus v2.0.6) -> standardized cache250/tusz.npz.

Walks the downloaded edf/ tree, parses each .csv_bi binary seizure annotation, windows
each recording into 12s clips (Stanford DCRNN convention), labels seiz/bckg by overlap,
and BALANCES the classes (seizures are rare). Uses the 19 standard 10-20 REFERENTIAL
channels (EEG FP1-REF ...), NOT the TCP bipolar montage -> compatible with our geometric
PE and REVE. Subject groups = TUH patient id. Direct to cache250 (no _cache round-trip).

  python -m evaluation.data.tusz --raw <tusz v2.0.6 edf dir> --out <cache dir>/tusz.npz
Unchanged from the extraction used for the paper (paths made arguments).
"""
import os, glob, argparse, numpy as np, mne
mne.set_log_level("ERROR")
CH19 = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]
_ALIAS = {"T1":"T3","T2":"T4","T7":"T3","T8":"T4","P7":"T5","P8":"T6"}
_CASE = {c.upper(): c for c in CH19}

def _norm_ch(raw_name):
    s = raw_name.replace("EEG ", "").split("-")[0].strip().strip(".").upper()
    return _CASE.get(_ALIAS.get(s, s), None)

def get_coords(ch, montage="standard_1005"):
    mp = {k.upper(): v for k, v in mne.channels.make_standard_montage(montage).get_positions()["ch_pos"].items()}
    al = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
    co = [mp.get(al.get(c.upper(), c.upper()), [0., 0., 0.]) for c in ch]
    co = np.array(co, float); n = np.linalg.norm(co, axis=1, keepdims=True); n[n == 0] = 1; return co / n

def parse_csv_bi(p):
    sz = []
    for line in open(p):
        if line.startswith("#") or line.startswith("channel"): continue
        f = line.strip().split(",")
        if len(f) >= 4 and f[3] == "seiz":
            try: sz.append((float(f[1]), float(f[2])))
            except ValueError: pass
    return sz

SF = 250
TARGET_PER_CLASS = 2500                      # balanced binary; stop once both reached

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True, help="TUSZ v2.0.6 edf/ tree"); ap.add_argument("--seg", type=int, default=12); ap.add_argument("--out", required=True)
    a = ap.parse_args(); seg = a.seg; T = SF * seg; out = a.out; ROOT = a.raw; SEG = seg   # seg is reused in the loop
    edfs = sorted(glob.glob(f"{ROOT}/**/*.edf", recursive=True))
    print("found", len(edfs), "edf", flush=True)
    rng = np.random.default_rng(0); rng.shuffle(edfs)        # patient-mixed order
    sz_segs, sz_grp, bk_segs, bk_grp = [], [], [], []
    subj_map = {}; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for k, ef in enumerate(edfs):
        if len(sz_segs) >= TARGET_PER_CLASS and len(bk_segs) >= TARGET_PER_CLASS: break
        csv = ef[:-4] + ".csv_bi"
        if not os.path.exists(csv): continue
        pid = next((p for p in ef.split("/") if p.startswith("aaaaa")), os.path.basename(ef)[:8])
        sid = subj_map.setdefault(pid, len(subj_map))
        try:
            raw = mne.io.read_raw_edf(ef, preload=True, verbose=False)
            cmap = {}
            for ch in raw.ch_names:
                c = _norm_ch(ch)
                if c and c in CH19 and c not in cmap.values(): cmap[ch] = c
            if len(cmap) < 19: continue
            raw.rename_channels(cmap); raw.pick_channels(CH19, ordered=True)
            raw.resample(SF); raw.filter(0.5, None, verbose=False)
            data = raw.get_data(); n = data.shape[1]; sz = parse_csv_bi(csv)
        except Exception as e:
            if k < 5: print("skip", os.path.basename(ef), repr(e)[:60], flush=True); continue
            continue
        for s0 in range(0, n - T, T):
            a, b = s0 / SF, (s0 + T) / SF
            seg = data[:, s0:s0 + T]; mu, sd = seg.mean(1, keepdims=True), np.maximum(seg.std(1, keepdims=True), 1e-8)
            seg = ((seg - mu) / sd).astype(np.float16)
            if any(ss < b and se > a for ss, se in sz):
                if len(sz_segs) < TARGET_PER_CLASS: sz_segs.append(seg); sz_grp.append(sid)
            elif len(bk_segs) < TARGET_PER_CLASS * 2:          # keep a buffer to balance
                bk_segs.append(seg); bk_grp.append(sid)
        if k % 200 == 0: print(f"  {k}/{len(edfs)} edf, seiz={len(sz_segs)} bckg={len(bk_segs)} subj={len(subj_map)}", flush=True)
    nb = min(len(sz_segs), len(bk_segs))                       # balance
    bi = np.random.default_rng(1).choice(len(bk_segs), nb, replace=False)
    X = np.stack(sz_segs[:nb] + [bk_segs[i] for i in bi])
    y = np.array([1] * nb + [0] * nb, dtype=np.int64)
    g = np.array(sz_grp[:nb] + [bk_grp[i] for i in bi], dtype=np.int64)
    coords = get_coords(CH19)
    np.savez(out, X=X, y=y, groups=g, coords=coords.astype(np.float32), ch_names=np.array(CH19),
             sf=np.int64(SF), default_len=np.float32(SEG))
    print("SAVED", out, X.shape, "seg", SEG, "cls", np.bincount(y).tolist(), "subj", len(np.unique(g)), flush=True)

if __name__ == "__main__":
    main()

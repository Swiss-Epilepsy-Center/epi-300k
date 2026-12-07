"""Sixteen NeuralBench-EEG v1.0 tasks -> standardized benchmark cache (one npz per task).
Unchanged from the extraction used for the paper (plus --download). Requires neuralbench, neuralset and neuralfetch 0.2.2,
the versions the paper's cache was built with (later versions change some studies' recordings).

  python -m evaluation.data.neuralbench --task parkinsons --download --out <cache dir>/parkinsons.npz
The paper's 16 tasks: cvep dementia depression lrp mental_arith mental_imagery mental_workload mmn
motor_exec n170 n2pc n400 p3 parkinsons schizophrenia ssvep (defaults: --cap 5000 --freq 250).
"""
import sys, argparse, numpy as np, mne
import neuralbench.config_manager as cm
import neuralset as ns
from torch.utils.data import DataLoader

TASKS = {
 "schizophrenia": dict(study="Albrecht2019Increased", trigger="Eeg", field="diagnosis", start=0.0, dur=5.0, stride=5.0),
 "parkinsons":    dict(study="Singh2021Timing",        trigger="Eeg", field="diagnosis", start=0.0, dur=5.0, stride=5.0),
 "n170":          dict(study="Kappenman2021ErpN170",   trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
 "p3":            dict(study="Schreuder2010New",        trigger="Stimulus", field="code", start=0.0, dur=1.0, stride=None),
"n2pc":          dict(study="Kappenman2021ErpN2pc",   trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
"pathology":      dict(study="Lopez2017Tuab",          trigger="Eeg", field="label", start=0.0, dur=5.0, stride=5.0),
 "motor_imagery":  dict(study="Stieger2021Continuous",   trigger="Stimulus", field="code", start=0.0, dur=4.0, stride=None),
 "mental_imagery": dict(study="Scherer2015Individually", trigger="Stimulus", field="code", start=3.0, dur=4.0, stride=None),  # imagery is t=3-7s post-cue, NOT 0-4s baseline
"n400":          dict(study="Kappenman2021ErpN400",   trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
 "ssvep":         dict(study="Wang2017Benchmark",       trigger="Stimulus", field="code", start=0.0, dur=4.0, stride=None),
 "seizure":       dict(study="Dan2023Bids",             trigger="Eeg", field="state", start=0.0, dur=10.0, stride=10.0),
"sex":           dict(study="Shirazi2024Hbn", trigger="Eeg", field="sex", start=0.0, dur=2.0, stride=2.0, montage="GSN-HydroCel-128"),
"ern":           dict(study="Kappenman2021ErpErn",   trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
 "lrp":           dict(study="Kappenman2021ErpLrp",   trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
 "cvep":          dict(study="Thielen2021From",       trigger="Stimulus", field="code", start=0.0, dur=3.0, stride=None),  # one 2.1s Gold cycle + integer margin
 "motor_exec":    dict(study="Srisrisawang2024Simultaneous", trigger="Stimulus", field="code", start=0.0, dur=3.0, stride=None),
 "dementia":      dict(study="Miltiadous2023Dice",    trigger="Eeg", field="diagnosis", start=0.0, dur=5.0, stride=5.0),
 "depression":    dict(study="Mumtaz2018Machine",     trigger="Eeg", field="diagnosis", start=0.0, dur=5.0, stride=5.0),
 "mental_arith":  dict(study="Zyma2019Electroencephalograms", trigger="Eeg", field="task", start=0.0, dur=5.0, stride=5.0),
 "mental_workload": dict(study="Hinss2023Open",       trigger="Eeg", field="task", start=0.0, dur=5.0, stride=5.0, label_filter=["MATBeasy","MATBmed","MATBdiff"]),  # 3-class MATB only (NeuralBench), not all 8 tasks
 "sleep_arousal": dict(study="Ghassemi2018You",       trigger="Eeg", field="label", start=0.0, dur=15.0, stride=15.0),
"word":          dict(study="Nieuwland2018Large", trigger="Word", field=None, start=0.0, dur=3.0, stride=None, target_type="spacy"),
 "sentence":      dict(study="Hollenstein2018Zuco", trigger="Sentence", field=None, start=0.0, dur=3.0, stride=None, target_type="hf_text", montage="GSN-HydroCel-128"),
 "mmn":           dict(study="Kappenman2021ErpMmn",    trigger="Stimulus", field="description", start=0.0, dur=1.0, stride=None),
}

def get_coords(ch_names, montage="standard_1005"):
    mont = mne.channels.make_standard_montage(montage)
    mp = {k.upper(): v for k, v in mont.get_positions()["ch_pos"].items()}
    alias = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}
    coords = []
    for c in ch_names:
        k = c.upper().replace("EEG ","").replace("-REF","").replace("-LE","").strip()
        k = alias.get(k, k); v = mp.get(k)
        coords.append(v if v is not None else [0.,0.,0.])
    coords = np.array(coords, float); n = np.linalg.norm(coords, axis=1, keepdims=True); n[n==0] = 1
    return coords / n

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True)
    ap.add_argument("--cap", type=int, default=5000); ap.add_argument("--freq", type=float, default=250.0); ap.add_argument("--max-rec", type=int, default=0); ap.add_argument("--max-seg", type=int, default=8000); ap.add_argument("--dur", type=float, default=0.0, help="override TASKS dur (length sweep)"); ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true", help="download the study first (neuralfetch)")
    a = ap.parse_args(); t = dict(TASKS[a.task])
    if a.dur > 0:                                            # length-sweep override
        t["dur"] = a.dur
        if t.get("stride"): t["stride"] = a.dur              # continuous: keep non-overlapping
    print(f"[extract] {a.task} study={t['study']} DATA_DIR={cm.DATA_DIR}", flush=True)
    st = ns.Study(name=t["study"], path=cm.DATA_DIR)
    if a.download:
        import os, shutil
        try: st.download()
        except FileNotFoundError as e: print("download finalize:", e, flush=True)   # 0.2.2 fails moving temp/ -> download/
        tmp, dl = os.path.join(cm.DATA_DIR, t["study"], "temp"), os.path.join(cm.DATA_DIR, t["study"], "download")
        if os.path.isdir(tmp):                               # neuralfetch 0.2.2 can leave finished files in temp/
            os.makedirs(dl, exist_ok=True)
            for f in os.listdir(tmp): shutil.move(os.path.join(tmp, f), os.path.join(dl, f))
            os.rmdir(tmp)
    ev = st.run()
    if a.max_rec and "subject" in ev.columns:
        subs = ev["subject"].dropna().unique()
        keep = set(np.random.default_rng(0).choice(subs, min(a.max_rec, len(subs)), replace=False))
        ev = ev[ev["subject"].isin(keep)]; print("limited to", len(keep), "subjects", flush=True)
    lf = t.get("label_filter")                              # restrict to a label subset (e.g. MATB-only for workload)
    if lf and t["field"] in ev.columns:
        n0 = len(ev); ev = ev[ev[t["field"]].isin(lf)]; print(f"label_filter {t['field']} {lf}: {n0}->{len(ev)} events", flush=True)
    neuro = ns.extractors.EegExtractor(frequency=a.freq, filter=[0.1,75.0], notch_filter=[50.0,60.0],
                                       picks=["eeg"], scaler="RobustScaler", clamp=20.0)
    try: neuro.infra.cluster = None
    except Exception as e: print("infra", e, flush=True)
    neuro.prepare(ev); ch = list(neuro._channels); print("channels:", len(ch), ch[:8], flush=True)
    tt = t.get("target_type", "label")
    if tt == "spacy":
        target = ns.extractors.SpacyEmbedding(model_name="en_core_web_lg", event_types=t["trigger"])
    elif tt == "hf_text":
        target = ns.extractors.HuggingFaceText(model_name="gpt2", event_types=t["trigger"])
    else:
        target = ns.extractors.LabelEncoder(event_types=t["trigger"], event_field=t["field"], return_one_hot=False, aggregation="trigger")
    subj = ns.extractors.LabelEncoder(event_types=t["trigger"], event_field="subject", return_one_hot=False, aggregation="first")
    kw = dict(start=t["start"], duration=t["dur"], trigger_query=f'type in ["{t["trigger"]}"]',
              extractors=dict(neuro=neuro, target=target, subject_id=subj))
    if t["stride"]: kw["stride"] = t["stride"]
    seg = ns.dataloader.Segmenter(**kw)
    ds = seg.apply(ev); ds.prepare(); print("n_segments:", len(ds), flush=True)
    collate = ds.collate_fn
    if a.max_seg and len(ds) > a.max_seg:
        from torch.utils.data import Subset
        ds = Subset(ds, np.random.default_rng(1).choice(len(ds), a.max_seg, replace=False).tolist())
        print("subsampled to", a.max_seg, "segments", flush=True)
    dl = DataLoader(ds, batch_size=128, collate_fn=collate, num_workers=8)
    Xs, ys, gs = [], [], []; first = True
    for b in dl:
        if first:
            for k in ["neuro", "target", "subject_id"]:
                try: print("  ", k, tuple(np.asarray(b.data[k]).shape), flush=True)
                except Exception as e: print("  ", k, "ERR", e, flush=True)
            first = False
        Xs.append(np.asarray(b.data["neuro"], dtype=np.float16))
        yy = np.asarray(b.data["target"]); ys.append(yy.reshape(len(yy), -1))
        gs.append(np.asarray(b.data["subject_id"]).reshape(-1))
    X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs)
    REG = tt != "label"
    if not REG:
        y = y.argmax(1) if (y.ndim == 2 and y.shape[1] > 1) else y.reshape(-1)
    coords = get_coords(ch, t.get("montage", "standard_1005"))
    print("RAW X", X.shape, "TARGET", y.shape, "reg" if REG else np.bincount(y.astype(int)).tolist(),
          "n_subj", len(np.unique(g)), "coords_valid", int((np.linalg.norm(coords, axis=1) > 0.5).sum()), "/", len(ch), flush=True)
    if a.cap and len(X) > a.cap:
        rng = np.random.default_rng(42); idx = np.sort(rng.choice(len(X), a.cap, replace=False)); X, y, g = X[idx], y[idx], g[idx]
    np.savez(a.out, X=X, y=(y.astype(np.float32) if REG else y.astype(np.int64)), groups=g, coords=coords.astype(np.float32), ch_names=np.array(ch),
             sf=np.int64(round(a.freq)), default_len=np.float32(t["dur"]))
    print("SAVED", a.out, X.shape, flush=True)

if __name__ == "__main__":
    main()

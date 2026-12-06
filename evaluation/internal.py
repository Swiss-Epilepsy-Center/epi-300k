"""Internal clinical benchmark (paper Table 2, lower block; Supplement S11): nine tasks from routine
clinical annotations at the Swiss Epilepsy Center, 10,128 patients held out from pretraining. The data
are patient recordings and are not released; this script documents the exact protocol.

Same probe as the public benchmark (evaluation.probe: patient-grouped StratifiedGroupKFold(5) x 5 seeds,
StandardScaler + logistic regression, balanced accuracy + macro one-vs-rest AUROC/AUPRC).

Data layout: <root>/<super>/<class>/{data.npy, pid.npy, meta.json}
      data.npy (n, 8, 7500) float32 = 6 regional + EOG + ECG channels x 30 s @250 Hz (raw headerless,
               shape/dtype in meta.json); pid.npy (n,) patient id = CV grouping key

Verbatim from epi_paper/internal_validation/internal_eval.py; the encoder goes through epi_eeg.
"""
import os, json, argparse, time, numpy as np, warnings; warnings.filterwarnings('ignore')
from .probe import probe

ROOT = None

SLEEP = ['n1', 'n2', 'n3', 'rem', 'wake']
ARTIFACT_CLS = ['artifact', 'eeg_check', 'ekg', 'electrode', 'format', 'impedance', 'print', 'test']
CLINICAL_CLS = ['arousal', 'discharge', 'hyperventilation', 'myoclonus', 'other_clinical', 'seizure', 'spike']

# task -> (list of (class, label) ) ; class names are unique across supercategories here
TASKS = {
    'sleep_staging':       [(c, i) for i, c in enumerate(SLEEP)],
    'seizure_vs_wake':     [('wake', 0), ('seizure', 1)],
    'seizure_vs_sleep':    [(c, 0) for c in ['n1', 'n2', 'n3', 'rem']] + [('seizure', 1)],
    'seizure_vs_spike':    [('spike', 0), ('seizure', 1)],
    'spike_vs_wake':       [('wake', 0), ('spike', 1)],
    'artifact_vs_wake':    [(c, 0) for c in ['wake']] + [(c, 1) for c in ARTIFACT_CLS],
    'seizure_vs_artifact': [(c, 0) for c in ARTIFACT_CLS] + [('seizure', 1)],
    'artifact_type':       [(c, i) for i, c in enumerate(ARTIFACT_CLS)],
    'clinical_multiclass': [(c, i) for i, c in enumerate(CLINICAL_CLS)],
}


def scan():
    """class -> (data_path, pid_path, n)"""
    out = {}
    for sup in sorted(os.listdir(ROOT)):
        sd = f'{ROOT}/{sup}'
        if not os.path.isdir(sd): continue
        for cls in sorted(os.listdir(sd)):
            d = f'{sd}/{cls}'
            if os.path.exists(f'{d}/data.npy'):
                m = json.load(open(f'{d}/meta.json'))
                # NB: despite the .npy extension these are RAW headerless float32
                # binaries -- meta.json's shape/dtype IS the header. Use np.memmap.
                out[cls] = (f'{d}/data.npy', f'{d}/pid.npy', int(m['n_samples']),
                            tuple(m['shape']), m.get('dtype', 'float32'))
    return out


def stream_embed(reg, needed, cap_per_class, model, bs=64, chans=''):
    """Embed class-by-class DIRECTLY from the memmap in batches.

    RAM stays ~constant (one batch) instead of holding the whole 12 GB pool, so
    several models can run concurrently on one node.
    """
    Es, C, P = [], [], []
    rng = np.random.default_rng(0)
    for cls in sorted(needed):
        if cls not in reg:
            print(f'  !! missing class {cls}'); continue
        dp, pp, n, shp, dt = reg[cls]
        A = np.memmap(dp, dtype=np.dtype(dt), mode='r', shape=(n,) + shp)
        pid = np.load(pp, allow_pickle=True)
        idx = np.arange(len(A))
        if cap_per_class and len(idx) > cap_per_class:
            idx = np.sort(rng.choice(idx, cap_per_class, False))
        sel = [int(v) for v in chans.split(',')] if chans else None
        for i in range(0, len(idx), bs):
            chunk = np.ascontiguousarray(A[idx[i:i + bs]])          # one batch only
            if sel is not None: chunk = np.ascontiguousarray(chunk[:, sel])
            Es.append(model.embed_regions(chunk, batch_size=bs))           # first 6 channels = scalp regions
            del chunk
        C += [cls] * len(idx); P.append(pid[idx])
    return np.concatenate(Es), np.array(C), np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='val_data_grouped directory')
    ap.add_argument('--weights', default='epi-300k', help='epi-250k | epi-300k | local folder')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--cap', type=int, default=0, help='cap windows per class (0=all)')
    ap.add_argument('--channels', default='', help="e.g. '0,1,2,3,4,5' to drop EOG/ECG and match REVE's 6 scalp regions")
    a = ap.parse_args()

    global ROOT; ROOT = a.root
    reg = scan()
    needed = sorted({c for t in TASKS.values() for c, _ in t})
    print(f'classes available={len(reg)}  needed={len(needed)}', flush=True)

    from epi_eeg import load_model
    model = load_model(a.weights)
    t0 = time.time()
    E, C, P = stream_embed(reg, needed, a.cap, model, chans=a.channels)
    print(f'embedded {E.shape}  patients={len(np.unique(P))}  in {time.time()-t0:.0f}s', flush=True)

    res = {}
    for name, spec in TASKS.items():
        lab = {c: l for c, l in spec}
        m = np.isin(C, list(lab))
        if m.sum() < 100: print(f'{name}: too few'); continue
        y = np.array([lab[c] for c in C[m]])
        g = P[m]; F = E[m]
        if len(np.unique(y)) < 2: continue
        r = probe(F, y, g, return_metrics=True, seeds=a.seeds)
        r = dict(r) if isinstance(r, dict) else {'full': r}
        r.update(n=int(m.sum()), n_cls=int(len(np.unique(y))), n_pat=int(len(np.unique(g))))
        res[name] = r
        print(f'{name:22s} bAcc={r.get("bacc",0):.4f} AUROC={r.get("auroc",float("nan")):.4f} '
              f'n={r["n"]} cls={r["n_cls"]} pat={r["n_pat"]}', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('WROTE', a.out, flush=True)


if __name__ == '__main__':
    main()

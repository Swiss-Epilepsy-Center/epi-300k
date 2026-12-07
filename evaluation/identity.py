"""Patient-identity audit (paper Supplement S9): FMScope diagnostics of Lin, Wu and Jung (2026),
https://github.com/Jimmy110101013/fmscope (MIT), run unmodified on the frozen embeddings of the
benchmark cache, same electrode set as the main benchmark.

  git clone https://github.com/Jimmy110101013/fmscope && export PYTHONPATH=$PYTHONPATH:$PWD/fmscope
  python -m evaluation.identity --cache <cache dir> --only tusz,mental_arith,depression --models ci,reve

Unchanged from the audit script used for the paper; the EPI extractor goes through epi_eeg.
"""
import argparse, json
from pathlib import Path
import numpy as np
from .adapters import shared_channels, load_reve, reve_embed, reve_positions


class CIExtractor:
    """(B,C,T) -> (B,D): per-channel encode (real coords) then mean over channels,
    EXACTLY the benchmark deployment embedding (ci_embed_all + mean)."""
    def __init__(self, model, coords, sf=250):
        self.m = model; self.coords = np.asarray(coords, dtype=np.float32)
        self.embed_dim = int(model.final_dim); self.sf = int(sf)
    def __call__(self, x):
        x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        x = np.ascontiguousarray(x.astype(np.float32))
        if abs(self.sf - 250.0) > 1e-6:            # pretrained @250Hz, crops/pads in SAMPLES, so an
            from scipy.signal import resample_poly  # off-rate cache warps frequency (tusl is 256).
            x = resample_poly(x, 250, self.sf, axis=-1).astype(np.float32)  # ReveExtractor already
        return self.m.embed_electrodes(x, self.coords, batch_size=24, pool=False).mean(1)  # handles this via sf_in


class ReveExtractor:
    embed_dim = 512
    def __init__(self, model, pos, sf):
        self.model = model; self.pos = pos; self.sf = int(sf)
    def __call__(self, x):
        x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return reve_embed(self.model, self.pos, np.ascontiguousarray(x.astype(np.float32)), sf_in=self.sf)


def build_cohort(X, g, y, sfreq):
    """cache250 windows -> InMemoryCohort: one recording per contiguous (subject,label)
    group (windows emitted recording-by-recording, as audit_cell's pooling expects)."""
    from fmscope.data.adapters import InMemoryCohort
    sub = np.unique(g); smap = {s: i for i, s in enumerate(sub)}
    gi = np.array([smap[s] for s in g], dtype=int)
    order = np.lexsort((y, gi))                                   # sort by subject, then label -> contiguous
    Xo, go, yo = X[order], gi[order], y[order]
    recs = []; start = 0
    for i in range(1, len(go) + 1):
        if i == len(go) or go[i] != go[start] or yo[i] != yo[start]:
            recs.append((int(go[start]), int(yo[start]), np.ascontiguousarray(Xo[start:i])))
            start = i
    return InMemoryCohort(recs, n_channels=int(X.shape[1]), sfreq=float(sfreq))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--only", required=True)
    ap.add_argument("--models", default="ci,reve")
    ap.add_argument("--weights", default="epi-300k", help="epi-250k | epi-300k | local folder")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from fmscope.verdict.audit import audit_cell, AuditConfig
    from epi_eeg import load_model
    models = args.models.split(",")
    ci_m = load_model(args.weights) if "ci" in models else None
    reve_m = reve_pb = None
    if "reve" in models:
        reve_m, reve_pb = load_reve()
    rows = {}
    hdr = f"{'cell':24s} {'subj_frac':>9} {'excess_subj':>11} {'lin_pre':>7} {'lin_post':>8} {'mlp_resid':>9} {'d_erase':>8} {'interp':>6}"
    print(hdr, flush=True)
    for name in args.only.split(","):
        npz = f"{args.cache}/{name}.npz"
        if not Path(npz).exists():
            print(f"{name}: npz missing, skip"); continue
        d = np.load(npz, allow_pickle=True)
        X, y, g = d["X"], d["y"].astype(int), d["groups"]
        coords = d["coords"]; ch = [str(c) for c in d["ch_names"]]
        sf = int(d["sf"]) if "sf" in d.files else 250
        sh = shared_channels(coords, ch)
        if len(sh) < 8:
            print(f"{name}: <8 shared ch, skip"); continue
        X = np.ascontiguousarray(X[:, sh]); coords = coords[sh]; ch = [ch[i] for i in sh]
        wsub = any(len(np.unique(y[g == s])) > 1 for s in np.unique(g))   # within-subject vs trait
        layout = "W,C" if wsub else "T,C"
        cohort = build_cohort(X, g, y, sf)
        for mk in models:
            if mk == "ci":
                ext = CIExtractor(ci_m, coords, sf)
            else:
                pos = reve_positions(ch)
                ext = ReveExtractor(reve_m, pos, sf)
            cfg = AuditConfig(cell_name=f"{name}/{mk}", cell_layout=layout, device="cpu", batch_size=32)
            row = audit_cell(cohort, ext, config=cfg)
            rows[f"{name}/{mk}"] = {k: (v if isinstance(v, (int, float, bool, str)) else str(v)) for k, v in row.items()}
            print(f"{name+'/'+mk:24s} {row['subject_frac']:9.3f} {row['excess_subject_ratio']:10.1f}x "
                  f"{row.get('erasure_subj_ba_linear_pre', float('nan')):7.3f} "
                  f"{row.get('erasure_subj_ba_linear_post', float('nan')):8.3f} "
                  f"{row.get('erasure_subj_ba_mlp_post', float('nan')):9.3f} "
                  f"{row.get('erasure_label_ba_delta', float('nan')):+8.3f} "
                  f"{str(row.get('erasure_interpretable')):>6}", flush=True)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1); print(f"-> {args.out}")


if __name__ == "__main__":
    main()

"""Public 21-task benchmark: any model adapter over every cached task npz. Frozen logistic-regression
probe (patient-grouped 5-fold x 5 seeds), electrode dropout (16/8/4/2/1 random electrodes, 5 draws) and a
window-length sweep (1/2/5/10 s centre crops). Electrode set per task: the channels both EPI and REVE can
place (comparable rows); other comparators use every electrode their own vocabulary resolves.

Verbatim from epi_paper/code/nb_benchmark.py (the script behind the paper's tables, run with --seeds 5),
restricted to the frozen-probe path.

  python -m evaluation.benchmark --model ci --weights epi-300k --cache <cache dir> --out epi300k.json
  python -m evaluation.benchmark --model reve --cache <cache dir> --out reve.json
  python -m evaluation.benchmark --compare epi300k.json reve.json
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
from .probe import probe
from .adapters import build_adapter, shared_channels

CMP_KINDS = ("ci", "reve")     # models compared -> defines the shared apples-to-apples channel set


def eval_one(adapter, npz, ks, lens_s, seeds, default_sf):
    """Evaluate one prepared adapter on one dataset npz. lens_s = length sweep in
    SECONDS (rate-independent); the cache's own sf (npz['sf'] if present) sets the
    sample count. Shared channel set across CMP_KINDS keeps models comparable."""
    d = np.load(npz, allow_pickle=True); X, yraw, g = d["X"], d["y"], d["groups"]
    sf = int(d["sf"]) if "sf" in d.files else default_sf
    y = yraw.astype(int)
    pf = probe
    coords = d["coords"]; ch = [str(c) for c in d["ch_names"]]
    # ci/reve: cross-kind intersection (apples-to-apples). External competitors:
    # their own usable montage (channels their vocab/coords can place) -> comparable to published.
    shared = (sorted(adapter.usable(coords, ch)) if getattr(adapter, "kind", "") not in CMP_KINDS
              else shared_channels(coords, ch, CMP_KINDS))
    if len(shared) < 8:
        return {"incompatible": True, "n": int(len(X)), "n_ch_shared": len(shared),
                "n_cls": int(len(np.unique(y))), "n_subj": int(len(np.unique(g)))}
    X = np.ascontiguousarray(X[:, shared]); coords = coords[shared]; ch = [ch[i] for i in shared]
    C, T = X.shape[1], X.shape[2]
    out = {"n": int(len(X)), "n_ch": int(C), "n_cls": int(len(np.unique(y))),
           "n_subj": int(len(np.unique(g))), "T": int(T), "sf": sf}

    adapter.prepare(X, coords, ch, sf)                                        # encode full montage once
    F = adapter.embed()
    _m = probe(F, y, g, return_metrics=True, seeds=seeds)                     # frozen LogReg: mean + std over seeds*folds + AUROC/AUPRC
    out["full"], out["full_std"] = _m["bacc"], _m["bacc_std"]
    out["auroc"], out["auroc_std"] = _m["auroc"], _m["auroc_std"]
    out["auprc"], out["auprc_std"] = _m["auprc"], _m["auprc_std"]
    out["n_cv"] = _m["n_scores"]
    drop = {}
    for K in ks:
        if K >= C: continue
        drop[K] = float(np.mean([pf(adapter.embed(np.sort(np.random.default_rng(100 + s).choice(C, K, False))), y, g)
                                 for s in range(seeds)]))
    out["dropout"] = drop
    length = {}
    for Ls in lens_s:
        L = int(round(Ls * sf))
        if L > T or Ls < adapter.min_seconds: continue
        st = (T - L) // 2; Xl = np.ascontiguousarray(X[:, :, st:st + L])
        adapter.prepare(Xl, coords, ch, sf)                                   # re-encode cropped window
        length[str(Ls)] = pf(adapter.embed(), y, g)
    out["length"] = length
    return out


def compare(files):
    res = [json.load(open(f)) for f in files]
    names = sorted(set().union(*[r.keys() for r in res]))
    tag = [Path(f).stem.replace("results_", "") for f in files]
    print(f"{'dataset':18s} " + "  ".join(f"{t:>8s}" for t in tag) + "   winner")
    for n in names:
        vals = [r.get(n, {}).get("full") for r in res]
        cells = "  ".join(f"{v:8.3f}" if v is not None else f"{'--':>8s}" for v in vals)
        w = tag[int(np.nanargmax([v if v is not None else -1 for v in vals]))] if any(v is not None for v in vals) else "?"
        print(f"{n:18s} {cells}   {w}")
    for i, t in enumerate(tag):
        vv = [res[i][n]["full"] for n in names if n in res[i] and "full" in res[i][n]]
        print(f"avg[{t}] = {np.mean(vv):.3f} over {len(vv)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs="+", default=None)
    ap.add_argument("--model", choices=["ci", "reve", "biot", "labram", "cbramod", "eegpt", "bendr", "eeg_dino", "neurolm"])
    ap.add_argument("--weights", default="epi-300k", help="ci only: epi-250k | epi-300k | local folder")
    ap.add_argument("--cache", required=False, help="directory of task npz files (evaluation/data/*)")
    ap.add_argument("--out"); ap.add_argument("--only", default=None)
    ap.add_argument("--ks", default="16,8,4,2,1")
    ap.add_argument("--lens", default="1,2,5,10", help="length sweep in SECONDS")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sf", type=int, default=250, help="fallback sample-rate if npz has no 'sf'")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare); return
    ks = [int(k) for k in args.ks.split(",")]; lens_s = [float(l) for l in args.lens.split(",")]
    adapter = build_adapter(args.model, args.weights)
    npzs = sorted(glob.glob(f"{args.cache}/*.npz"))
    only = set(args.only.split(",")) if args.only else None
    results = {}
    for npz in npzs:
        name = Path(npz).stem
        if name.endswith("_200") or "." in name: continue                     # skip rate-check / sidecar files
        if only and name not in only: continue
        try:
            r = eval_one(adapter, npz, ks, lens_s, args.seeds, args.sf)
            results[name] = r
            if r.get("incompatible"):
                tag = "INCOMPAT"
            else:
                tag = (f"full={r['full']:.3f}+-{r.get('full_std',0):.3f}  K1={r['dropout'].get(1, float('nan')):.3f}  "
                       f"ch={r['n_ch']} cls={r['n_cls']} subj={r['n_subj']} sf={r['sf']}")
            print(f"{name:18s} {tag}", flush=True)
        except Exception as e:
            print(f"{name:18s} ERR {repr(e)[:120]}", flush=True)
    if only and args.out and Path(args.out).exists():                         # merge --only datasets into existing json
        prev = json.load(open(args.out)); prev.update(results); results = prev
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)
    good = {k: v for k, v in results.items() if not v.get("incompatible")}
    if good:
        print(f"\n=== {args.model} AVG full-montage over {len(good)} datasets = "
              f"{np.mean([r['full'] for r in good.values()]):.3f} "
              f"(mean per-ds 5-fold std {np.mean([r.get('full_std',0) for r in good.values()]):.3f}) ===", flush=True)


if __name__ == "__main__":
    main()

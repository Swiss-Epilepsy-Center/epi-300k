"""Paper Table 2 (upper block) and the three-arm ablation table from benchmark result files.
Unchanged from the script that built the paper tables.  Usage: SC=<results dir> python -m evaluation.tables

Build the master 21-task model table + the Table-4 three-arm ablation from mt_*.json.

Sources (all produced by evaluation.benchmark, 5 probe seeds, identical pipeline):
    mt_epi300k_s{1,2,3}.json   EPI-300K   (3 pretraining seeds)
    mt_epi250k_s{1,2,3}.json   EPI-250K   (3 pretraining seeds)
    mt_over_s{1,2,3}.json      oversampling arm (3 pretraining seeds)
    mt_{reve,biot,eegpt,labram,cbramod,eeg_dino,neurolm,bendr}.json    released checkpoints

Cells are "bAcc / AUROC". A model that cannot run a dataset is "--" (the benchmark marks
incompatible when fewer than 8 channels of its montage resolve). No zero-padding, no
interpolation.

Two average rows, because they are NOT cross-comparable:
    avg-21  over the 7 montage-flexible models (all 21 tasks)
    avg-11  over all 10 models, on the 11 tasks the fixed-montage models support
"""
import json, os, sys, statistics as st
from scipy import stats

SC = os.environ.get("SC", "results")   # directory holding the mt_*.json files from evaluation.benchmark
FLEX = ["EPI-300K", "EPI-250K", "REVE", "BIOT", "EEGPT", "LaBraM", "CBraMod"]
FIXED = ["EEG-DINO", "NeuroLM", "BENDR"]
ORDER = FLEX + FIXED
SEEDED = {"EPI-300K": "epi300k", "EPI-250K": "epi250k"}
SINGLE = {"REVE": "reve", "BIOT": "biot", "EEGPT": "eegpt", "LaBraM": "labram",
          "CBraMod": "cbramod", "EEG-DINO": "eeg_dino", "NeuroLM": "neurolm", "BENDR": "bendr"}


def load(tag):
    p = f"{SC}/mt_{tag}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def seeds(prefix):
    return [d for d in (load(f"{prefix}_s{i}") for i in (1, 2, 3)) if d]


def cell(d, task, key):
    """None if absent/incompatible."""
    v = d.get(task) if d else None
    if not isinstance(v, dict) or v.get("incompatible"):
        return None
    return v.get(key)


def agg(ds, task, key):
    vs = [c for c in (cell(d, task, key) for d in ds) if c is not None]
    return (st.mean(vs), st.stdev(vs) if len(vs) > 1 else 0.0, len(vs)) if vs else (None, None, 0)


def main():
    data = {m: seeds(SEEDED[m]) for m in SEEDED}
    for m, t in SINGLE.items():
        d = load(t)
        data[m] = [d] if d else []
    missing = [m for m in ORDER if not data.get(m)]
    if missing:
        print(f"!! MISSING model results: {missing}", file=sys.stderr)

    ref = next((d[0] for m in ORDER for d in [data[m]] if d), None)
    tasks = sorted(t for t, v in ref.items() if isinstance(v, dict))

    # which tasks every fixed-montage model can do -> the avg-11 set
    fixed_ok = [t for t in tasks
                if all(cell(data[m][0], t, "full") is not None for m in FIXED if data.get(m))]

    print(f"MASTER TABLE  {len(tasks)} tasks x {len([m for m in ORDER if data.get(m)])} models"
          f"   cells = bAcc / AUROC   '--' = model cannot run that montage")
    print(f"ours = 3-seed means; comparators = single released checkpoint")
    print(f"fixed-montage models support {len(fixed_ok)} tasks: {', '.join(fixed_ok)}\n")

    w = 16
    print(f'{"task":18s}' + "".join(f"{m:>{w}}" for m in ORDER))
    print("-" * (18 + w * len(ORDER)))
    for t in tasks:
        row = f"{t:18s}"
        for m in ORDER:
            b, _, n = agg(data[m], t, "full")
            a, _, _ = agg(data[m], t, "auroc")
            if b is None:
                row += f'{"--":>{w}}'
            else:
                au = f"{a:.3f}".lstrip("0") if a is not None else " n/a"
                row += f"{b:.3f} /{au}".rjust(w)
        print(row)
    print("-" * (18 + w * len(ORDER)))

    for label, tset, models in [("avg-21 (7 flex)", tasks, FLEX),
                                ("avg-11 (all 10)", fixed_ok, ORDER)]:
        row = f"{label:18s}"
        for m in ORDER:
            if m not in models or not data.get(m):
                row += f'{"--":>{w}}'
                continue
            per = []
            for d in data[m]:
                vs = [cell(d, t, "full") for t in tset]
                vs = [v for v in vs if v is not None]
                if vs:
                    per.append(st.mean(vs))
            row += (f"{st.mean(per):.4f}".rjust(w) if per else f'{"--":>{w}}')
        print(row)

    # ---------------- Table 4: three-arm ablation ----------------
    arms = {"base (real only)": seeds("epi250k"), "+ oversampling": seeds("mt_over".replace("mt_", "over")),
            "+ synthetic": seeds("epi300k")}
    arms["+ oversampling"] = [d for d in (load(f"over_s{i}") for i in (1, 2, 3)) if d]
    print(f"\n\nTABLE 4  three-arm ablation, {'/'.join(str(len(v)) for v in arms.values())} pretraining runs per arm")
    print("all arms share architecture, compute, real corpus and every training setting\n")
    T4 = ["tusz", "tuev", "schizophrenia", "tusl", "depression"]
    MET = [("full", "balanced accuracy"), ("auroc", "AUROC"), ("auprc", "average precision")]
    print(f'{"task":16s}{"metric":20s}{"base":>16}{"+oversample":>16}{"+synthetic":>16}'
          f'{"synth-base":>33}{"synth-oversamp":>33}')
    print("P values: Pu = unpaired Welch (primary, main text)   Pp = paired (Supplement S11c)")
    print("-" * 150)

    def pair(a, b, task, key):
        """Returns (delta, P_unpaired, P_paired).

        The paper reports UNPAIRED as primary (Supplement S11c carries the paired analysis):
        the arms share only an initialization and their data streams diverge immediately at
        8x synthetic dose, so pairing by seed index does not remove shared variance. Both are
        emitted here so the two can never silently diverge again.
        """
        va = [cell(d, task, key) for d in a]
        vb = [cell(d, task, key) for d in b]
        va = [v for v in va if v is not None]
        vb = [v for v in vb if v is not None]
        if len(va) < 2 or len(vb) < 2:
            return None, None, None
        n = min(len(va), len(vb))
        d = st.mean(vb) - st.mean(va)
        pu = stats.ttest_ind(vb, va, equal_var=False).pvalue
        pp = stats.ttest_rel(vb[:n], va[:n]).pvalue
        return d, pu, pp

    for t in T4 + ["AVG-21"]:
        for key, mname in MET:
            def arm(v):
                if t != "AVG-21":
                    return agg(v, t, key)
                per = []
                for d in v:
                    vs = [cell(d, x, key) for x in tasks]
                    vs = [q for q in vs if q is not None]
                    if vs:
                        per.append(st.mean(vs))
                return (st.mean(per), st.stdev(per) if len(per) > 1 else 0.0, len(per)) if per else (None, None, 0)
            cells = {k: arm(v) for k, v in arms.items()}
            if all(c[0] is None for c in cells.values()):
                continue
            row = f"{(t if key=='full' else ''):16s}{mname:20s}"
            for k in ["base (real only)", "+ oversampling", "+ synthetic"]:
                m_, s_, n_ = cells[k]
                row += (f"{m_:.3f}+-{s_:.3f}".rjust(16) if m_ is not None else f'{"--":>16}')
            for a, b, lbl in [("base (real only)", "+ synthetic", "synth-base"),
                              ("+ oversampling", "+ synthetic", "synth-oversamp")]:
                if t == "AVG-21":
                    row += f'{"--":>33}'
                    continue
                d, pu, pp = pair(arms[a], arms[b], t, key)
                row += (f"{d:+.3f} (Pu={pu:.3g} Pp={pp:.3g})".rjust(33)
                        if d is not None else f'{"--":>33}')
            print(row)
        print()


def retention():
    """Supplement S17 electrode-dropout table: mean balanced accuracy with K random electrodes divided by mean
    full-montage balanced accuracy, over the tasks that have K < electrodes (ratio of means), averaged over runs."""
    print("\nELECTRODE DROPOUT  % of full-montage balanced accuracy retained (ratio of task means)")
    print(f'{"model":10s}' + "".join(f"{k:>8s}" for k in ("8", "4", "2", "1")))
    for m in FLEX:
        ds = seeds(SEEDED[m]) if m in SEEDED else [d for d in [load(SINGLE[m])] if d]
        if not ds: continue
        row = f"{m:10s}"
        for K in ("8", "4", "2", "1"):
            per = []
            for d in ds:
                ts = [t for t, v in d.items() if isinstance(v, dict) and not v.get("incompatible")
                      and K in {str(k) for k in v.get("dropout", {})}]
                if ts:
                    per.append(st.mean(d[t]["dropout"][K] for t in ts) / st.mean(d[t]["full"] for t in ts))
            row += (f"{100 * st.mean(per):8.1f}" if per else f'{"--":>8}')
        print(row)


if __name__ == "__main__":
    main()
    retention()

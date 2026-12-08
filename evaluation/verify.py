"""Compare a benchmark run against the paper's result file, task by task.

  python -m evaluation.verify runs/mt_epi250k_s1.json                     # reference: results/<same file name>
  python -m evaluation.verify runs/mine.json --ref results/mt_reve.json

For every task in the run: whether the cached data match the paper's (windows, electrodes, classes, subjects,
samples), and the difference in balanced accuracy, AUROC, AUPRC and the largest difference over the electrode-dropout
and window-length sweeps. Matching data and differences below about 0.001 reproduce the paper (the probe's GPU and
CPU solvers differ by that much).
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    ref = Path(a.ref) if a.ref else Path(__file__).resolve().parents[1] / "results" / Path(a.run).name
    run, paper = json.load(open(a.run)), json.load(open(ref))
    print(f"run {a.run} vs {ref}")
    for t in sorted(run):
        x, y = run[t], paper.get(t)
        if y is None:
            print(f"{t:16s} not in reference"); continue
        if x.get("incompatible") or y.get("incompatible"):
            print(f"{t:16s} incompatible run={x.get('incompatible', False)} paper={y.get('incompatible', False)}"); continue
        same = all(x[k] == y[k] for k in ("n", "n_ch", "n_cls", "n_subj", "T"))
        dd = max([abs(x["dropout"][k] - y["dropout"][k]) for k in y["dropout"] if k in x["dropout"]] or [0])
        dl = max([abs(x["length"][k] - y["length"][k]) for k in y["length"] if k in x["length"]] or [0])
        print(f"{t:16s} data {'same' if same else 'DIFFERENT'}  bAcc {x['full']:.4f} vs {y['full']:.4f} ({x['full'] - y['full']:+.4f})"
              f"  AUROC {x['auroc'] - y['auroc']:+.4f}  AUPRC {x['auprc'] - y['auprc']:+.4f}  dropout {dd:.4f}  length {dl:.4f}")


if __name__ == "__main__":
    main()

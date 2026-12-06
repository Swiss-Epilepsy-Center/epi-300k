"""Frozen linear probe used for every result in the paper (public and internal benchmarks).
Verbatim from the evaluation code that produced the paper's tables (epi_paper/code/nb_eval.py)."""
import numpy as np


_CUML = None
def _cuml():
    """Load cuML GPU LogReg once (cached). False if unavailable -> sklearn fallback."""
    global _CUML
    if _CUML is None:
        try:
            from cuml.linear_model import LogisticRegression as cuLR
            import cupy as cp
            _CUML = (cuLR, cp)
        except Exception:
            _CUML = False
    return _CUML


def probe(Fm, y, g, pca=0, return_std=False, return_metrics=False, seeds=1):
    """Subject-grouped 5-fold frozen LogReg, balanced accuracy. cuML GPU LogReg
    (solver=qn, C=1.0, max_iter=2000) to match public_eval; falls back to sklearn
    lbfgs (same C/max_iter) if cuML errors. StandardScaler + StratifiedGroupKFold.
    pca>0: fit PCA(pca) on the TRAIN fold (leak-free) after scaling -> probe the
    top-`pca` components only (collapse test: does the representation live in ~k dims?).
    seeds>1: loop the CV partition (random_state=42+s) -> multi-seed CI band.
    return_metrics: also compute AUROC + AUPRC (macro one-vs-rest) from predict_proba
    (clinical metrics; bAcc path is UNCHANGED, pred still = clf.predict)."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler, label_binarize
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, average_precision_score
    cu = _cuml(); accs, aurocs, auprcs = [], [], []
    ncls = int(len(np.unique(y)))
    for s in range(max(1, int(seeds))):
      for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + s).split(Fm, y, g):
        sc = StandardScaler().fit(Fm[tr]); Xtr, Xte = sc.transform(Fm[tr]), sc.transform(Fm[te])
        if pca:
            k = min(pca, Xtr.shape[0] - 1, Xtr.shape[1])      # cap to fold size (small datasets) -> avoid PCA n_components error
            if k >= 1 and k < Xtr.shape[1]:
                from sklearn.decomposition import PCA
                pc = PCA(n_components=k, random_state=0).fit(Xtr); Xtr, Xte = pc.transform(Xtr), pc.transform(Xte)
        proba = None
        try:
            if not cu: raise RuntimeError("no cuml")
            cuLR, cp = cu
            clf = cuLR(max_iter=2000, solver="qn", C=1.0).fit(cp.asarray(Xtr, cp.float32), cp.asarray(y[tr], cp.int32))
            pred = cp.asnumpy(clf.predict(cp.asarray(Xte, cp.float32)))
            if return_metrics:
                try: proba = cp.asnumpy(clf.predict_proba(cp.asarray(Xte, cp.float32)))
                except Exception: proba = None
        except Exception:
            from sklearn.linear_model import LogisticRegression
            _lr = LogisticRegression(max_iter=2000).fit(Xtr, y[tr]); pred = _lr.predict(Xte)
            if return_metrics:
                try: proba = _lr.predict_proba(Xte)
                except Exception: proba = None
        accs.append(balanced_accuracy_score(y[te], pred))
        if return_metrics and proba is not None:
            yte = y[te]
            if ncls == 2 and proba.shape[1] >= 2:
                try: aurocs.append(float(roc_auc_score(yte, proba[:, 1])))
                except Exception: pass
                try: auprcs.append(float(average_precision_score(yte, proba[:, 1])))
                except Exception: pass
            else:                                             # robust macro OvR: per-class binary, skip classes absent from fold / untrained
                pa, pp = [], []
                for c in range(min(ncls, proba.shape[1])):
                    yc = (yte == c).astype(int)
                    if yc.sum() == 0 or yc.sum() == len(yc): continue
                    try: pa.append(roc_auc_score(yc, proba[:, c]))
                    except Exception: pass
                    try: pp.append(average_precision_score(yc, proba[:, c]))
                    except Exception: pass
                if pa: aurocs.append(float(np.mean(pa)))
                if pp: auprcs.append(float(np.mean(pp)))
    if return_metrics:
        mm = lambda a: (float(np.mean(a)), float(np.std(a))) if len(a) else (float("nan"), float("nan"))
        au, aus = mm(aurocs); ap, aps = mm(auprcs)
        return {"bacc": float(np.mean(accs)), "bacc_std": float(np.std(accs)),
                "auroc": au, "auroc_std": aus, "auprc": ap, "auprc_std": aps, "n_scores": len(accs)}
    return (float(np.mean(accs)), float(np.std(accs))) if return_std else float(np.mean(accs))

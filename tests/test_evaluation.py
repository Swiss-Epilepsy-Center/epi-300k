"""Evaluation pipeline on a synthetic task with a stub adapter (no data or weights needed)."""
import numpy as np
import pytest

pytest.importorskip("sklearn")
from evaluation.benchmark import eval_one
from evaluation.adapters import Adapter
from evaluation.data.tuh import get_coords, CH19


class Stub(Adapter):
    kind = "stub"
    def usable(self, coords, ch): return list(range(len(ch)))
    def prepare(self, X, coords, ch, sf): self._F = X.astype(np.float32).mean(-1, keepdims=True) * np.ones((1, 1, 4), np.float32)
    def embed(self, idx=None): return (self._F if idx is None else self._F[:, idx]).mean(1)


def test_eval_one(tmp_path):
    rng = np.random.default_rng(0); n, T = 200, 500
    y = np.repeat([0, 1], n // 2); g = np.tile(np.arange(20), n // 20)
    X = rng.standard_normal((n, 19, T)).astype(np.float16) + y[:, None, None].astype(np.float16)
    p = tmp_path / "toy.npz"
    np.savez(p, X=X, y=y, groups=g, coords=get_coords(CH19).astype(np.float32), ch_names=np.array(CH19), sf=np.int64(250))
    r = eval_one(Stub(), str(p), ks=[1], lens_s=[1.0], seeds=1, default_sf=250)
    assert r["n"] == n and r["n_ch"] == 19 and r["n_subj"] == 20 and r["n_cv"] == 5
    assert r["full"] > 0.9 and r["auroc"] > 0.9 and set(r["dropout"]) == {1} and set(r["length"]) == {"1.0"}

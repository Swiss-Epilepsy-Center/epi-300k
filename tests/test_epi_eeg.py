"""Golden test: embeddings must match the reference values computed with the original training code.
Inputs are 30 s windows from the Siena Scalp EEG Database (PhysioNet, CC BY 4.0), record PN00-1.
Weights come from the Hub, or from local folders via EPI_EEG_WEIGHTS=<dir containing EPI-250K/ and EPI-300K/>.
"""
import os
import numpy as np
import pytest
from epi_eeg import EPIEncoder, load_model, filter_resample, to_regions, electrode_coords, region_groups

G = np.load(os.path.join(os.path.dirname(__file__), "data", "golden.npz"))


def _model(name):
    d = os.environ.get("EPI_EEG_WEIGHTS")
    if d:
        p = os.path.join(d, name.upper())
        return EPIEncoder.from_files(os.path.join(p, "model.safetensors"), os.path.join(p, "config.json"))
    return load_model(name)


@pytest.mark.parametrize("name", ["epi-250k", "epi-300k"])
def test_golden_embeddings(name):
    m = _model(name); key = name.replace("-", "_")
    np.testing.assert_allclose(m.embed_regions(G["x_regions"]), G[f"{key}_regions"], atol=2e-5)
    np.testing.assert_allclose(m.embed_electrodes(G["x_elec"], G["coords"]), G[f"{key}_elec"], atol=2e-5)


def test_region_mapping():
    ch = ["EEG Fp1-REF", "Fp2", "F3", "F4", "F7", "F8", "Fz", "C3", "C4", "Cz", "T3", "T5", "T4", "T6", "P3", "P4", "Pz", "O1", "O2", "ECG"]
    g = region_groups(ch)
    assert g == [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9], [10, 11], [12, 13], [14, 15, 16], [17, 18]]
    assert to_regions(np.random.randn(len(ch), 100), ch).shape == (6, 100)


def test_preprocessing_and_coords():
    x = np.random.default_rng(0).standard_normal((3, 512 * 10)).astype(np.float32) * 1e-5
    assert filter_resample(x, 512).shape == (3, 2500)
    c = electrode_coords(["Fp1", "T3", "Cz", "XYZ"])
    assert np.allclose(np.linalg.norm(c[:3], axis=1), 1) and np.all(c[3] == 0)

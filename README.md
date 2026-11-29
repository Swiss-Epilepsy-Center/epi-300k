# epi-eeg

Frozen EEG encoders from the Swiss Epilepsy Center (Klinik Lengg, Zurich), released with the paper
*EPI-250K: A Generic Hierarchical Vision Transformer for Clinical EEG*.

| Model | Pretraining data | Hugging Face |
|---|---|---|
| EPI-250K | ~250,000 recording-hours of clinical EEG, 8,352 patients | `SwissEpilepsyCenter/EPI-250K` |
| EPI-300K | the same corpus plus 50,000 hours of generated paroxysmal EEG | `SwissEpilepsyCenter/EPI-300K` |

Both are 50.5M-parameter 1-D Hiera encoders that embed each EEG channel independently, place it with a
continuous encoding of its scalp coordinate, and average the channels into one 768-d vector per window.
They accept any monopolar electrode set without retraining.

## Install

```bash
pip install git+https://github.com/Swiss-Epilepsy-Center/epi-eeg
```

## Use

```python
from epi_eeg import load_model, load_raw, to_regions, electrode_coords, windows

model = load_model("epi-300k")                      # or "epi-250k"
data, names = load_raw("recording.edf")             # band-pass 1-100 Hz, 50/100 Hz notch, 250 Hz (line_freq=60 for US data)

# six regional averages, as in pretraining
Z = model.embed_regions(windows(to_regions(data, names)))           # (n_windows, 768)

# or each electrode at its own 10-05 position
coords = electrode_coords(names)
Z = model.embed_electrodes(windows(data), coords)                   # drop rows of coords that are all zero first
```

Input is volts at 250 Hz. Windows of 30 s match pretraining; shorter windows are zero-padded and pooled over
their real part only. Each channel is z-scored inside the model.

Region order is Frontal, Central, Temporal-Left, Temporal-Right, Parietal, Occipital. `to_regions` assigns
electrodes with the same name rules used to build the pretraining corpus and raises if a region is empty.

## Reproducing the paper's numbers

All results in the paper use the frozen embeddings with a linear probe: `StandardScaler` followed by
logistic regression (C=1.0, max_iter=2000; cuML `qn` solver, scikit-learn `lbfgs` agrees to about 0.001),
five-fold `StratifiedGroupKFold` grouped by patient, mean over five fold seeds.

- Public tasks use `embed_electrodes` on each dataset's shared electrode set with `electrode_coords`. Their input
  is the dataset as distributed (NeuralBench-EEG / TUH caches resampled to 250 Hz), not `load_raw`'s filtering.
- Internal clinical tasks use `embed_regions` on data prepared with the pretraining preprocessing (`load_raw`,
  `to_regions`).

Paper tables report the mean of three pretraining runs; the released checkpoints are run 1 of each model, so
single-task numbers differ slightly from the tables.

## Tests

```bash
pip install -e ".[test]" && pytest tests
```

The golden test checks embeddings against values computed with the original training code.

## Scope

Research use. The models are not medical devices and have not been validated for clinical decision making.
The pretraining corpus is private patient data and is not released, so pretraining cannot be reproduced from this
repository.

## Citation

```bibtex
@article{kalcher2026epi,
  title   = {EPI-250K: A Generic Hierarchical Vision Transformer for Clinical EEG},
  author  = {Kalcher, Maximilian and Tachikawa, Mario and Capaul, Murezi and Ledergerber, Debora and
             Koenig, Kristina and Yanik, Mehmet Fatih and Imbach, Lukas and Dubcek, Tena},
  year    = {2026}
}
```

## Licence

Code: see `LICENSE`. The Hiera backbone in `epi_eeg/hiera.py` is adapted from
[facebookresearch/hiera](https://github.com/facebookresearch/hiera) under the Apache License 2.0.
Weights: see the model cards on Hugging Face.

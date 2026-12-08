# EPI-250K and EPI-300K

Code for the EEG encoders of *An EEG foundation model trained on 250,000 hours of clinical recordings from a single
epilepsy center*: inference, and the evaluation that produced the paper's benchmark tables. Weights:
[`SwissEpilepsyCenter/EPI-250K`](https://huggingface.co/SwissEpilepsyCenter/EPI-250K) and
[`SwissEpilepsyCenter/EPI-300K`](https://huggingface.co/SwissEpilepsyCenter/EPI-300K).

## Inference

```bash
pip install git+https://github.com/Swiss-Epilepsy-Center/epi-300k
```

```python
from epi_eeg import load_model, load_raw, to_regions, electrode_coords, windows

model = load_model("epi-300k")                      # or "epi-250k"; downloads the weights on first use
data, names = load_raw("recording.edf")             # any MNE format; band-pass 1-100 Hz, 50/100 Hz notch, 250 Hz

# six regional averages (frontal, central, left temporal, right temporal, parietal, occipital), as in pretraining
Z = model.embed_regions(windows(to_regions(data, names)))           # (n_windows, 768)

# or each electrode at its own 10-05 position, as in the public benchmark
coords = electrode_coords(names)                                    # unknown names get all-zero rows: drop them
Z = model.embed_electrodes(windows(data), coords)                   # (n_windows, 768)
```

Input is volts at 250 Hz in 30 s windows (shorter windows are zero-padded and pooled over their real part). Use
`load_raw(path, line_freq=60)` for 60 Hz mains. From the command line:

```bash
python examples/embed_recording.py recording.edf --model epi-300k --out embeddings.npy   # --electrodes for per-electrode mode
```

## Replicating the benchmark

Run from a clone:

```bash
git clone https://github.com/Swiss-Epilepsy-Center/epi-300k && cd epi-300k
pip install -e ".[eval]"
```

The pipeline has three steps: download the 21 public datasets, convert each into one cached task file, and run
every model over the cache. `evaluation/` contains the code that produced the paper's tables, with cluster paths
turned into arguments.

### 1. Datasets

Sixteen tasks come from [NeuralBench-EEG v1.0](https://github.com/facebookresearch/neuroai) and are fetched and
segmented with its own extraction registry; five are Temple University Hospital (TUH) corpora converted by our
scripts.

| Task | Classes | Window | Dataset | Source |
|---|---|---|---|---|
| parkinsons | Parkinson disease vs control | 5 s | Singh et al. 2021 | [HF jalauer/Singh2021](https://huggingface.co/datasets/jalauer/Singh2021) |
| dementia | Alzheimer / frontotemporal / control | 5 s | Miltiadous et al. 2023 | [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504/) |
| schizophrenia | patient vs control | 5 s | Albrecht et al. 2019 | [HF jalauer/Albrecht2019](https://huggingface.co/datasets/jalauer/Albrecht2019) |
| depression | patient vs control | 5 s | Mumtaz et al. 2018 | [figshare 4244171](https://figshare.com/articles/dataset/EEG_Data_New/4244171) |
| mental_arith | arithmetic vs rest | 5 s | Zyma et al. 2019 | [PhysioNet eegmat](https://physionet.org/content/eegmat/1.0.0/) |
| mental_workload | 3 MATB difficulty levels | 5 s | Hinss et al. 2023 | [Zenodo 7413650](https://zenodo.org/records/7413650) |
| n170, n2pc, n400, mmn, lrp | target vs non-target | 1 s | ERP CORE, Kappenman et al. 2021 | MOABB `ErpCore2021_*`, [doi:10.1016/j.neuroimage.2020.117465](https://doi.org/10.1016/j.neuroimage.2020.117465) |
| p3 | target vs non-target | 1 s | Schreuder et al. 2010 | MOABB `BNCI2015_009`, [doi:10.1371/journal.pone.0009813](https://doi.org/10.1371/journal.pone.0009813) |
| mental_imagery | 5 imagery tasks | 4 s (3-7 s after cue) | Scherer et al. 2015 | MOABB `BNCI2015_004`, [doi:10.1371/journal.pone.0123727](https://doi.org/10.1371/journal.pone.0123727) |
| motor_exec | 16 movements | 3 s | Srisrisawang et al. 2024 | MOABB `BNCI2025_001`, [doi:10.1088/1741-2552/ada0ea](https://doi.org/10.1088/1741-2552/ada0ea) |
| cvep | 20 targets | 3 s | Thielen et al. 2021 | MOABB `Thielen2021`, [data](https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3) |
| ssvep | 40 targets | 4 s | Wang et al. 2017 | MOABB `Wang2016`, [Zenodo 14865172](https://zenodo.org/records/14865172) |
| tuab | normal vs abnormal | 10 s | TUH Abnormal EEG Corpus (eval split) | [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |
| tuev | 6 event classes | 5 s | TUH EEG Events Corpus (eval split) | [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |
| tuar | artifact type | 5 s | TUH EEG Artifact Corpus | [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |
| tusl | slowing vs background | 10 s | TUH EEG Slowing Corpus | [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |
| tusz | seizure vs background | 12 s | TUH EEG Seizure Corpus v2.0.6 | [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |

**NeuralBench tasks.** Use a separate environment with the NeuralBench versions the paper's cache was built with
(later versions change the recordings of some studies):

```bash
pip install "neuralbench==0.2.2" "neuralset==0.2.2" "neuralfetch[quickstart]==0.2.2" "neuraltrain==0.2.2" \
            "moabb==1.5.0" "mne<1.14" huggingface_hub openpyxl
python -m evaluation.data.neuralbench --task parkinsons --download --out cache/parkinsons.npz   # once per task
```

Studies are downloaded into NeuralBench's `DATA_DIR` (set in `~/.neuralbench/config.json` or `NEURALBENCH_CONFIG`).
The Parkinson dataset has since been renamed on the Hub (`jalauer/Singh2021Timing` -> `jalauer/Singh2021`), so download it
yourself and run that task without `--download`:

```bash
hf download jalauer/Singh2021 --repo-type dataset --local-dir <DATA_DIR>/Singh2021Timing/download
python -m evaluation.data.neuralbench --task parkinsons --out cache/parkinsons.npz
```

`mental_workload` downloads 29 zip files of about 1.1 GB from [Zenodo 7413650](https://zenodo.org/records/7413650), and
Zenodo often drops the connection. If `--download` keeps failing, fetch them with a resuming client
(`curl -C - --retry 20`) and unzip each `sub-XX.zip` into `<DATA_DIR>/Hinss2023Open/download/sub-XX/` (without the
top-level folder) and the small files next to them; the task then runs as usual.
Signals are band-passed 0.1-75 Hz, notch-filtered at 50 and 60 Hz, resampled to 250 Hz, robust-scaled and clipped
at 20 by NeuralBench's `EegExtractor`; windows, labels and subjects follow the task table in
`evaluation/data/neuralbench.py`, capped at 5,000 windows per task (seed 42).

**TUH tasks.** Register at [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) (free) to get rsync
access, then download the versions used in the paper and arrange them as below (`NEDC=nedc-tuh-eeg@www.isip.piconepress.com:data/tuh_eeg`):

```bash
rsync -a $NEDC/tuh_eeg_abnormal/v3.0.1/edf/eval/ tuh/tuab/eval/         # TUAB v3.0.1, eval split (276 recordings)
rsync -a $NEDC/tuh_eeg_events/v2.0.1/edf/eval/   tuh/tuev/eval/         # TUEV v2.0.1, eval split (159 recordings)
rsync -a $NEDC/tuh_eeg_slowing/v2.0.1/edf/       tuh/tusl/              # TUSL v2.0.1 (112 recordings)
rsync -a $NEDC/tuh_eeg_artifact/v3.0.1/edf/      tuar_v3.0.1/           # TUAR v3.0.1 (310 recordings)
mkdir -p tuh/tuar && cp tuar_v3.0.1/*/*.edf tuar_v3.0.1/*/*.csv tuh/tuar/   # all three montage folders, flat
rsync -a $NEDC/tuh_eeg_seizure/v2.0.6/edf/       tusz/                  # TUSZ v2.0.6 (train, dev and eval)
```

then

```bash
python -m evaluation.data.tuh --raw tuh --out cache
python -m evaluation.data.tusz --raw tusz --out cache/tusz.npz
```

The 19 referential 10-20 channels are taken, resampled (250 Hz; TUSL 256 Hz), high-passed at 0.5 Hz and z-scored
per window; tasks are capped at 5,000 windows (seed 42). TUSZ windows recordings into 12 s clips and balances
seizure and background (2,500 each).

**Cache format.** Every task is one `cache/<task>.npz` with `X` (windows, channels, samples; float16), `y` (labels),
`groups` (subject id, the cross-validation grouping key), `ch_names`, `coords` (unit-sphere standard_1005
positions), `sf` and `default_len`. Any dataset saved in this format can be added to the benchmark.

### 2. Run

```bash
mkdir -p runs
python -m evaluation.benchmark --model ci --weights epi-250k --cache cache --out runs/mt_epi250k_s1.json
python -m evaluation.benchmark --model ci --weights epi-300k --cache cache --out runs/mt_epi300k_s1.json
for m in reve biot eegpt labram cbramod; do python -m evaluation.benchmark --model $m --cache cache --out runs/mt_$m.json; done
SC=runs python -m evaluation.tables             # Table 2 from your runs (missing models shown as --)
python -m evaluation.verify runs/mt_epi250k_s1.json   # task-by-task comparison with the paper's results/mt_epi250k_s1.json
```

For every task this fits a frozen probe on the full electrode set, repeats it with 16, 8, 4, 2 and 1 randomly
chosen electrodes (five draws) and with 1, 2, 5 and 10 s centre crops. The probe is `StandardScaler` + logistic
regression (C=1, max_iter=2000; cuML `qn` on GPU if installed, otherwise scikit-learn `lbfgs`), five-fold
`StratifiedGroupKFold` grouped by subject, repeated over five fold seeds; it reports balanced accuracy and macro
one-vs-rest AUROC and AUPRC. EPI and REVE use the electrodes both can place; the other models use every electrode
their own vocabulary resolves. Comparator weights are downloaded from the Hugging Face Hub at the revisions used in
the paper, pinned in `evaluation/adapters.py`. BIOT's checkpoint has an 18-entry channel-token table and the evaluated model 19
slots, so, as in the paper, its channel tokens are randomly initialized (seeded here); BIOT scores therefore move
by about 0.01-0.02 between initializations and are not reproduced exactly.

`results/` already contains the paper's result files (three pretraining runs of EPI-250K, EPI-300K and the
oversampling arm, and every comparator), so `SC=results python -m evaluation.tables` prints the paper's tables
directly; runs of the released checkpoints (run 1) can be compared against them task by task.

### 3. Further analyses

- `evaluation/identity.py`: patient-identity audit with [FMScope](https://github.com/Jimmy110101013/fmscope)
  (clone it onto `PYTHONPATH`), on the same cache.
- `evaluation/internal.py`: protocol of the nine internal clinical tasks; these recordings are patient data and
  are not released.
- BENDR, EEG-DINO and NeuroLM (fixed 19-channel montage) need their official releases in `EPI_EXTRA_WEIGHTS`
  (layout in `evaluation/adapters.py`).

Third-party model code used for the comparators is in `evaluation/vendor/` with its licences in
`evaluation/vendor/NOTICE`; the Hiera backbone in `epi_eeg/hiera.py` is adapted from
[facebookresearch/hiera](https://github.com/facebookresearch/hiera) (Apache License 2.0, `LICENSE-APACHE-2.0`).
The optimized training kernels are released as [hiera-optim](https://pypi.org/project/hiera-optim/).

## Citation

```bibtex
@article{kalcher2026epi,
  title   = {An EEG foundation model trained on 250,000 hours of clinical recordings from a single epilepsy center},
  author  = {Kalcher, Maximilian and Tachikawa, Mario and Capaul, Murezi and Koenig, Kristina and Ledergerber, Debora and
             Yanik, Mehmet Fatih and Imbach, Lukas and Dubcek, Tena},
  year    = {2026}
}
```

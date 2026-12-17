# UrbanFlow AI - Spatio-Temporal Graph Learning for Urban Traffic Forecasting and Analysis

UrbanFlow AI is a Master of Data Science and Artificial Intelligence capstone project investigating short-term traffic-speed forecasting on the METR-LA road-sensor network.

## Research question

> To what extent does incorporating spatial road-network relationships improve multi-horizon traffic-speed forecasting compared with conventional and temporal-only forecasting approaches?

The study does not assume that a graph model will perform best. Negative or mixed results are valid if fair held-out experiments show that spatial information provides limited or conditional benefit.

## Dataset and forecasting setup

METR-LA contains traffic speeds from **207 sensors** across **34,272 observations** sampled every five minutes. Task 02 verified these dimensions, the timestamp cadence, and sensor ordering across the speed data and graph metadata.

The shared forecasting setup defines a 12-step historical window and a 12-step
forecast window, each spanning 60 minutes. All models are evaluated at
**+15, +30, and +60 minutes** (output steps 3, 6, and 12). Persistence uses the
latest observation, and Historical Average uses training-only time-slot means.
Dataset sources, paths, hashes, and safety notes are in [data/README.md](data/README.md).

## Model comparison

The implemented comparison is **Persistence**, **Historical Average**,
**XGBoost**, **GRU-128**, and the direct-head **DCGRU-64** spatio-temporal
graph neural network. Tasks 04-08 have completed their scientific experiments,
including validation-based model selection, the approved locked-test
finalizations, and the aligned comparative analysis.

## System architecture

The diagram covers the implemented scientific pipeline and historical replay application.
FastAPI serves verified observations, frozen forecasts, and published metrics to the
Vue dashboard. Only DCGRU receives graph diffusion supports.

![UrbanFlow AI system architecture](docs/architecture/urbanflow-system-architecture.png)

Editable source: [`docs/architecture/generate_architecture.py`](docs/architecture/generate_architecture.py)

Vector export: [`docs/architecture/urbanflow-system-architecture.svg`](docs/architecture/urbanflow-system-architecture.svg)

## Technical checkpoint navigation

- [Dataset inspection and EDA](notebooks/01_metr_la_eda.ipynb)
- [Leakage-safe preprocessing](notebooks/02_metr_la_preprocessing.ipynb)
- [Persistence and Historical Average baselines](notebooks/03_metr_la_baselines.ipynb)
- [XGBoost results](notebooks/04_metr_la_xgboost.ipynb)
- [GRU-128 results](notebooks/06_metr_la_gru.ipynb)
- [Direct-head DCGRU-64 training and finalization record](notebooks/07_dcrnn_training.ipynb)
- [Task 08 comparative analysis](notebooks/08_comparative_analysis.ipynb)
- [Comparative metrics, tables, and figures](results/task08_comparison/)
- [Dataset acquisition and provenance](data/README.md)

## Current repository structure

```text
Capstone-Project_268513X/
|-- README.md
|-- requirements.txt
|-- data/
|   |-- README.md
|   `-- raw/                         # Local METR-LA and optional PEMS-BAY files
|-- notebooks/
|   |-- 01_metr_la_eda.ipynb        # Completed Task 02 notebook
|   |-- 02_metr_la_preprocessing.ipynb # Completed Task 03 notebook
|   |-- 03_metr_la_baselines.ipynb  # Completed Task 04 notebook
|   |-- 04_metr_la_xgboost.ipynb   # Task 05 artifact-review notebook
|   |-- 05_kaggle_gru_training.ipynb # Curated Kaggle training/recovery record
|   |-- 06_metr_la_gru.ipynb       # Executed Task 06 artifact-review notebook
|   |-- 07_dcrnn_training.ipynb     # Executed staged Task 07 Kaggle record
|   `-- 08_comparative_analysis.ipynb # Executed Task 08 presentation notebook
|-- backend/                        # Task 09 FastAPI historical replay
|-- frontend/                       # Task 10 Vue dashboard
|-- docs/
|   |-- api.md                       # Backend setup and API reference
|   `-- architecture/                # Checkpoint diagram source and exports
|-- results/                        # Tracked metrics, tables, and figures
|-- scripts/check_environment.py
|-- scripts/smoke_preprocessing.py  # Real-data Task 03 verification
|-- scripts/run_xgboost.py          # Explicit --smoke or --full mode
|-- scripts/run_gru.py              # Guarded CPU smoke / owner GPU workflow
|-- scripts/run_dcrnn.py            # Task 07 integrity/smoke/probe/train/finalize modes
|-- scripts/run_comparative_analysis.py # Task 08 frozen-artifact comparison
|-- src/data/                       # Inspection, preprocessing, and windows
|-- src/evaluation/comparison.py    # Artifact integrity and comparative analyses
|-- src/models/xgboost.py           # Sensor-local pooled features
|-- src/training/xgboost.py         # Deterministic training/inference
|-- src/models/gru.py               # Sensor-local temporal GRU
|-- src/training/gru.py             # Dataset, loss, checkpoint utilities
|-- src/models/dcrnn.py             # Direct-head diffusion-convolutional GRU
|-- src/training/dcrnn.py           # Graph-window and recovery utilities
`-- tests/                          # Data integrity and preprocessing tests
```

Task 04 adds reusable baseline models under `src/models/`, shared masked metrics
under `src/evaluation/`, and `scripts/run_baselines.py`. The historical replay
API lives in `backend/`. The Vue dashboard remains planned.

## Leakage-safe preprocessing

Task 03 uses chronological 70%/10%/20% row ranges and 12-input/12-output
windows. Validation and test windows may use already-observed history from the
preceding split, but every target remains inside its assigned split. Per-sensor
normalization is fitted only on finite, nonzero training observations and then
reused unchanged. The fixed input policy for every learned model is
`preserve_recorded_zeros_with_masks`: recorded zero speeds are standardized as
recorded, accompanied by explicit zero/validity masks, and never imputed. The
primary evaluation mask excludes exact-zero targets because their meaning is
uncertain, while retaining a configurable finite-value mask for sensitivity
analysis.

Run the focused real-data verification with:

```powershell
python scripts/smoke_preprocessing.py
```

## Local setup

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The verified local environment uses Python 3.12.14 and CPU-only PyTorch. Place the required METR-LA files as described in [data/README.md](data/README.md) before running the notebook or tests.

## Run the EDA notebook

In VS Code, open `notebooks/01_metr_la_eda.ipynb`, select `.venv\Scripts\python.exe` as the kernel, and choose **Run All**.

If needed, register the environment as a named Jupyter kernel:

```powershell
python -m ipykernel install --user --name urbanflow-ai --display-name "Python (UrbanFlow AI)"
```

After registration, the notebook can also be executed from PowerShell:

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/01_metr_la_eda.ipynb --ExecutePreprocessor.kernel_name=urbanflow-ai --ExecutePreprocessor.timeout=300
```

## Testing

With `.venv` activated:

```powershell
python scripts/check_environment.py
python -m pytest -q
```

The current tests check METR-LA dimensions, timestamp consistency, and exact graph sensor alignment.
They also verify chronological split boundaries, leakage-safe normalization,
zero/validity masks, 12-input/12-output windows, forecast horizons, and
time-of-day feature alignment.
Extreme-case tests cover all-zero input windows, sensors with no valid training
readings, and validation/test input context crossing a split boundary while
targets remain wholly inside their assigned split. Task 04 tests cover
persistence, training-only historical averages, fallbacks, and masked MAE/RMSE.
Task 05 tests cover pooled sensor-local features, exact horizon/time alignment,
target filtering, categorical identity, deterministic training, JSON model
reload, split boundaries, and Task 04 artifact-alignment guards.

At Task 10 completion, the full Python test suite passed **84 tests**, with one
CUDA-specific test skipped in the local CPU-only environment. All **15 frontend
tests**, TypeScript type checking, and the production build passed. The dashboard
was verified against the real FastAPI backend, including historical playback,
forecast target reveal and rewind, and published model comparison metrics. All
four frozen prediction archive SHA-256 hashes remained unchanged.

## Current progress

| Task | Status |
| --- | --- |
| Task 01 - Environment setup | **Completed** |
| Task 02 - METR-LA inspection and EDA | **Completed** |
| Task 03 - Leakage-safe preprocessing | **Completed** |
| Task 04 - Simple baselines | **Completed** |
| Task 05 - XGBoost | **Completed** |
| Task 06 - Temporal GRU | **Completed** |
| Task 07 - DCRNN-style ST-GNN | **Completed** |
| Task 08 - Comparative analysis | **Completed; notebook executed and reviewed** |
| Task 09 - FastAPI backend | **Implemented** |
| Task 10 - Vue dashboard | **Implemented** |
| Task 11 - Final validation and report | **Planned; not started** |

Tasks 01-08 are complete. The Task 08 notebook was executed sequentially and
saved with all ten code cells completed and no error outputs. Task 07 completed
its approved Kaggle GPU probe, validation-only training, and single locked-test
finalization. Task 04 includes deterministic baseline inference, shared masked
metrics, reproducible prediction/metric artifacts, five focused baseline tests,
and a successfully executed six-code-cell notebook. Task 05 includes
validation-only XGBoost selection, three horizon-specific models, aligned
held-out predictions and metrics, an executed seven-code-cell presentation
notebook, and ten focused tests. The Task 09 backend serves these frozen results.
Task 10 provides the local replay dashboard. Task 11 remains planned.

## Artifact availability and reproducibility

The repository tracks the small scientific summaries needed for review while
excluding raw data and most large generated artifacts.

| Artifact group | Clean-clone availability | Notes |
| --- | --- | --- |
| Task 04 baseline predictions | **Not tracked** | The frozen local NPZ is ignored. Deterministic regeneration uses `scripts/run_baselines.py` after obtaining the verified METR-LA CSV. |
| Task 05 XGBoost predictions and model files | **Not tracked** | The frozen NPZ and three large model files are ignored because of their generated size. Retraining uses `scripts/run_xgboost.py --full`; it is a new run and is not claimed to reproduce the original files byte-for-byte. |
| Task 06 GRU predictions, selected configuration, and four checkpoints | **Tracked** | These files form the committed Task 06 reproducibility snapshot under `artifacts/task06_gru/`. |
| Task 07 DCGRU predictions and checkpoints | **Not tracked** | The frozen local NPZ and checkpoints are ignored. Reproduction requires the documented staged Kaggle workflow in `notebooks/07_dcrnn_training.ipynb`; retraining is not guaranteed to reproduce byte-identical files. |
| Task 04-08 metrics and validation summaries | **Tracked** | JSON and CSV summaries under `results/` are immediately reviewable. |
| Task 08 tables and figures | **Tracked** | Comparative tables, bootstrap output, and all presentation figures are available under `results/task08_comparison/`. |
| METR-LA speed CSV | **Not tracked** | Download from the documented Zenodo source and verify its SHA-256 as described in `data/README.md`. The adjacency and graph sensor IDs are tracked. |

All notebooks, reusable source modules, tests, result summaries, and Task 08
figures are available from a clean clone. Reviewing the committed results does
not require training. Exact regeneration of Task 08 from frozen predictions
requires the owner-preserved Task 04, 05, and 07 NPZ files whose SHA-256 values
are recorded in the result manifests. Running the documented training or
baseline commands can regenerate compatible artifacts, but—except for the
deterministic baseline workflow—retraining is not asserted to reproduce the
original frozen hashes.

## Task 04 baselines

Run the deterministic baselines from the repository root after placing the
verified METR-LA CSV at the documented path:

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py
```

Persistence repeats the last value in each 60-minute input window. Historical
Average uses only training rows to calculate a per-sensor mean for each
five-minute slot of the week, with a training-only per-sensor fallback for a
slot without finite observations. Exact zeros remain recorded values when the
Historical Average is fitted.

The script evaluates the locked chronological test windows at forecast steps
3, 6, and 12 (+15, +30, and +60 minutes). Primary masked MAE/RMSE excludes
finite exact-zero targets because Task 02 found their meaning uncertain. A
second sensitivity policy includes all finite targets, including zeros. Both
policies use the same saved targets and forecasts, and metrics are in original
speed units (mph).

Small metrics and provenance are written to
`results/task04_baselines/metrics.json`. The larger compressed prediction file
is written to ignored `artifacts/task04_baselines/test_predictions_horizons.npz`;
the metrics document records its SHA-256 hash, dataset hash, split boundaries,
package versions, model definitions, and mask policies.

The Task 04 notebook was manually executed from top to bottom on 9 November
2026. All six code cells completed in order without errors, its saved assertions
passed, and it reproduced 6,844 test windows across 207 sensors at the three
required horizons. The generated prediction and dataset SHA-256 hashes match
the metrics manifest. At Task 04 completion, the automated suite passed 19 tests.

## Task 05 XGBoost

Task 05 is complete. The model uses only each sensor's preceding
12 standardized speeds, zero and finite indicators, target-time sine/cosine
features, and stable categorical sensor identity. It does not use neighbouring
sensor speeds, adjacency, graph distances, or future observed traffic. The
verified METR-LA file has no non-finite observations, so its finite-input
indicators are constant; they remain present for preprocessing-contract
consistency. Primary supervised rows exclude exact-zero targets, while final
evaluation also includes an all-finite, zero-inclusive sensitivity policy.

The deterministic validation search selected the shared `depth8_eta005`
configuration. Its selected boosting rounds were 787, 993, and 994 for the
+15-, +30-, and +60-minute models, respectively. The complete validation
selection took 4,107.98 seconds (approximately 1 hour 8 minutes) using four CPU
threads. Selection used validation MAE only; test metrics were calculated after
the shared configuration was frozen and exact Task 04 artifact alignment was
verified.

Primary held-out results in original speed units are:

| Model | Metric | +15 min | +30 min | +60 min |
| --- | --- | ---: | ---: | ---: |
| Persistence | MAE (mph) | 4.0175 | 5.0952 | 6.7980 |
| Persistence | RMSE (mph) | 8.6955 | 11.1353 | 14.2136 |
| Historical Average | MAE (mph) | 7.1104 | 7.1104 | 7.1108 |
| Historical Average | RMSE (mph) | 9.8311 | 9.8311 | 9.8313 |
| XGBoost | MAE (mph) | **3.0044** | **3.5235** | **4.0866** |
| XGBoost | RMSE (mph) | **5.4669** | **6.4889** | **7.4888** |

Among the models evaluated through Task 05, XGBoost performs best at all three
required horizons under the primary policy.
This is predictive evidence for a strong sensor-local conventional model, not
evidence about graph structure or causality. Under the zero-inclusive
sensitivity policy, XGBoost MAE rises to 9.5093, 9.9989, and 10.5082 mph. This
large deterioration reinforces that METR-LA's unresolved synchronized zero
periods materially affect conclusions and must remain explicitly qualified.

Run the small deterministic engineering check with:

```powershell
.\.venv\Scripts\python.exe scripts\run_xgboost.py --smoke --nthread 1
```

Reproduce the full experiment with:

```powershell
.\.venv\Scripts\python.exe scripts\run_xgboost.py --full --nthread 4 --batch-samples 512
```

Keep that terminal open while training. The script reports four major phases,
matrix-quantization batches, validation fit count and percentage, boosting-round
progress, elapsed time, and rolling ETA. Early stopping can finish a fit before
its configured 1,000-round maximum, so round percentages and round ETAs are
explicit upper-bound indicators rather than promises of the final duration.
Use **Ctrl+C** for a controlled interruption. Closing the terminal may terminate
Python immediately; an interrupted run does not produce valid Task 05 results.
Running the same full command again removes only incomplete Task 05 selection
temporaries and restarts the experiment cleanly.

The full command performs predetermined validation-only selection, freezes one
shared configuration, verifies exact Task 04 artifact alignment, and only then
evaluates the held-out test set. Large models and predictions are written under
the Git-ignored `artifacts/task05_xgboost/`; small summaries are written under
`results/task05_xgboost/`.

The presentation notebook only loads completed artifacts and never starts
training. It was manually executed and saved on 11 November 2026. All seven
code cells completed sequentially without errors, its comparison chart and
feature-importance table were produced, and its final artifact, alignment,
horizon, policy, and model-file assertions passed.

## Task 06 sensor-local GRU

Task 06 is complete. The GRU
treats each forecast-origin/sensor pair as an independent example, shares model
parameters across sensors, and never receives neighbouring histories or graph
information. It jointly predicts all 12 future steps from 12 local historical
steps. Inputs are training-standardized speed, recorded-zero and finite-value
indicators, known future time-of-day, and canonical sensor identity.

The two full candidates have exact trainable parameter counts of 19,769
(`gru_h64`) and 70,649 (`gru_h128`). Training minimizes count-weighted masked
MAE in original mph over all 12 steps. Early stopping and candidate selection
use the equal-weight mean validation MAE at +15, +30, and +60 minutes. Full
training checked Task 04 and Task 05 target, timestamp, mask, horizon, and sensor
alignment. Both candidates were trained on Kaggle using Python 3.13.16,
PyTorch 2.11.0+cu130, and an NVIDIA Tesla T4. Validation selected `gru_h128`
(70,649 parameters) at epoch 19 with a mean three-horizon validation MAE of
3.229256 mph.

Held-out primary results in original speed units are:

| Model | Metric | +15 min | +30 min | +60 min |
| --- | --- | ---: | ---: | ---: |
| Persistence | MAE (mph) | 4.0175 | 5.0952 | 6.7980 |
| XGBoost | MAE (mph) | 3.0044 | 3.5235 | **4.0866** |
| GRU-128 | MAE (mph) | **2.9618** | **3.3907** | 4.1336 |
| GRU-128 | RMSE (mph) | 5.8154 | 6.9243 | 8.5397 |

The GRU improved on XGBoost at +15 and +30 minutes, while XGBoost remained
slightly better at +60 minutes. This is a mixed predictive result, not evidence
that recurrent modelling is universally superior. Under the zero-inclusive
sensitivity policy, GRU MAE was 9.6913, 10.0632, and 10.7158 mph; the sharp
deterioration confirms that the unresolved synchronized-zero periods materially
affect conclusions.

Final metadata are stored in `results/task06_gru/`; checkpoints, selected
configuration, and aligned test predictions are stored in
`artifacts/task06_gru/`. The artifact-only presentation notebook can reproduce
tables and checks without retraining. A Kaggle finalization failure caused by
CUDA-mapped CPU RNG state was recovered with `--finalize-only`, which validates
both saved candidates and loads only model weights for inference.

Run the tiny local engineering check with:

```powershell
.\.venv\Scripts\python.exe scripts\run_gru.py --smoke --device cpu --batch-size 64
```

Run the owner-operated Kaggle experiment from the repository root with:

```bash
python scripts/run_gru.py --full --device auto --batch-size 4096 --num-workers 2 --throughput-probe-batches 20
```

Before full training, benchmark both approved candidates without loading the
test split or writing scientific artifacts:

```bash
python scripts/run_gru.py --probe-only --device auto --batch-size 4096 --num-workers 2 --probe-warmup-batches 5 --throughput-probe-batches 50
```

Probe-only mode performs the unchanged forward pass, masked mph loss, backward
pass, gradient clipping, and Adam optimizer step. CUDA warm-up batches are
excluded from timing. It prints steady-state training throughput, explicitly
estimated full-epoch and validation durations, and peak allocated GPU memory
for `gru_h64` and `gru_h128`. It does not construct the test dataset, run test
alignment, save checkpoints, or create/overwrite Task 06 result artifacts.

If full training completed but finalization was interrupted, recover without
training or validation search using the existing validation manifest and best
checkpoints:

```bash
python scripts/run_gru.py --finalize-only --device cuda --batch-size 4096 --num-workers 2
```

Finalize-only validates both candidates, their saved validation histories,
immutable configurations, parameter counts, checkpoint scores/epochs, dataset
hash, split boundaries, sensor ordering, and Task 04/05 locked-test alignment
before writing Task 06 predictions or metrics. It loads model weights only and
does not restore optimizer or RNG state.

Resume the exact same configuration with `--resume`. Checkpoints include model
and optimizer state, experiment configuration, Python/NumPy/PyTorch/CUDA RNG
state, the DataLoader shuffle-generator state, epoch history, best score, and
patience state. A configuration mismatch is rejected. The optional throughput
probe is reset before training and therefore does not reduce or alter full
dataset coverage.

The artifact-only presentation notebook `notebooks/06_metr_la_gru.ipynb` was
manually executed and saved after the completed Kaggle artifacts were returned.
Its two code cells ran sequentially with execution counts 1 and 2, produced no
errors, verified prediction shape `(6844, 3, 207)`, the required 15/30/60-minute
horizons, and Task 04/05 alignment flags, and displayed all six primary and
zero-inclusive metric rows from `results/task06_gru/metrics.json`. The notebook
loads existing artifacts only and never starts training or test evaluation.

`notebooks/05_kaggle_gru_training.ipynb` is a curated copy of the completed
Kaggle execution. It preserves genuine outputs for unchanged environment,
full-training, finalize-only, metrics, and packaging cells. The historical
full-training traceback is intentionally retained because it shows that both
candidates finished before finalization failed and motivates the successful
no-retraining recovery shown later in the notebook. One-off
checkpoint inspection, source dumps, patch-upload mechanics, and redundant
recovery cells were removed. Markdown records the completed candidate results
and clearly separates original full training from the optional no-retraining
finalize-only recovery. The exact unmodified download remains separately at the
parent workspace level and is not versioned with the repository.

## Task 07 direct-head DCGRU

Task 07 uses a one-layer diffusion-convolutional GRU encoder that processes all
207 sensors jointly with forward and reverse METR-LA random-walk supports. A
shared direct head combines each node's final graph-recurrent state, the same
8-dimensional sensor identity used by Task 06, and known future time-of-day to
predict all 12 horizons. This is a DCRNN-style ST-GNN, not an exact reproduction
of the original autoregressive encoder-decoder DCRNN.

The primary `dcgru_h64_k2` configuration has 71,033 trainable parameters. It
uses the same primary masked MAE loss in original mph, Adam learning rate
0.001, zero weight decay, and gradient clipping at norm 1.0 as Task 06. Model
selection remains the equal-weight validation MAE at +15/+30/+60 minutes.

Run the local integrity check and bounded two-step CPU smoke test with:

```powershell
.\.venv\Scripts\python.exe scripts\run_dcrnn.py --integrity-only
.\.venv\Scripts\python.exe scripts\run_dcrnn.py --smoke --device cpu --batch-size 2
```

The approved Kaggle run used Python 3.13.16, PyTorch 2.11.0+cu130, and a Tesla
T4. Validation selected epoch 28 with a three-horizon mean validation MAE of
3.090367 mph. Held-out MAE was 2.9748, 3.2627, and 3.9621 mph at +15, +30,
and +60 minutes. The mean MAE improvement over the temporal GRU was 2.73%,
but the GRU remained slightly better at +15 minutes. This supports a modest,
mixed predictive advantage for the graph model; it does not isolate the causal
contribution of graph structure because the optional identity-only control has
not been trained.

For Kaggle reproduction, build the private upload package and import the
executed workflow notebook:

```powershell
.\.venv\Scripts\python.exe scripts\package_task07_kaggle.py
```

```text
notebooks/07_dcrnn_training.ipynb
```

The notebook keeps package verification, GPU probing, validation-only training,
locked-test finalization, and artifact packaging in separate stages. Probe
commands require owner-supplied session and quota values. Full training and the
single locked-test finalization must remain explicit commands; importing the
notebook does not run them automatically. Reproducibility metadata, graph
details, validation history, locked-test metrics, seeds, versions, and artifact
hashes are retained in `results/task07_dcrnn/*.json` and the executed notebook.

## Task 08 comparative analysis

Task 08 compares Persistence, Historical Average, XGBoost, GRU-128, and
DCGRU-64 on the array-aligned locked test predictions. The integrity gate checks
source SHA-256 values, dataset and split provenance, shape `(6844, 3, 207)`,
targets, timestamps, sensor order, horizons, masks, and finite predictions. It
then recomputes every Task 04-07 metric rather than copying published values.

Primary finite/nonzero-target results in original speed units are:

| Model | Metric | +15 min | +30 min | +60 min |
| --- | --- | ---: | ---: | ---: |
| Persistence | MAE (mph) | 4.0175 | 5.0952 | 6.7980 |
| Historical Average | MAE (mph) | 7.1104 | 7.1104 | 7.1108 |
| XGBoost | MAE (mph) | 3.0044 | 3.5235 | 4.0866 |
| GRU-128 | MAE (mph) | **2.9618** | 3.3907 | 4.1336 |
| DCGRU-64 | MAE (mph) | 2.9748 | **3.2627** | **3.9621** |
| XGBoost | RMSE (mph) | **5.4669** | 6.4889 | **7.4888** |
| GRU-128 | RMSE (mph) | 5.8154 | 6.9243 | 8.5397 |
| DCGRU-64 | RMSE (mph) | 5.7350 | **6.4829** | 8.0355 |

Relative to GRU, DCGRU MAE is 0.44% worse at +15 minutes and 3.77% and
4.15% better at +30 and +60 minutes. Its secondary equal-horizon mean MAE is
2.73% lower. Sensor-level results are likewise mixed: DCGRU improves 99/207,
166/207, and 157/207 sensors at +15/+30/+60 minutes.

The retrospective **Observed-Speed Evaluation Strata** use fixed target-speed
bands below 20, 20 to below 40, and at least 40 mph. Approximately 87.65% of
primary eligible observations are in the highest band, so these exploratory
results are explicitly reported with counts and are not conditions known at
forecast time. Time-of-day, weekday/weekend, and target-date results are also
exploratory and preserve timezone-naive timestamps and partial boundary days.

A paired target-day cluster bootstrap uses 24 dates, 10,000 repetitions, seed
268513, and pooled absolute-error sums/counts. For DCGRU minus GRU, exploratory
95% intervals are `[-0.0155, 0.0399]`, `[-0.1605, -0.0970]`, and
`[-0.2131, -0.1316]` mph at +15/+30/+60 minutes. These stability intervals do
not establish formal significance or causality. Zero-inclusive results remain
separate because unresolved exact-zero readings materially worsen errors.

Regenerate all lightweight Task 08 summaries and figures from the frozen
predictions with:

```powershell
.\.venv\Scripts\python.exe scripts\run_comparative_analysis.py
```

The lecturer-facing notebook is
[`notebooks/08_comparative_analysis.ipynb`](notebooks/08_comparative_analysis.ipynb).
It loads generated summaries and figures without training or inference. It was
executed sequentially and saved with execution counts 1-10, 23 outputs, and no
error outputs.

## Task 09 historical replay API

The local FastAPI backend serves historical METR-LA observations and the frozen
forecasts used in Task 08.

From the repository root, activate the Python 3.12 virtual environment, install
dependencies with `python -m pip install -r requirements.txt`, and restore the
verified METR-LA CSV and original prediction archives using the
[API guide](docs/api.md#install-and-restore-inputs).

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API.

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | Service readiness |
| `GET /api/metadata` | Sensors, models, horizons, replay bounds, and provenance |
| `GET /api/observations` | Sensor snapshots or single-sensor history |
| `GET /api/forecasts` | Frozen forecast and matching ground truth |
| `GET /api/metrics` | Published Task 08 metrics |

See the [API reference](docs/api.md) for configuration, request examples,
replay semantics, and integration testing.

## Task 10 dashboard

The Vue dashboard supports five-minute replay, sensor history, pinned forecasts,
replay-gated ground truth, and model comparison at +15, +30, and +60 minutes.
See the [frontend guide](frontend/README.md) for Node 22 setup, verification, and
the final-origin demo.

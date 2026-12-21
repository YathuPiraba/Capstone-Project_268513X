# UrbanFlow AI — Spatio-Temporal Graph Learning for Urban Traffic Forecasting and Analysis

Master of Data Science and Artificial Intelligence, University of Moratuwa

Yathavan Pirabakaran (268513X)

## Project overview and research question

UrbanFlow AI investigates short-term traffic-speed forecasting using historical measurements and road-network relationships from METR-LA. Its interactive dashboard supports historical replay, sensor inspection, forecast comparison and evaluation against observed speeds.

> To what extent does incorporating spatial road-network relationships improve multi-horizon traffic-speed forecasting compared with conventional and temporal-only forecasting approaches?

The study compares five models under a common held-out evaluation protocol to assess where spatial information offers predictive benefits and what trade-offs accompany them.

## Dataset and methodology

METR-LA records five-minute traffic speeds for 207 sensors in Los Angeles County, comprising 34,272 timestamps from March to June 2012. The speed CSV and weighted adjacency originate from [Zenodo record 5724362](https://zenodo.org/records/5724362). Sensor IDs are independently verified against the DCRNN reference. Acquisition instructions, exact file hashes and graph alignment are documented in [data/README.md](data/README.md).

### Preprocessing and evaluation

| Partition | Rows | Start | End |
| --- | ---: | --- | --- |
| Training | 23,990 | 2012-03-01 00:00 | 2012-05-23 07:05 |
| Validation | 3,427 | 2012-05-23 07:10 | 2012-06-04 04:40 |
| Test | 6,855 | 2012-06-04 04:45 | 2012-06-27 23:55 |

- Chronological 70%/10%/20% partitions use half-open row ranges. Validation and test windows may use earlier observed input history, with all targets contained in their own partition.
- Each window contains 12 five-minute historical observations and 12 future observations. The origin is the last input timestamp, and output steps 3, 6 and 12 correspond to +15, +30 and +60 minutes.
- Per-sensor normalization is fitted on finite, nonzero training observations and applied unchanged to other partitions. Recorded zero inputs are preserved and accompanied by zero and validity indicators. The verified dataset has no non-finite observations. No imputation is performed.
- Learned models receive local speed histories, masks, known target time-of-day sine/cosine features and sensor identity. The graph-enabled model additionally receives spatial supports and neighbouring observations.
- All five models use identical test forecast origins, sensors, targets, horizons and evaluation masks. The locked-test predictions have shape `(6844, 3, 207)`.
- MAE and RMSE are measured in original speed units (mph). Exact-zero semantics are uncertain, especially during synchronized zero periods (8.109% of all readings are zero). Primary evaluation includes finite nonzero targets. Sensitivity evaluation includes every finite target, including zeros.

### Sensor graph

The supplied directed, weighted 207 × 207 adjacency has 1,515 off-diagonal nonzero entries and 207 existing self-loops. Node order matches the speed CSV exactly. DCGRU uses forward and reverse row-normalized random-walk supports, with identity and diffusion powers up to order two. The graph manifest records the precise normalization, weights and checksums. See [graph manifest](results/task07_dcrnn/graph_manifest.json).

## Forecasting models

| Model | Approach | Forecast output |
| --- | --- | --- |
| Persistence | Repeats the latest recorded speed | 12 steps |
| Historical Average | Per-sensor, five-minute slot-of-week means fitted on training data, including finite zeros | 12 steps |
| XGBoost | Pooled sensor-local features with categorical sensor identity and validation-selected boosting configuration | 3 separate horizon models |
| GRU-128 | Shared sensor-local GRU with 128 hidden units and direct prediction head | 12 steps |
| DCGRU-64 | Diffusion-convolutional GRU encoder with 64 hidden units and direct prediction head | 12 steps |

The recurrent models use the same three historical features, future time-of-day inputs and eight-dimensional sensor embeddings. The GRU has 70,649 trainable parameters, and DCGRU has 71,033. Both optimize masked MAE in mph and select models using the average validation MAE at the three evaluation horizons. The graph model is a DCRNN-style direct-head architecture.

XGBoost selected `depth8_eta005` using validation MAE, with 787, 993 and 994 boosting rounds for the respective horizons. The GRU selected epoch 19 (3.229256 mph validation MAE), and DCGRU selected epoch 28 (3.090367 mph). Detailed configurations, seeds, validation histories and commands are linked in [experiment reproduction](docs/experiments.md).

## Experimental results and interpretation

The following published held-out metrics use the primary finite, nonzero-target policy. Bold values indicate the best model for each metric and horizon.

| Model | MAE +15 | MAE +30 | MAE +60 | RMSE +15 | RMSE +30 | RMSE +60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 4.0175 | 5.0952 | 6.7980 | 8.6955 | 11.1353 | 14.2136 |
| Historical Average | 7.1104 | 7.1104 | 7.1108 | 9.8311 | 9.8311 | 9.8313 |
| XGBoost | 3.0044 | 3.5235 | 4.0866 | **5.4669** | 6.4889 | **7.4888** |
| GRU-128 | **2.9618** | 3.3907 | 4.1336 | 5.8154 | 6.9243 | 8.5397 |
| DCGRU-64 | 2.9748 | **3.2627** | **3.9621** | 5.7350 | **6.4829** | 8.0355 |

![Primary MAE by forecasting horizon](results/task08_comparison/figures/primary_mae_by_horizon.png)

The graph-enabled DCGRU achieves 2.73% lower equal-horizon mean MAE than GRU-128. Its MAE is 0.44% higher at +15 minutes and 3.77% and 4.15% lower at +30 and +60 minutes. At the sensor level, DCGRU improves 99, 166 and 157 of 207 sensors at the respective horizons. XGBoost achieves the lowest RMSE at +15 and +60 minutes. These results support a modest, horizon-dependent predictive advantage for the graph-enabled model.

Under the zero-inclusive sensitivity policy, learned-model errors rise substantially, and Persistence has the lowest MAE at all three horizons. Both policies are available in the dashboard and the complete [published metrics](results/task08_comparison/overall_metrics.json).

Retrospective observed-speed strata use targets below 20, 20 to below 40, and at least 40 mph. Approximately 87.65% of eligible primary observations are in the highest band. Strata, sensor and temporal results are exploratory. A paired target-day cluster bootstrap (24 dates, 10,000 repetitions, seed 268513) reports exploratory DCGRU-minus-GRU 95% intervals of `[-0.0155, 0.0399]`, `[-0.1605, -0.0970]` and `[-0.2131, -0.1316]` mph at the three horizons. The intervals describe stability under day resampling.

- [Comparative analysis notebook](notebooks/08_comparative_analysis.ipynb)
- [Complete results, error analyses and figures](results/task08_comparison/)

## System architecture

![UrbanFlow AI system architecture](docs/architecture/urbanflow-system-architecture.png)

The scientific pipeline produces frozen predictions and evaluation summaries. FastAPI verifies the input hashes and serves recorded observations, frozen model forecasts and published metrics. The adopted final Spatial Control Center extends the replay application shown above with locally restored highway geometry and sensor coordinates, network forecasts, and four analytical sections: Control Center, Model Arena, Graph Intelligence and Research & Evaluation. The original weighted adjacency is exposed for graph inspection. Both forecast scopes use frozen historical predictions and enforce replay-dependent visibility.

- [Architecture source](docs/architecture/generate_architecture.py) and [vector diagram](docs/architecture/urbanflow-system-architecture.svg)
- [API reference](docs/api.md)
- [Dashboard guide](frontend/README.md)

## Getting started

### 1. Clone and install the development environment

Use Python 3.12 and Node.js 22.12 or later within the Node 22 series. The local environment was verified on Python 3.12.14, PyTorch 2.15.0+cpu and Node.js 22.22.2. Python package versions are pinned in [requirements.txt](requirements.txt), and frontend dependencies are locked in `frontend/package-lock.json`.

```powershell
git clone --branch urbanflow-v1.0.0 https://github.com/YathuPiraba/Capstone-Project_268513X.git
cd Capstone-Project_268513X
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run Python commands from the repository root using the virtual environment. In VS Code, select its Python interpreter or notebook kernel. The [experiment guide](docs/experiments.md) documents the separate recorded Kaggle GPU environment.

The verified release tag is `urbanflow-v1.0.0`, at commit `10ce3d5358c07effe1bd4543464150d9fdb7b8dc`. Later documentation-only corrections on master do not change the tagged application or frozen artifacts.

### 2. Restore dataset and frozen predictions

Download the METR-LA CSV and verify the dataset hashes using [dataset setup](data/README.md). The graph pickle and sensor ID reference are already tracked.

For the geographic dashboard, restore the original sensor coordinate CSV using the [verified upstream retrieval procedure](docs/api.md#restore-geographic-coordinates) and verify the included OSM highway asset using the [geographic data guide](data/spatial/README.md). The coordinate file remains local pending redistribution clarification. The application serves the restored geographic assets locally.

| Artifact | Repository location | Availability |
| --- | --- | --- |
| Persistence and Historical Average predictions | `artifacts/task04_baselines/test_predictions_horizons.npz` | Public GitHub release |
| XGBoost predictions | `artifacts/task05_xgboost/test_predictions_horizons.npz` | Public GitHub release |
| GRU predictions | `artifacts/task06_gru/test_predictions_horizons.npz` | Tracked |
| DCGRU predictions | `artifacts/task07_dcrnn/test_predictions_horizons.npz` | Public GitHub release |

The dashboard requires the original four archives with SHA-256 values matching [the comparison manifest](results/task08_comparison/overall_metrics.json). Download the baseline, XGBoost and DCGRU archives from the published [urbanflow-v1.0.0 release](https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0). The three assets total 45,496,421 bytes (43.39 MiB); the CSV adds 72,467,662 bytes (69.11 MiB). Independent unauthenticated retrieval and exact byte-size and checksum verification passed on 21 December 2026. The [release assets and restoration instructions](docs/api.md#published-release-assets-and-restoration) list the filenames, sizes, hashes and destination paths. The GRU archive is supplied by Git.

### 3. Start the backend

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) after readiness. The service validates the input artifacts at startup. Configuration, endpoints, and examples are in the [API reference](docs/api.md).

### 4. Start the frontend

In a separate terminal, from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open [UrbanFlow AI](http://127.0.0.1:5173). See the [dashboard guide](frontend/README.md) for configuration, demonstration steps and verification commands.

## Verify published results without retraining

After restoring the four frozen prediction archives, run `python scripts/run_comparative_analysis.py --verify-only` in the project virtual environment. This checks the saved predictions, targets, masks and published comparative metrics without writing new results.

## Reproducing the experiments

The numbered notebooks document the experimental sequence. Model training and evaluation are implemented in reusable source modules and scripts. Notebooks 05 and 07 preserve historical Kaggle execution evidence. Review their saved outputs and follow the [experiment guide](docs/experiments.md#adapting-kaggle-paths-for-a-new-experiment) to adapt paths in a separate environment for a new experiment.

| Notebook | Purpose |
| --- | --- |
| [01 — EDA](notebooks/01_metr_la_eda.ipynb) | Data quality, temporal patterns and graph alignment |
| [02 — Preprocessing](notebooks/02_metr_la_preprocessing.ipynb) | Splits, windowing and feature construction |
| [03 — Baselines](notebooks/03_metr_la_baselines.ipynb) | Generates baseline predictions and metrics |
| [04 — XGBoost](notebooks/04_metr_la_xgboost.ipynb) | Reviews trained-model artifacts |
| [05 — GRU training](notebooks/05_kaggle_gru_training.ipynb) | Kaggle training and recovered finalization record |
| [06 — GRU results](notebooks/06_metr_la_gru.ipynb) | Reviews completed artifacts |
| [07 — DCGRU training](notebooks/07_dcrnn_training.ipynb) | Kaggle GPU workflow and recorded experiment |
| [08 — Comparative analysis](notebooks/08_comparative_analysis.ipynb) | Reviews aligned metrics and analysis figures |

The [experiment guide](docs/experiments.md) provides detailed commands, environment versions, recovery procedures and artifact locations. Use an independent checkout for commands that write scientific outputs. The guide also documents the read-only frozen-result verification mode. Retraining GPU models may produce different weights or prediction hashes.

## Testing and validation

From the repository root with the virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe -m pytest -q
```

From `frontend/` after dependency installation:

```powershell
npm test
npm run typecheck
npm run build
```

Historical stable application verification recorded 84 Python tests passing with one CUDA-specific skip and 15 frontend tests passing. On 21 December 2026, independent clean-checkout restoration of the adopted Spatial Control Center passed with fresh Python and frontend dependency installation. Regression checks recorded 88 Python tests passing (one CUDA-specific skip), 59 frontend tests passing, successful TypeScript checking and production build, and genuine-data browser verification of all four application sections. Offline operation after asset restoration was verified with zero external runtime requests. Read-only comparative verification reconciled the published metrics and all four frozen prediction archive hashes. All 41 scientific artifact checksums and all eight historical notebook reference hashes matched in the verified Windows environment. Six historical training-only artifacts remain locally preserved and seven notebook byte hashes depend on checkout line endings. Public replay and published-result verification passed; complete independent historical retraining has not been demonstrated. Coordinate redistribution permission remains unresolved; pinned upstream restoration was verified.

## Project structure

```text
.
|-- artifacts/      # Frozen prediction archives and model checkpoints
|-- backend/        # FastAPI historical replay
|-- data/           # Dataset acquisition, provenance and local data
|-- docs/           # API, experiment workflow and architecture
|-- frontend/       # Vue 3 dashboard
|-- notebooks/      # Exploratory analysis and experiment records
|-- results/        # Metrics, manifests, tables and figures
|-- scripts/        # Reproducible command-line experiments
|-- src/            # Data, forecasting, training and evaluation modules
|-- tests/          # Scientific and application regression tests
`-- requirements.txt
```

## Limitations and responsible use

METR-LA represents one road-sensor network and one historical period. Generalization to other cities, current traffic conditions or new sensor configurations remains unverified. The dataset contains speed measurements without weather, accident, special-event or individual-driver information. Exact-zero readings have ambiguous meaning, which materially changes model rankings under different evaluation policies.

GRU and DCGRU differ structurally even with similar parameter counts. No trained identity-only graph ablation is available, so the comparison supports predictive associations and leaves the isolated contribution of graph structure uncertain. Overlapping windows and a limited number of test days constrain uncertainty estimates. Model training also incurs computational costs: XGBoost validation selection took about 68 minutes on four CPU threads, while recurrent model training used a Kaggle Tesla T4 GPU. See the [experiment guide](docs/experiments.md) for recorded configurations and runtimes.

The demonstration uses aggregate sensor-level traffic speed measurements and historical forecasts. The data contain no individual vehicle trajectories or personal identifiers. Use the dataset for responsible research, acknowledge its provenance, and communicate uncertainty when interpreting results.

## References, attribution and academic disclosure

- Kwak, Semin, *PEMS-BAY and METR-LA in csv*, [Zenodo record 5724362](https://doi.org/10.5281/zenodo.5724362), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, ICLR 2018. [Paper](https://arxiv.org/abs/1707.01926) and [reference implementation](https://github.com/liyaguang/DCRNN).
- Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016. [Paper](https://arxiv.org/abs/1603.02754).

The exact Zenodo record declares CC BY 4.0. See the [dataset provenance and rights guide](data/README.md) for source attribution, checksum evidence and outstanding redistribution considerations. The published release attributes the covered source data and describes its processing. Project-wide licensing and separate coordinate redistribution rights remain unresolved.

This project was student-directed, with substantial AI-assisted implementation. The student defined and curated the requirements, research objectives, methodology, roadmap, experimental workflows and notebooks, and actively reviewed implementation decisions and results. AI tools assisted with complex Python and ML/DL code, frontend and backend development, debugging, testing, documentation and code review. The student retains responsibility for understanding, reviewing, validating and defending the methodology, implementation, results and conclusions, in accordance with the CS5998 Student Guide.

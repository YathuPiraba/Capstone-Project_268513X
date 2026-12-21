# Experiment reproduction

The published experiment records are under `results/`. Preserve the original predictions, checkpoints and summaries before running commands that generate outputs. The dashboard and published comparison require exact frozen archive hashes. New training runs may produce different hashes, particularly on GPU.

## Isolate experiment outputs

For review and application reproduction, restore the original inputs and run the dashboard or the read-only `--verify-only` comparison below. For a new experiment, use a separate checkout or export, restore copies of the dataset and necessary preceding artifacts, and run each script from that checkout. The experiment scripts resolve paths from their own repository location and have no general output-directory override. Baseline notebook 03 runs the baseline generator and writes its NPZ and metrics. XGBoost full mode, GRU full/finalize modes, DCGRU full/finalize modes and the default comparative analysis write into fixed `artifacts/` or `results/` paths within that checkout. DCGRU `--integrity-only` also writes `graph_manifest.json`. Keep the stable checkout and original artifact backups separate.

This prevents a new run from replacing the published outputs. The backend runtime-only `URBANFLOW_DATA_ROOT` and `URBANFLOW_METR_LA_CSV` settings do not change training-script output paths.

## Recorded environments

| Environment | Recorded versions and hardware |
| --- | --- |
| Local Windows CPU | Python 3.12.14, NumPy 2.5.4, Pandas 3.1.0, XGBoost 3.4.1, PyTorch 2.15.0+cpu; pinned dependencies in [requirements.txt](../requirements.txt) |
| Kaggle GPU (GRU and DCGRU) | Python 3.13.16, NumPy 2.1.3, PyTorch 2.11.0+cu130, NVIDIA Tesla T4 |
| Dashboard | Node 22.22.2, npm 10.9.7, dependencies in [package-lock.json](../frontend/package-lock.json) |

The validated local environment used Windows 11, 10 physical CPU cores, 12 logical CPUs and approximately 15.73 GiB RAM. Historical Kaggle GPU output reports a Tesla T4 with 14.56 GiB GPU memory. Host CPU/RAM and exact CUDA driver details were not recorded for every training run.

The documented local setup uses Windows PowerShell. On Linux, the corresponding environment setup is `python3.12 -m venv .venv`, `source .venv/bin/activate`, and `python -m pip install -r requirements.txt` from the checkout root. Use `python` from the activated environment in experiment and backend commands. The Linux installation and startup have not been independently tested. Node/npm commands use the same frontend working directory on both platforms.

Use the recorded GPU environment for full recurrent-model runs. CPU smoke checks use the local virtual environment. For an optional GPU environment recreation, review the recorded notebook environment outputs and versions in the manifests. Do not install CUDA dependencies into the CPU environment.

## Data and exploratory notebooks

Follow [dataset acquisition and verification](../data/README.md). Select the `.venv` kernel in VS Code. The EDA and preprocessing notebooks demonstrate the recorded data pipeline. To register the kernel and run a focused pipeline check:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name urbanflow-ai --display-name "Python (UrbanFlow AI)"
.\.venv\Scripts\python.exe scripts/smoke_preprocessing.py
```

The EDA notebook can also be executed using `nbconvert` (the `--inplace` flag replaces notebook outputs, so preserve the original execution record first):

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_metr_la_eda.ipynb --ExecutePreprocessor.kernel_name=urbanflow-ai --ExecutePreprocessor.timeout=300
```

## Persistence and Historical Average

```powershell
.\.venv\Scripts\python.exe scripts/run_baselines.py
```

In an isolated checkout, this deterministic run writes `results/task04_baselines/metrics.json` and the ignored prediction archive under `artifacts/task04_baselines/`. Executing [the baseline notebook](../notebooks/03_metr_la_baselines.ipynb) also generates these outputs. Historical Average uses the training-only sensor mean as a fallback for a weekly slot with no finite observations.

## XGBoost

Run the bounded smoke check, then execute the full experiment separately if reproducing training:

```powershell
.\.venv\Scripts\python.exe scripts/run_xgboost.py --smoke --nthread 1
.\.venv\Scripts\python.exe scripts/run_xgboost.py --full --nthread 4 --batch-samples 512
```

The full run performs validation-only selection, verifies exact baseline artifact alignment, and finalizes held-out predictions. Selection took 4,107.98 seconds on four CPU threads. Early stopping may finish before the configured maximum, so progress and estimated time are upper bounds. Use Ctrl+C for controlled interruption. A repeated full command restarts incomplete selection temporaries. Output files are under `artifacts/task05_xgboost/` and `results/task05_xgboost/`. The [artifact-review notebook](../notebooks/04_metr_la_xgboost.ipynb) loads the completed run.

## Sensor-local GRU

```powershell
.\.venv\Scripts\python.exe scripts/run_gru.py --smoke --device cpu --batch-size 64
```

The [Kaggle GRU notebook](../notebooks/05_kaggle_gru_training.ipynb) is a curated historical execution record. Its original executable cells and saved outputs are preserved, including the fixed project directory name, successful training and finalization recovery. The setup and recovery helper cells in the curated stable notebook have no recorded execution count. For a new run, follow the path adaptation instructions below in a separate working environment and preserve the recorded notebook.

The two candidate models have 19,769 (`gru_h64`) and 70,649 (`gru_h128`) trainable parameters. Validation selected the latter at epoch 19. The recorded Kaggle workflow, run from the uploaded repository root, uses batch size 4096 and two workers:

```bash
python scripts/run_gru.py --probe-only --device auto --batch-size 4096 --num-workers 2 --probe-warmup-batches 5 --throughput-probe-batches 50
python scripts/run_gru.py --full --device auto --batch-size 4096 --num-workers 2 --throughput-probe-batches 20
```

Probe mode benchmarks forward/backward passes and optimization without test data or scientific output writes. Checkpoints preserve optimizer, RNG and DataLoader state for matching-configuration `--resume` runs. When full training is complete but finalization was interrupted, reuse the validation manifest and best checkpoints:

```bash
python scripts/run_gru.py --finalize-only --device cuda --batch-size 4096 --num-workers 2
```

Finalize-only validates saved configurations, scores, epochs, dataset and split identity and baseline/XGBoost alignment before writing predictions and metrics. It loads model weights for inference without restoring optimizer or RNG state. The [Kaggle record](../notebooks/05_kaggle_gru_training.ipynb) preserves the original finalization exception and successful recovery. The [results notebook](../notebooks/06_metr_la_gru.ipynb) loads existing artifacts. See [selected configuration](../artifacts/task06_gru/selected_config.json) and [validation trials](../results/task06_gru/validation_trials.json).

## Direct-head DCGRU

```powershell
.\.venv\Scripts\python.exe scripts/run_dcrnn.py --integrity-only
.\.venv\Scripts\python.exe scripts/run_dcrnn.py --smoke --device cpu --batch-size 2
.\.venv\Scripts\python.exe scripts/package_task07_kaggle.py
```

The [Kaggle DCGRU notebook](../notebooks/07_dcrnn_training.ipynb) preserves the original executed workflow, including the fixed upload path, working directory and package-root assertion. The account identifier in its setup cell is redacted as `<account>` and the corresponding historical output uses `/kaggle/input/<uploaded-project>`. For future reproduction, use the generated private package and follow the path adaptation instructions below. The notebook records package verification, bounded GPU probing, validation-only training, locked-test finalization and artifact packaging. GPU probe requires actual session and quota inputs. Training and finalization should be executed explicitly as separate stages. The recorded `dcgru_h64_k2` candidate used 71,033 parameters, batch size 64, Adam learning rate 0.001, zero weight decay, gradient clipping at norm 1.0, seed 268513 and selected epoch 28. See [validation and configuration](../results/task07_dcrnn/validation_trial.json) and [metrics manifest](../results/task07_dcrnn/metrics.json).

## Adapting Kaggle paths for a new experiment

Notebooks 05 and 07 are historical records. Their saved code and execution evidence describe the original Kaggle sessions. For a new experiment, use an isolated checkout or Kaggle working session and adapt only the environment-specific paths when needed. The scripts locate their inputs from their own project root.

- **GRU (notebook 05):** The historical setup searches `/kaggle/input` for a single project named `Capstone-Project_268513X`. To use another folder name, set `project_name` to the actual folder name in the setup cell of the new session, or set `source` to the verified uploaded project path. Use `project = Path("/kaggle/working") / project_name` and verify that `scripts/run_gru.py`, the METR-LA input and the preceding prediction archives are present. In the recovery, metrics and packaging stages, use the same resolved `project` directory (the original metrics and packaging cells contain a fixed working path). Follow the commands above from that project root. Select a new writable directory for a new run to avoid reusing an unrelated prior run.
- **DCGRU (notebook 07):** Run the package generator from the intended isolated checkout. Its manifest records the actual package root name. In the new Kaggle session, set `uploaded_project` to the actual mounted project directory containing `kaggle_package_manifest.json` and choose a separate writable project directory, for example `project = Path("/kaggle/working") / uploaded_project.name`. Replace the historical account placeholder with the actual source path when adapting that setup. In Stage 2, update the expected `manifest['package_root']` value to the name recorded by your package generator, while retaining all per-file size and SHA-256 checks. Use the same `project` directory for all stages. Do not overwrite existing project output files.

These instructions apply to future reproductions only. Neither historical notebook has been executed again or updated with new training logic. The recorded model configurations remain the reference for reproduction.

## Comparative analysis

After restoring the four frozen prediction archives, verify the published comparison without writing output files using:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparative_analysis.py --verify-only
```

To regenerate comparison summaries in a separate checkout, run:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparative_analysis.py
```

This checks all source SHA-256 values, provenance, aligned targets, timestamps, sensors, horizons and masks, then recomputes published model metrics. It writes the comparison summaries and figures under `results/task08_comparison/`. Preserve those published outputs before regenerating them. The [comparative notebook](../notebooks/08_comparative_analysis.ipynb) loads existing summaries and figures without inference or training.

## Trusted artifacts

Python pickle files and PyTorch checkpoints loaded with `weights_only=False` can execute code during deserialization. Use only trusted experiment backups and documented dataset sources. Verify the dataset, graph and checkpoint hashes against the recorded manifests before loading them. Never load unknown checkpoints or pickles. The exact frozen prediction archive hashes are in [the comparative manifest](../results/task08_comparison/overall_metrics.json).

The baseline, XGBoost and DCGRU prediction archives are publicly available from the [urbanflow-v1.0.0 release](https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0); the GRU archive is Git-tracked. Independent unauthenticated downloads, fresh dependency installation, exact checksum verification, read-only comparison and local application restoration passed on 21 December 2026. Follow the [release restoration instructions](api.md#published-release-assets-and-restoration). All 41 scientific artifact checksums matched locally, including six preserved training-only originals (three XGBoost model files, its selected configuration and two DCGRU checkpoints). All eight notebook reference hashes matched in the verified Windows environment; seven depend on checkout line endings. Exact historical retraining has not been independently demonstrated. The dataset source declares CC BY 4.0; see [dataset provenance and redistribution](../data/README.md) for attribution and remaining rights considerations. The original frozen predictions are required for exact reproduction of the published comparison and dashboard replay.

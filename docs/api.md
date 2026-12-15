# UrbanFlow AI historical replay API

The local FastAPI service reads historical METR-LA observations and serves the
exact frozen forecasts used in Task 08. Forecast origins are limited to the
locked test replay. Observation queries cover the full verified CSV, including
the final forecast target 60 minutes after the last forecast origin.

## Install and restore inputs

1. From the repository root, use the Python 3.12 virtual environment and run
   `python -m pip install -r requirements.txt`. FastAPI defines the API, Pydantic
   defines the response schemas, Uvicorn runs the local server, and HTTPX supports
   the integration tests.
2. Restore the verified `data/raw/metr-la/METR-LA.csv` as described in
   [dataset setup and checksums](../data/README.md).
3. Copy the original `test_predictions_horizons.npz` files from preserved runs
   into `artifacts/task04_baselines/`, `artifacts/task05_xgboost/`, and
   `artifacts/task07_dcrnn/`. The Task 06 archive and Task 04–08 JSON results
   are supplied by the repository. Compare restored archives with
   `source_artifact_sha256` in
   [Task 08's published results](../results/task08_comparison/overall_metrics.json).
   Obtain missing originals from the run owner or preserved backups. The service
   requires those exact archives.

## Configuration

By default paths are resolved from the checkout. Set `URBANFLOW_DATA_ROOT` to
a different root with the same `artifacts/` and `results/` layout, or set
`URBANFLOW_METR_LA_CSV` to override only the CSV path. Relative CSV overrides
are resolved under the data root. A missing input or integrity mismatch
prevents readiness. Startup validates and loads inputs once per worker.

See the [README quick start](../README.md#task-09-historical-replay-api) for the
launch command and Swagger UI. Browser CORS allows GET requests from
`http://localhost:5173` and
`http://127.0.0.1:5173`, the local Vue development origins.

## Example requests

```powershell
$api = 'http://127.0.0.1:8000/api'
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/metadata"
Invoke-RestMethod "$api/observations?timestamp=2012-06-27T23:55:00&sensor_id=773869&history_steps=12"
Invoke-RestMethod "$api/forecasts?origin_timestamp=2012-06-27T22:55:00&sensor_id=773869&model=dcrnn&horizon_minutes=60"
Invoke-RestMethod "$api/metrics"
```

## Observation queries and errors

Omit `sensor_id` from observations to get a single snapshot in canonical
sensor order. With a sensor, `history_steps` returns 1–288 observations ending
at the requested timestamp, clipped at the start of the series. Unknown
timestamps and sensor IDs return HTTP 404. Invalid query values return HTTP
422. Both use a JSON `detail` string.

## Forecast replay and evaluation

Timestamps are timezone-naive dataset times. Forecasts return both origin and
target timestamps and the saved prediction and actual in mph.
`primary_nonzero_mask` marks finite, nonzero targets used in the primary
evaluation. `finite_including_zero_mask` marks all finite targets, including
zeros, used in the sensitivity analysis. Recorded zeros remain zero. Non-finite values become JSON
`null`. **Task 10 must reveal the target observation only when the replay
cursor reaches or passes the corresponding target timestamp.** When the cursor
moves past the last forecast origin, observations remain available through
the last target. The metrics endpoint returns the published Task 08 rows under
both evaluation policies.

## Integration testing

Run `python -m pytest -q` from the repository root. The real-data API test
requires the verified CSV and all four frozen prediction archives.

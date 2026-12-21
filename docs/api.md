# UrbanFlow AI historical replay API

The local FastAPI service reads historical METR-LA observations and serves the
exact frozen forecasts used in the published comparison. Forecast origins are limited to the
locked test replay. Observation queries cover the full verified CSV, including
the final forecast target 60 minutes after the last forecast origin.

## Install and restore inputs

1. From the repository root, use the Python 3.12 virtual environment and run
   `python -m pip install -r requirements.txt`. FastAPI defines the API, Pydantic
   defines the response schemas, Uvicorn runs the local server, and HTTPX supports
   the integration tests.
2. Restore the verified `data/raw/metr-la/METR-LA.csv` as described in
   [dataset setup and checksums](../data/README.md).
3. Download the three original prediction archives from the [published GitHub release](https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0) and restore them as `test_predictions_horizons.npz`
   into `artifacts/task04_baselines/`, `artifacts/task05_xgboost/`, and
   `artifacts/task07_dcrnn/`. The GRU archive and published JSON results
   are supplied by the repository. Compare restored archives with
   `source_artifact_sha256` in
   [published comparison results](../results/task08_comparison/overall_metrics.json).
   The service requires those exact archives. Independent unauthenticated retrieval and checksum verification passed. The release archives total 45,496,421 bytes (43.39 MiB); the CSV and archives together require 117,964,083 bytes (112.50 MiB), excluding the small coordinate file and software dependencies.

Runtime loading requires the verified speed CSV, the four prediction archives, the four model metric manifests and the comparison metrics manifest. The replay service serves frozen predictions without loading trained model weights. Graph Intelligence additionally reads the verified METR-LA adjacency pickle for inspection, checking its approved SHA-256 before loading it. The graph view is unavailable if that file is absent.

## Published release assets and restoration

The published [UrbanFlow AI — Frozen Forecast Artifacts v1.0.0 release](https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0) points to the adopted Spatial Control Center at tag `urbanflow-v1.0.0` and commit `10ce3d5358c07effe1bd4543464150d9fdb7b8dc`. All three assets were independently retrieved without authentication and matched the sizes and SHA-256 values below. Additional versions should use distinct tags and preserve the original published artifacts and checksums.

| Published release asset | Restore to repository-relative path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `urbanflow-v1.0.0-baseline-test_predictions_horizons.npz` | `artifacts/task04_baselines/test_predictions_horizons.npz` | 11,436,251 | `48FD54D29C5BDB130F978F2526865649BF247CE8D6C371C8807EE8DC4D5B4321` |
| `urbanflow-v1.0.0-xgboost-test_predictions_horizons.npz` | `artifacts/task05_xgboost/test_predictions_horizons.npz` | 17,382,166 | `19AF5FC9C78053D8B7F61DDB7B5D9A7122765328B1403004E3E1E5429037D236` |
| `urbanflow-v1.0.0-dcgru-test_predictions_horizons.npz` | `artifacts/task07_dcrnn/test_predictions_horizons.npz` | 16,678,004 | `1A34095B3FF057F719F1C2AA059E71928E7EEB1BE4F9F32C2A5B85550351A8E5` |

The three assets total 45,496,421 bytes. Their distinct release names identify copies of the exact original files; restoration keeps the original repository filenames. The GRU archive is already tracked. Obtain the [METR-LA CSV directly from Zenodo](https://zenodo.org/records/5724362/files/METR-LA.csv), save it as `data/raw/metr-la/METR-LA.csv`, and verify its 72,467,662 bytes and SHA-256 as documented in [dataset setup](../data/README.md).

### Examiner restoration

1. Check out the approved release tag in a fresh directory. Install dependencies as described in the README.
2. Download the three uniquely named release assets from the approved GitHub Release to a separate download directory. Check their byte sizes and SHA-256 hashes against the release table before restoring them.
3. Restore each to the corresponding original repository-relative path, renaming only the downloaded copy. Make the parent directory if necessary; preserve any existing frozen files.
4. Verify the CSV and original graph/reference checksums. Restore the coordinates using the [pinned geographic procedure](#restore-geographic-coordinates) and verify the tracked road extract. From the restored repository root, run `python scripts/run_comparative_analysis.py --verify-only` in the project environment. This validates all four archives, reconciles published metrics and writes no results.
5. Start the backend and dashboard using the documented commands. Confirm service health and a real saved forecast.

Independent verification on 21 December 2026 used a fresh public checkout, fresh dependency installation, unauthenticated asset downloads, exact hash verification, read-only comparison, and successful local application startup. All four sections were verified, including offline operation after restoration. All 41 scientific artifact checksums and all eight historical notebook reference hashes matched in the verified environment. Six training-only originals remain locally preserved; complete independent historical retraining has not been demonstrated.

### Release attribution

The assets contain selected historical METR-LA target observations, sensor IDs, time indices and evaluation masks, together with the UrbanFlow AI model forecasts. Attribute Semin Kwak, *PEMS-BAY and METR-LA in csv*, [Zenodo DOI 10.5281/zenodo.5724362](https://doi.org/10.5281/zenodo.5724362), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the original DCRNN work (Li et al., ICLR 2018, [reference implementation](https://github.com/liyaguang/DCRNN)). Disclose the chronological held-out windows, selected horizons, computed eligibility masks and project-generated predictions as the derivative processing. Preserve any applicable existing notices. The source-data license declaration applies to covered materials; the project does not declare a new project-wide license. See [rights considerations](../data/README.md#attribution-and-redistribution).

## Restore geographic coordinates

Obtain the pinned upstream CSV directly from DCRNN. The raw GitHub response uses LF endings (6,341 bytes, SHA-256 `EB8EA96E07358B45D0E4BA3B89C2673FA20C54AF50150249E627389E749ADE6F`). The approved project input has identical records in CRLF format (6,548 bytes). This verified byte-only conversion preserves every coordinate and sensor ID.

If a verified coordinate file already exists, preserve it and skip the download. Otherwise, from the repository root in PowerShell, with the project virtual environment active:

```powershell
curl.exe -fL https://raw.githubusercontent.com/liyaguang/DCRNN/602afd9d767d3aa1c9b3eac51710d6aeee12c227/data/sensor_graph/graph_sensor_locations.csv -o data/spatial/sensors.csv
python -c "from pathlib import Path; import hashlib; p=Path('data/spatial/sensors.csv'); b=p.read_bytes(); assert len(b)==6341 and hashlib.sha256(b).hexdigest()=='eb8ea96e07358b45d0e4ba3b89c2673fa20c54af50150249e627389e749ade6f'; p.write_bytes(b.replace(bytes([10]),bytes([13,10])))"
Get-FileHash data/spatial/sensors.csv -Algorithm SHA256
```

The final SHA-256 must be `6C5E1B3D2A9462D2DBF7F8031FA62FD5E16C6000E4A1CBE8C0023C55CCC8C5C0`. Coordinate redistribution permission remains unresolved. The coordinate CSV is excluded from Git. The tracked road GeoJSON is separately licensed under ODbL and is modern geographic context for 2012 traffic observations.

### Checkout integrity on Windows

The repository protects nine checksum-sensitive paths using `.gitattributes` so Windows Git checkout does not convert their LF bytes. The accepted historical notebook checksums were recorded on a Windows checkout with `core.autocrlf=true`; seven notebooks have CRLF working copies and will have different byte hashes on an LF checkout. Their committed blobs and recorded cell contents are unchanged. Reference notebook hashes therefore apply to the original Windows checkout convention. Compare notebook JSON content and Git blob identity across platforms as well as the applicable byte hashes. No notebook needs to be executed to inspect the historical evidence.

## Configuration

By default paths are resolved from the checkout. Set `URBANFLOW_DATA_ROOT` to
a different root with the same `artifacts/` and `results/` layout, or set
`URBANFLOW_METR_LA_CSV` to override only the CSV path. Relative CSV overrides
are resolved under the data root. A missing input or integrity mismatch
prevents readiness. Startup validates and loads inputs once per worker.

See the [README quick start](../README.md#3-start-the-backend) for the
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

`GET /api/graph` returns the canonical sensor IDs, adjacency checksum, directed
weighted nonzero edges, counts and densities including/excluding self-loops, and
counts of sensors with zero non-self incoming or outgoing degree. Each edge's
`source` is the row sensor and `target` the column sensor in the original
adjacency. The endpoint uses the existing verified file and does not alter or
reconstruct connections from the map. HTTP 503 indicates that the graph asset
needs restoration. The endpoint is independent from forecast inference.

Timestamps are timezone-naive dataset times. Forecasts return both origin and
target timestamps and the saved prediction and actual in mph.
`primary_nonzero_mask` marks finite, nonzero targets used in the primary
evaluation. `finite_including_zero_mask` marks all finite targets, including
zeros, used in the sensitivity analysis. Recorded zeros remain zero. Non-finite values become JSON
`null`. **The dashboard reveals the target observation when the replay cursor reaches
or passes the corresponding target timestamp and hides it again on rewind.** When the cursor
moves past the last forecast origin, observations remain available through
the last target. The metrics endpoint returns the published evaluation rows under
both evaluation policies.

## Integration testing

Run `python -m pytest -q` from the repository root. The real-data API test
requires the verified CSV and all four frozen prediction archives.

## Spatial Control Center foundation

The adopted Spatial Control Center uses local assets described in
[geographic data setup](../data/spatial/README.md). `/api/spatial/metadata`
returns verified coordinates in canonical order, the acquisition bounds and
asset provenance. `/api/spatial/roads` returns highway GeoJSON. Both return
HTTP 503 if the local assets are missing. The verified four-part OpenStreetMap
extract is supplied as a local GeoJSON file. The geographic endpoints make no
external geographic requests during runtime.

The network forecast uses the existing replay indexes and frozen predictions:

```powershell
Invoke-RestMethod "$api/forecasts/network?origin_timestamp=2012-06-27T22:55:00&model=dcrnn&horizon_minutes=60"
Invoke-RestMethod "$api/observations?timestamp=2012-06-27T23:55:00"
```

`/api/forecasts/network` accepts the same models, origin timestamps and horizons
as the existing single-sensor request. It returns the model, horizon, origin,
target and `forecasts` list containing 207 `sensor_id` and `prediction_mph`
objects in canonical order. Values retain the original saved precision and
non-finite values are represented as JSON `null`. Unknown forecast origins
return HTTP 404 and invalid model, horizon or timestamp formats return HTTP 422.

Target observations come from the existing observation snapshot endpoint. The
subsequent geographic replay can derive the eligibility flags from the finite
and nonzero target values; the raw observation and frozen masks have matching
semantics. Target actuals, errors and eligibility must be displayed only at or
after the pinned target time, and hidden on rewind. Historical replay visibility
is a presentation convention for this local dataset.

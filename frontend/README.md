# UrbanFlow AI dashboard

The dashboard uses Vue 3, TypeScript, Vite, Tailwind CSS, ECharts and Lucide. It reads historical METR-LA speeds, frozen forecasts and published held-out test metrics from the local FastAPI service. The replay begins at the first locked-test forecast origin and ends at the last observation.

## Dashboard sections

- **Control Center** provides the geographic replay, current observations, independent selected-sensor and network forecast pins, sensor inspection and the selected-sensor forecast comparison. Individual forecast predictions and target-time results are available together in this section.
- **Model Arena** compares the five models using published held-out MAE and RMSE by horizon and evaluation policy. The multi-horizon bars share a scale. GRU versus DCGRU improvement is `(GRU MAE − DCGRU MAE) / GRU MAE × 100`; the equal-horizon mean averages the three MAEs before calculating improvement.
- **Graph Intelligence** retrieves the verified adjacency from `/api/graph` once. The selected sensor is shared with Control Center. Incoming edges have the sensor as their column/target and outgoing edges have it as their row/source. The neighbor lists exclude self-loops and retain original weights. Speed changes use the exact preceding verified five-minute snapshot, fetching it on demand when absent from the replay cache. Directed connections are graph relationships displayed over neutral roads.
- **Research & Evaluation** summarizes the approved question, methodology, published research findings, limitations and provenance. Quantitative comparisons are derived from the verified metrics API.

Navigation retains the replay cursor, independent pins, selected sensor, model and horizon, evaluation policies and geographic viewport. The map and speed chart retain their containers while hidden and resize only when visible.

## Geographic Control Center

The Control Center retrieves the 207 verified sensor locations and 4,736 OSM highway ways once from the local spatial API. It applies a local equirectangular projection to the road vertices and sensor coordinates using the same horizontal and vertical distance scale. ECharts reuses a static SVG map graphic generated from the original highway lines. A stable scatter series displays individual sensor markers; observation changes update only marker data, preserving the geographic zoom and center. Roads remain neutral and carry no estimated traffic speeds.

The five-minute timeline separates the requested time from the confirmed replay frame. A seek loads the network snapshot and selected sensor's 12-step history in parallel, checks timestamps and canonical sensor alignment, then publishes the complete frame together. Superseded requests are aborted and their responses ignored. During forward or backward seeking, the map, summary, chart and confirmed replay clock remain at their last verified timestamp, with the pending target shown beside the timeline. A failed seek preserves the confirmed frame and can be retried. The 24 most recently acquired network snapshots are held locally for reuse. During automatic playback, forecasts use the last confirmed frame displayed on screen. Manual seeks disable forecast requests until the requested frame is ready, and forecast actuals are hidden immediately when seeking backward before the target. Selection through a marker, search or sensor dropdown updates the inspection and existing forecast controls.

| Observed speed display | Marker |
| --- | --- |
| At least 40 mph | Teal circle |
| 20 to below 40 mph | Amber circle |
| Nonzero below 20 mph | Coral circle |
| Recorded zero | Violet diamond |
| Missing or unavailable | Hollow grey circle |
| Selected sensor | Larger marker with a light outline |

These fixed bands describe observed speed for visualization. Positive-speed marker diameters vary across a fixed visual scale of 0–80 mph and transition over 150 milliseconds on forward steps. The circles remain at their actual sensor positions; zero and unavailable readings retain distinct symbols. Recorded zeros have uncertain meaning. The visible network mean includes finite recorded zeros and excludes unavailable readings. All raw values remain available without clipping or conversion. Use the zoom controls or wheel to zoom, drag the geographic view to pan, and use the reset control to return to the initial view. Hover a marker to inspect its sensor ID, timestamp and observed speed; click it to select the sensor. Full forecast request, pinned target visibility, comparison and locked-test metrics remain available.

METR-LA traffic observations date from 2012. The highway geometry was acquired from modern OpenStreetMap on 18 December 2026. Road proximity does not establish a validated sensor-to-road association, and the map geometry is separate from the DCGRU weighted adjacency. The map displays OpenStreetMap attribution and uses local assets restored as described in [geographic data setup](../data/spatial/README.md). The sensor coordinate CSV remains local and Git-ignored. There are no external map tiles or geographic requests during replay.

### Browser verification

On 18 December 2026, a local Chrome session at 1440 × 1000 verified all 207 markers, road rendering, a real marker click (sensor 717804), hover, button and wheel zoom, drag pan, reset, sensor search (767541), all three playback rates, target visibility and rewind. A recorded-zero observation at sensor 716939 was shown at 2012-06-04 04:40:00. A check at width 390 pixels found no horizontal page overflow. The browser reported zero console warnings and errors. The road and spatial metadata endpoints were each requested once during the navigation and replay sequence.

Representative local development-browser measurements across two warm reloads were 251–313 ms to the first current map canvas, 64–74 ms from marker click to the selected sensor update, and 95–127 ms for ten direct five-minute steps (click to current snapshot and animation frames). Playback first-update times measured 1,087–1,094 ms, 578–590 ms and 341–343 ms at 1×, 2× and 4×, including the configured playback delays and browser automation overhead. The zoom, center and all marker positions were preserved across the replay steps. The final browser resource list contained only local resources. These measurements describe the local verification session.

A follow-up browser check delayed genuine network snapshot responses by 500 ms. Across five distinct replay snapshots and 48 sampled display states at 4×, the map and summary retained all 207 available readings without an unavailable-state flash. The observed timestamp stayed at or before the cursor, the zoom and center were preserved, and rewinding to a cached snapshot required no additional network request. The first forward step changed 205 measured speeds and resized 204 markers using their genuine values.

The subsequent atomic timeline verification delayed the genuine network and history responses by 450 and 750 ms respectively. Long-range forward and backward seeks, a rapid sequence of slider changes, and four distinct playback frames across 63 sampled states kept the clock, map and available-reading summary together, with no incomplete-frame flashes. Seeking backward to 2012-06-18 15:30:00 displayed the verified 207 readings, 11 recorded zeros and the selected sensor's 65 mph measurement once the complete frame arrived.

## Network-wide forecast visualization

Choose **Entire network**, select a model and horizon, and request a network forecast at a confirmed replay origin. The existing `/api/forecasts/network` endpoint returns the 207 canonical sensor predictions from frozen historical archives. The pin retains its model, horizon, origin and target while the replay advances or the selectors change. A new network forecast replaces the pin, and clearing it returns the map to Observed. The selected-sensor forecast and its comparison remain independent. The system visualizes frozen historical predictions rather than performing live model inference.

| Mode | Display |
| --- | --- |
| Observed | Recorded speeds at the confirmed replay timestamp |
| Predicted | The pinned network predictions at the forecast target, available from the origin |
| Target actual | Recorded observations at that exact pinned target |
| Absolute error | Per-sensor absolute differences for eligible targets at that exact pinned target |

The target actual and error modes become available only when both the requested and confirmed replay times reach the pinned target. Rewinding before the target hides actuals, errors and evaluation results immediately. Rewinding before the origin also hides the predictions for both forecast scopes; they reappear when replay reaches their origin again. Each forecast pin can be cleared independently. The target snapshot is reused if the confirmed replay frame matches the target, otherwise the frontend requests that exact timestamp once and caches it for the pin. Superseded and cleared requests are cancelled, and stale results are ignored. The geographic viewport and selected sensor remain stable when switching modes.

Predicted speeds use the same positive-speed bands as observed speeds through 70 mph. Predicted zero is a blue square, negative predictions use a downward triangle, and values above 70 mph use an upward triangle. The exact values remain in mph without clipping. Absolute error uses fixed bands below 2, 2 to below 5, 5 to below 10, and at least 10 mph. A grey square indicates an excluded target, and a hollow grey circle indicates unavailable data. Recorded zero remains a distinct observation category.

Pinned evaluation uses finite nonzero actual targets for the primary policy and all finite actual targets for the zero-inclusive policy. These rules were checked against the masks in the four frozen archives. MAE and RMSE use full-precision prediction errors for eligible observations with available predictions. With zero evaluable observations both metrics are unavailable. Pinned metrics describe one model, origin and horizon across its network, whereas locked-test metrics summarize the published held-out test set. A real example at 2012-06-25 17:35, DCGRU-64 +60 minutes, gives primary eligibility 194/207, MAE 7.019 mph and RMSE 11.907 mph. The zero-inclusive policy gives eligibility 207/207, MAE 9.614 mph and RMSE 16.968 mph.

A local Chromium check at 1440 px measured approximately 181 ms for network request and predicted display, 369 ms to the first 4× replay update, 72 ms for exact target retrieval, 113 ms for the actual mode and 181 ms for the error mode. Road and coordinate data were each fetched once, and the pinned target snapshot was reused. At 390 px the map remained visible without horizontal overflow. These measurements are representative local observations and depend on device and server performance. The observed and target speeds retain the uncertainty of recorded zeros. Geographic roads are contextual, and sensor-point predictions do not establish traffic speeds for entire road segments or causal effects.

## Run locally

Use **Node.js 22.12 or newer within the Node 22 series**. The dependency lockfile was verified on Node 22.22.2. Start FastAPI from the repository root after following the [API setup and artifact restoration guide](../docs/api.md).

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://127.0.0.1:5173). The default API base is `http://127.0.0.1:8000/api`. Set `VITE_API_BASE_URL` with the API path included, then restart Vite or rebuild if using a different backend URL. The standard development and preview commands use port 5173, which is allowed by the local API CORS configuration.

## Demonstrate the final-origin replay

1. Select sensor **773869**, **DCGRU-64**, and **+60 minutes**.
2. Click **Jump to final forecast origin**. The cursor should read **2012-06-27 22:55:00**.
3. Click **Request forecast**. The pinned target is **2012-06-27 23:55:00**. Open **View selected-sensor comparison** to scroll to the five predictions within Control Center.
4. Advance in five-minute steps to **23:50**. The target observation, absolute error and eligibility stay hidden.
5. Step to **23:55**. The matching actual, error and both eligibility flags become visible. The chart adds a discrete target observation marker. Rewind one step to hide them again. All five models and all three horizons share the final origin at 22:55. The saved +15, +30, and +60 minute targets are 23:10, 23:25, and 23:55, respectively. New forecast requests are disabled after 22:55, while existing pins remain visible through the final observation. Use the jump button to return to the final valid origin.
6. In Model Arena's **Locked-test performance**, select a horizon, metric and evaluation policy to compare the original published MAE and RMSE (mph). These aggregate values apply to the test set under the chosen mask. The primary policy excludes finite exact-zero targets because their meaning is uncertain. The zero-inclusive policy includes all finite targets, including zeros.

The chart plots up to 12 recorded speeds for the selected sensor. It plots the pin's discrete markers for the selected sensor when the target is inside the displayed history or within its forecast horizon after the latest observation. Older pins remain available in the forecast panel. Absolute error uses the full-precision values before display rounding. A recorded zero stays at zero. Missing readings appear as chart gaps or explicit missing values. Dataset timestamps have no timezone. The frontend controls visibility in the historical replay, while the local API response contains the frozen actual and masks.

## Verify

```powershell
npm test
npm run typecheck
npm run build
npm run preview
```

Stop the development server before starting preview. From the repository root, run `python -m pytest -q` with the verified METR-LA CSV and frozen prediction archives to exercise the backend and scientific regression suite.


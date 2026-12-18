# UrbanFlow AI dashboard

The dashboard uses Vue 3, TypeScript, Vite, Tailwind CSS, ECharts and Lucide. It reads historical METR-LA speeds, frozen forecasts and published held-out test metrics from the local FastAPI service. The replay begins at the first locked-test forecast origin and ends at the last observation.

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
3. Click **Request forecast**. The pinned target is **2012-06-27 23:55:00**. Forecast comparison shows the five predictions for this same case.
4. Advance in five-minute steps to **23:50**. The target observation, absolute error and eligibility stay hidden.
5. Step to **23:55**. The matching actual, error and both eligibility flags become visible. The chart adds a discrete target observation marker. Rewind one step to hide them again. All five models and all three horizons share the final origin at 22:55. The saved +15, +30, and +60 minute targets are 23:10, 23:25, and 23:55, respectively. New forecast requests are disabled after 22:55, while existing pins remain visible through the final observation. Use the jump button to return to the final valid origin.
6. In **Locked-test performance**, select a horizon and switch the evaluation policy to compare the original published MAE and RMSE (mph). These aggregate values apply to the test set under the chosen mask. The primary policy excludes finite exact-zero targets because their meaning is uncertain. The zero-inclusive policy includes all finite targets, including zeros.

The chart plots up to 12 recorded speeds for the selected sensor. It plots the pin's discrete markers for the selected sensor when the target is inside the displayed history or within its forecast horizon after the latest observation. Older pins remain available in the forecast panel. Absolute error uses the full-precision values before display rounding. A recorded zero stays at zero. Missing readings appear as chart gaps or explicit missing values. Dataset timestamps have no timezone. The frontend controls visibility in the historical replay, while the local API response contains the frozen actual and masks.

## Verify

```powershell
npm test
npm run typecheck
npm run build
npm run preview
```

Stop the development server before starting preview. From the repository root, run `python -m pytest -q` with the verified METR-LA CSV and frozen prediction archives to exercise the backend and scientific regression suite.


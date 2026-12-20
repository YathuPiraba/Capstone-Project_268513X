"""Read-only FastAPI application for the METR-LA replay."""

import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from backend.replay import load_replay, speed, timestamp_text
from backend.graph import load_graph
from backend.spatial import load_spatial
from src.evaluation.comparison import MODEL_LABELS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORS = ("http://localhost:5173", "http://127.0.0.1:5173")
MAX_HISTORY = 288
TIMESTAMP_FORMAT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?")
Horizon = Literal[15, 30, 60]
Model = Literal["persistence", "historical_average", "xgboost", "gru", "dcrnn"]
Policy = Literal["finite_nonzero_targets", "all_finite_targets_including_zeros"]


class Error(BaseModel):
    detail: str


class Health(BaseModel):
    status: Literal["ready"] = "ready"


class Bounds(BaseModel):
    start: str
    end: str


class Metadata(BaseModel):
    mode: Literal["historical_replay_frozen_forecasts"] = "historical_replay_frozen_forecasts"
    timestamp_convention: Literal["timezone-naive"] = "timezone-naive"
    speed_unit: Literal["mph"] = "mph"
    cadence_minutes: Literal[5] = 5
    sensor_ids: tuple[str, ...]
    models: dict[Model, str]
    horizon_minutes: tuple[Horizon, ...]
    forecast_origins: Bounds
    observations: Bounds
    max_history_steps: int
    data_sha256: str
    source_artifact_sha256: dict[str, str]


class Observation(BaseModel):
    timestamp: str
    sensor_id: str
    speed_mph: float | None


class Forecast(BaseModel):
    sensor_id: str
    model: Model
    horizon_minutes: Horizon
    origin_timestamp: str
    target_timestamp: str
    prediction_mph: float | None
    actual_mph: float | None
    primary_nonzero_mask: bool
    finite_including_zero_mask: bool


class SensorPrediction(BaseModel):
    sensor_id: str
    prediction_mph: float | None


class NetworkForecast(BaseModel):
    model: Model
    horizon_minutes: Horizon
    origin_timestamp: str
    target_timestamp: str
    forecasts: list[SensorPrediction]


class Metric(BaseModel):
    model_config = ConfigDict(frozen=True)
    model: Model
    model_label: str
    horizon_minutes: Horizon
    mask_policy: Policy
    eligible_count: int
    excluded_count: int
    mae_mph: float | None
    rmse_mph: float | None


class Metrics(BaseModel):
    model_config = ConfigDict(frozen=True)
    metrics: tuple[Metric, ...]


def lookup(index, value: str, label: str) -> int:
    try:
        return index[value]
    except KeyError:
        raise HTTPException(404, f"Unknown {label}: {value}") from None


def timestamp_key(value: str) -> str:
    try:
        if not TIMESTAMP_FORMAT.fullmatch(value):
            raise ValueError
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise HTTPException(422, "Use an ISO 8601 timestamp without a timezone") from None
    return parsed.isoformat()


def forecast_index(data, origin_timestamp: str, horizon_minutes: int) -> tuple[int, int]:
    if horizon_minutes not in data.horizons:
        raise HTTPException(422, "horizon_minutes must be 15, 30 or 60")
    row = lookup(data.origin_index, timestamp_key(origin_timestamp), "forecast origin")
    return row, data.horizons.index(horizon_minutes)


def create_app(
    root: Path | None = None,
    csv_path: Path | None = None,
    cors_origins: tuple[str, ...] = DEFAULT_CORS,
) -> FastAPI:
    root = Path(root or os.environ.get("URBANFLOW_DATA_ROOT", ROOT)).resolve()
    csv_path = Path(csv_path or os.environ.get(
        "URBANFLOW_METR_LA_CSV", "data/raw/metr-la/METR-LA.csv"
    ))
    if not csv_path.is_absolute():
        csv_path = root / csv_path

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.replay, published = load_replay(root, csv_path)
        application.state.spatial = load_spatial(root, application.state.replay.sensors)
        application.state.graph = load_graph(root, application.state.replay.sensors)
        application.state.metrics = Metrics(metrics=tuple(
            Metric.model_validate({
                **row, "mae_mph": speed(row["mae_mph"]) if row["mae_mph"] is not None else None,
                "rmse_mph": speed(row["rmse_mph"]) if row["rmse_mph"] is not None else None,
            })
            for row in published["metrics"]
        ))
        yield

    application = FastAPI(
        title="UrbanFlow AI Historical Replay",
        description="Historical METR-LA observations and frozen held-out model forecasts.",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET"],
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
        )
        return JSONResponse(status_code=422, content=Error(detail=detail).model_dump())

    @application.get("/api/health")
    def health() -> Health:
        """Readiness after successful validation and loading at startup."""
        return Health()

    @application.get("/api/metadata")
    def metadata(request: Request) -> Metadata:
        """Replay bounds, supported selections, units and provenance."""
        data = request.app.state.replay
        return Metadata(
            sensor_ids=data.sensors, models=MODEL_LABELS, horizon_minutes=data.horizons,
            forecast_origins=Bounds(
                start=timestamp_text(data.origins[0]), end=timestamp_text(data.origins[-1]),
            ),
            observations=Bounds(
                start=timestamp_text(data.observation_times[0]),
                end=timestamp_text(data.observation_times[-1]),
            ),
            max_history_steps=MAX_HISTORY,
            data_sha256=data.data_sha256, source_artifact_sha256=dict(data.artifact_hashes),
        )

    errors = {404: {"model": Error}, 422: {"model": Error}}

    spatial_errors = {503: {"model": Error}}

    @application.get("/api/spatial/metadata", responses=spatial_errors)
    def spatial_metadata(request: Request) -> dict:
        """Verified sensor coordinates, geographic bounds and asset provenance."""
        spatial = request.app.state.spatial
        if spatial is None:
            raise HTTPException(503, "Restore the local geographic assets to enable spatial endpoints")
        return spatial.metadata

    @application.get("/api/spatial/roads", responses=spatial_errors)
    def spatial_roads(request: Request) -> dict:
        """Local OpenStreetMap highway GeoJSON."""
        spatial = request.app.state.spatial
        if spatial is None:
            raise HTTPException(503, "Restore the local geographic assets to enable spatial endpoints")
        return spatial.roads

    @application.get("/api/graph", responses=spatial_errors)
    def graph(request: Request) -> dict:
        """Verified directed edges, including the source self-loops."""
        if request.app.state.graph is None:
            raise HTTPException(503, "Restore the verified METR-LA adjacency to enable graph inspection")
        return request.app.state.graph

    @application.get("/api/observations", responses=errors)
    def observations(
        request: Request,
        timestamp: Annotated[str, Query(description="Timezone-naive ISO 8601 replay cursor")],
        sensor_id: str | None = None,
        history_steps: Annotated[int, Query(ge=1, le=MAX_HISTORY)] = 1,
    ) -> list[Observation]:
        """Snapshot in canonical sensor order, or inclusive single-sensor history."""
        data = request.app.state.replay
        row = lookup(data.observation_index, timestamp_key(timestamp), "observation timestamp")
        if sensor_id is None:
            if history_steps != 1:
                raise HTTPException(422, "sensor_id is required for observation history")
            return [
                Observation(timestamp=timestamp_text(data.observation_times[row]),
                            sensor_id=sensor, speed_mph=speed(data.observations[row, col]))
                for col, sensor in enumerate(data.sensors)
            ]
        col = lookup(data.sensor_index, sensor_id, "sensor_id")
        return [
            Observation(timestamp=timestamp_text(data.observation_times[i]),
                        sensor_id=sensor_id, speed_mph=speed(data.observations[i, col]))
            for i in range(max(0, row - history_steps + 1), row + 1)
        ]

    @application.get("/api/forecasts", responses=errors)
    def forecasts(
        request: Request,
        origin_timestamp: Annotated[str, Query(description="Timezone-naive ISO 8601 forecast origin")],
        sensor_id: str,
        model: Model,
        horizon_minutes: Annotated[int, Query(description="Forecast minutes: 15, 30 or 60")],
    ) -> Forecast:
        """Return one frozen forecast. Reveal its actual only when replay reaches the target."""
        data = request.app.state.replay
        row, horizon = forecast_index(data, origin_timestamp, horizon_minutes)
        col = lookup(data.sensor_index, sensor_id, "sensor_id")
        cell = (row, horizon, col)
        return Forecast(
            sensor_id=sensor_id, model=model, horizon_minutes=horizon_minutes,
            origin_timestamp=timestamp_text(data.origins[row]),
            target_timestamp=timestamp_text(data.targets[cell[:2]]),
            prediction_mph=speed(data.predictions[model][cell]), actual_mph=speed(data.actual[cell]),
            primary_nonzero_mask=bool(data.primary_mask[cell]),
            finite_including_zero_mask=bool(data.sensitivity_mask[cell]),
        )

    @application.get("/api/forecasts/network", responses=errors)
    def network_forecast(
        request: Request,
        origin_timestamp: Annotated[str, Query(description="Timezone-naive ISO 8601 forecast origin")],
        model: Model,
        horizon_minutes: Annotated[int, Query(description="Forecast minutes: 15, 30 or 60")],
    ) -> NetworkForecast:
        """Return frozen predictions for the canonical sensor network."""
        data = request.app.state.replay
        row, horizon = forecast_index(data, origin_timestamp, horizon_minutes)
        return NetworkForecast(
            model=model, horizon_minutes=horizon_minutes,
            origin_timestamp=timestamp_text(data.origins[row]),
            target_timestamp=timestamp_text(data.targets[row, horizon]),
            forecasts=[SensorPrediction(sensor_id=sensor, prediction_mph=speed(value))
                       for sensor, value in zip(data.sensors, data.predictions[model][row, horizon], strict=True)],
        )

    @application.get("/api/metrics")
    def metrics(request: Request) -> Metrics:
        """Published per-model, per-horizon MAE and RMSE under both masks."""
        return request.app.state.metrics

    return application


app = create_app()

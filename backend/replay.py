"""Load the verified, frozen inputs for historical replay."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from src.data.inspection import inspect_timestamps, load_speed_data
from src.evaluation.comparison import (
    PRIMARY_POLICY,
    SENSITIVITY_POLICY,
    file_sha256,
    load_and_validate_artifacts,
)


def timestamp_text(value: np.datetime64) -> str:
    return np.datetime_as_string(value, unit="s")


def speed(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


@dataclass(frozen=True)
class Replay:
    sensors: tuple[str, ...]
    horizons: tuple[int, ...]
    origins: np.ndarray
    targets: np.ndarray
    observation_times: np.ndarray
    observations: np.ndarray
    predictions: Mapping[str, np.ndarray]
    actual: np.ndarray
    primary_mask: np.ndarray
    sensitivity_mask: np.ndarray
    sensor_index: Mapping[str, int]
    origin_index: Mapping[str, int]
    observation_index: Mapping[str, int]
    data_sha256: str
    artifact_hashes: Mapping[str, str]


def load_replay(root: Path, csv_path: Path) -> tuple[Replay, dict]:
    data = load_and_validate_artifacts(root)
    published = json.loads(
        (root / "results/task08_comparison/overall_metrics.json").read_text(encoding="utf-8")
    )
    if (published["source_artifact_sha256"] != data.artifact_hashes
            or published["data_sha256"] != data.data_sha256):
        raise ValueError("Task 08 metrics and replay input hashes disagree")
    if file_sha256(csv_path) != data.data_sha256:
        raise ValueError(f"METR-LA source SHA-256 mismatch: {csv_path}")
    frame = load_speed_data(csv_path)
    report = inspect_timestamps(frame.index)
    sensors = tuple(map(str, data.sensor_ids))
    if tuple(frame.columns) != sensors:
        raise ValueError("METR-LA sensor order disagrees with the frozen predictions")
    if (frame.index.tz is not None or report.row_count != data.split_rows["test"][1]
            or report.irregular_interval_count):
        raise ValueError("Expected the complete timezone-naive five-minute METR-LA timeline")

    times = frame.index.to_numpy(copy=True)
    origins = data.forecast_origin_timestamps
    targets = data.target_timestamps
    if not np.all(np.diff(origins) == np.timedelta64(5, "m")):
        raise ValueError("Forecast origins do not follow a five-minute cadence")
    np.testing.assert_array_equal(targets, origins[:, None] + data.horizons.astype("timedelta64[m]"))
    observation_index = {timestamp_text(value): i for i, value in enumerate(times)}
    if timestamp_text(origins[0]) not in observation_index:
        raise ValueError("Forecast origins do not align with the METR-LA timeline")
    target_rows = np.array(
        [[observation_index[timestamp_text(value)] for value in row] for row in targets]
    )
    observations = frame.to_numpy(copy=True)
    # Compare the CSV observations in the precision used by the frozen targets.
    np.testing.assert_array_equal(observations[target_rows].astype(data.targets.dtype), data.targets)
    primary = data.masks[PRIMARY_POLICY]
    sensitivity = data.masks[SENSITIVITY_POLICY]
    for array in (times, observations, origins, targets, data.targets, primary,
                  sensitivity, *data.predictions.values()):
        array.setflags(write=False)

    return Replay(
        sensors=sensors,
        horizons=tuple(map(int, data.horizons)),
        origins=origins,
        targets=targets,
        observation_times=times,
        observations=observations,
        predictions=MappingProxyType(data.predictions),
        actual=data.targets,
        primary_mask=primary,
        sensitivity_mask=sensitivity,
        sensor_index=MappingProxyType({sensor: i for i, sensor in enumerate(sensors)}),
        origin_index=MappingProxyType({timestamp_text(value): i for i, value in enumerate(origins)}),
        observation_index=MappingProxyType(observation_index),
        data_sha256=data.data_sha256,
        artifact_hashes=MappingProxyType(data.artifact_hashes),
    ), published

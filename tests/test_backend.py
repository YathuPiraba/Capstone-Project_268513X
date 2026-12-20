"""Task 09 API contract and frozen-artifact integration checks."""

import json
import ipaddress
import socket

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as api
from backend.replay import Replay
from src.evaluation.comparison import PREDICTION_KEYS, artifact_specs
from src.data.inspection import load_graph_bundle


@pytest.fixture
def sample(monkeypatch, tmp_path):
    start = "2012-06-04T04:40:00"
    times = np.arange(
        np.datetime64(start, "m"), np.datetime64("2012-06-04T05:45", "m"), np.timedelta64(5, "m")
    )
    targets = times[[3, 6, 12]][None, :]
    actual = np.array([[[0.0], [np.nan], [50.0]]])
    observations = np.full((len(times), 1), 50.0)
    observations[[3, 6], 0] = [0.0, np.nan]
    data = Replay(
        sensors=("007",), horizons=(15, 30, 60), origins=times[:1], targets=targets,
        observation_times=times, observations=observations, actual=actual,
        predictions={model: np.full_like(actual, i + 30.0)
                     for i, model in enumerate(PREDICTION_KEYS)},
        primary_mask=np.isfinite(actual) & (actual != 0), sensitivity_mask=np.isfinite(actual),
        sensor_index={"007": 0}, origin_index={start: 0},
        observation_index={api.timestamp_text(t): i for i, t in enumerate(times)},
        data_sha256="sample", artifact_hashes={},
    )
    calls = []

    def load(root, csv):
        calls.append((root, csv))
        return data, {"metrics": []}

    monkeypatch.setattr(api, "load_replay", load)
    with TestClient(api.create_app(root=tmp_path)) as client:
        yield client, data
    assert len(calls) == 1


def forecast_params(origin="2012-06-04T04:40:00", sensor="007", model="gru", horizon=15):
    return dict(origin_timestamp=origin, sensor_id=sensor, model=model, horizon_minutes=horizon)


def test_replay_contract(sample):
    client, data = sample
    assert client.get("/api/health").json() == {"status": "ready"}
    metadata = client.get("/api/metadata").json()
    assert metadata["forecast_origins"]["end"] == "2012-06-04T04:40:00"
    assert metadata["observations"]["end"] == "2012-06-04T05:40:00"
    for model, predictions in data.predictions.items():
        for index, horizon in enumerate(data.horizons):
            response = client.get("/api/forecasts", params=forecast_params(model=model, horizon=horizon))
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["prediction_mph"] == predictions[0, index, 0]
            assert body["actual_mph"] == [0.0, None, 50.0][index]
            assert body["primary_nonzero_mask"] is (index == 2)
            assert body["finite_including_zero_mask"] is (index != 1)
            assert body["origin_timestamp"] == metadata["forecast_origins"]["end"]
            assert body["target_timestamp"] == api.timestamp_text(data.targets[0, index])

    history = client.get("/api/observations", params={
        "timestamp": metadata["observations"]["end"], "sensor_id": "007", "history_steps": 13,
    }).json()
    assert [history[i]["speed_mph"] for i in (3, 6, 12)] == [0.0, None, 50.0]
    assert history[-1]["timestamp"] == metadata["observations"]["end"]


def test_invalid_requests_and_cors(sample):
    client, _ = sample
    for params, status in (
        (forecast_params(sensor="7"), 404), (forecast_params(origin="2012-06-04T05:40:00"), 404),
        (forecast_params(horizon=5), 422), (forecast_params(model="other"), 422),
        (forecast_params(origin="2012-06-04T04:40:00Z"), 422),
        (forecast_params(origin="bad"), 422),
    ):
        response = client.get("/api/forecasts", params=params)
        assert response.status_code == status
        assert isinstance(response.json()["detail"], str)

    for history in (0, 2, 289):
        response = client.get("/api/observations", params={
            "timestamp": "2012-06-04T04:40:00", "history_steps": history,
        })
        assert response.status_code == 422
        assert isinstance(response.json()["detail"], str)
    for origin in ("http://localhost:5173", "https://example.com"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == (
            origin if origin.startswith("http://localhost") else None
        )
    schema = client.get("/openapi.json").json()
    assert {"Forecast", "Metadata", "Metrics", "Observation", "Health", "Error"} <= set(
        schema["components"]["schemas"]
    )


def test_network_forecast_contract(sample):
    client, data = sample
    for model, predictions in data.predictions.items():
        for index, horizon in enumerate(data.horizons):
            params = forecast_params(model=model, horizon=horizon)
            params.pop("sensor_id")
            response = client.get("/api/forecasts/network", params=params)
            assert response.status_code == 200
            assert response.json() == {
                "model": model, "horizon_minutes": horizon,
                "origin_timestamp": params["origin_timestamp"],
                "target_timestamp": api.timestamp_text(data.targets[0, index]),
                "forecasts": [{"sensor_id": "007", "prediction_mph": float(predictions[0, index, 0])}],
            }
    for overrides, status in (({"model": "other"}, 422), ({"horizon_minutes": 5}, 422),
                              ({"origin_timestamp": "bad"}, 422),
                              ({"origin_timestamp": "2012-06-04T04:40:00Z"}, 422),
                              ({"origin_timestamp": "2012-06-04T05:40:00"}, 404)):
        params = {"model": "gru", "horizon_minutes": 15, "origin_timestamp": "2012-06-04T04:40:00"}
        response = client.get("/api/forecasts/network", params={**params, **overrides})
        assert response.status_code == status
    for endpoint in ("metadata", "roads"):
        assert client.get(f"/api/spatial/{endpoint}").status_code == 503
    assert client.get("/api/graph").status_code == 503


def test_startup_fails_for_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing prediction artifact"):
        with TestClient(api.create_app(root=tmp_path)):
            pytest.fail("Service accepted requests without its frozen predictions")


def test_startup_rejects_modified_frozen_input(tmp_path):
    for local, source in zip(artifact_specs(tmp_path), artifact_specs(api.ROOT), strict=True):
        local.artifact_path.parent.mkdir(parents=True)
        local.artifact_path.write_bytes(b"modified archive")
        local.manifest_path.parent.mkdir(parents=True)
        local.manifest_path.write_bytes(source.manifest_path.read_bytes())
    with pytest.raises(ValueError, match="Prediction SHA-256 mismatch"):
        with TestClient(api.create_app(root=tmp_path)):
            pytest.fail("Service accepted a modified prediction archive")


def test_real_artifact_replay(monkeypatch):
    root = api.ROOT
    specs = artifact_specs(root)
    csv = root / "data/raw/metr-la/METR-LA.csv"
    if not all(path.is_file() for path in [csv, *(s.artifact_path for s in specs)]):
        pytest.skip("Verified local METR-LA CSV and all four frozen prediction archives are required")
    connect = socket.socket.connect

    def local_connection_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            host = address[0]
            assert host == "localhost" or ipaddress.ip_address(host).is_loopback, host
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_connection_only)
    load_spatial = api.load_spatial
    spatial_loads = []

    def count_spatial_load(root, sensors):
        spatial_loads.append(root)
        return load_spatial(root, sensors)

    monkeypatch.setattr(api, "load_spatial", count_spatial_load)
    published = json.loads((root / "results/task08_comparison/overall_metrics.json").read_text())
    with TestClient(api.create_app(root=root, csv_path=csv)) as client:
        assert client.get("/api/health").json() == {"status": "ready"}
        assert client.get("/api/metrics").json() == {"metrics": published["metrics"]}
        metadata = client.get("/api/metadata").json()
        assert metadata["source_artifact_sha256"] == published["source_artifact_sha256"]
        assert len(metadata["sensor_ids"]) == 207
        graph_response = client.get("/api/graph")
        assert graph_response.status_code == 200
        graph = graph_response.json()
        bundle = load_graph_bundle(root / "data/raw/metr-la/adj_mx_METR-LA.pkl")
        assert graph["sensor_ids"] == bundle.sensor_ids == metadata["sensor_ids"]
        reconstructed = np.zeros_like(bundle.adjacency)
        for edge in graph["edges"]:
            source, target = (bundle.sensor_id_to_index[edge[key]] for key in ("source", "target"))
            assert reconstructed[source, target] == 0
            reconstructed[source, target] = edge["weight"]
        np.testing.assert_array_equal(reconstructed, bundle.adjacency)
        assert graph["edge_count"] == 1722 and graph["non_self_edge_count"] == 1515 and graph["self_loop_count"] == 207
        assert graph["density_including_self"] == np.count_nonzero(reconstructed) / 207**2
        non_self = (reconstructed != 0) & ~np.eye(207, dtype=bool)
        assert graph["density_excluding_self"] == int(non_self.sum()) / (207 * 206)
        assert graph["zero_non_self_in_degree"] == int((non_self.sum(axis=0) == 0).sum())
        assert graph["zero_non_self_out_degree"] == int((non_self.sum(axis=1) == 0).sum())
        spatial_dir = root / "data/spatial"
        if (spatial_dir / "sensors.csv").is_file():
            spatial_response = client.get("/api/spatial/metadata")
            assert spatial_response.status_code == 200, spatial_response.text
            spatial = spatial_response.json()
            assert [sensor["sensor_id"] for sensor in spatial["sensors"]] == metadata["sensor_ids"]
            assert spatial["provenance"] == json.loads((spatial_dir / "manifest.json").read_text(encoding="utf-8"))
            road_response = client.get("/api/spatial/roads")
            assert road_response.status_code == 200
            assert road_response.json() == json.loads((spatial_dir / "highways.geojson").read_text(encoding="utf-8"))
        for spec in specs:
            with np.load(spec.artifact_path, allow_pickle=False) as frozen:
                assert metadata["sensor_ids"] == frozen["sensor_ids"].tolist()
                target_values = frozen["targets_mph"]
                np.testing.assert_array_equal(np.isfinite(target_values), frozen["finite_including_zero_mask"])
                np.testing.assert_array_equal(np.isfinite(target_values) & (target_values != 0), frozen["primary_nonzero_mask"])
                origin_count = len(frozen["forecast_origin_timestamps"])
                cases = (("start", 0, 0), (None, origin_count // 3, 103),
                         (None, 2 * origin_count // 3, 153), ("end", -1, -1))
                for endpoint, row, col in cases:
                    origin = api.timestamp_text(frozen["forecast_origin_timestamps"][row])
                    if endpoint is not None:
                        assert origin == metadata["forecast_origins"][endpoint]
                    for model in spec.models:
                        for i, horizon in enumerate((15, 30, 60)):
                            response = client.get("/api/forecasts", params=forecast_params(
                                origin, metadata["sensor_ids"][col], model, horizon,
                            ))
                            assert response.status_code == 200, response.text
                            result = response.json()
                            cell = (row, i, col)
                            assert result["prediction_mph"] == float(frozen[PREDICTION_KEYS[model]][cell])
                            assert result["target_timestamp"] == api.timestamp_text(frozen["target_timestamps"][row, i])
                            assert result["primary_nonzero_mask"] is bool(frozen["primary_nonzero_mask"][cell])
                            assert result["finite_including_zero_mask"] is bool(frozen["finite_including_zero_mask"][cell])
                            actual = frozen["targets_mph"][cell]
                            assert result["actual_mph"] == (float(actual) if np.isfinite(actual) else None)
                            network = client.get("/api/forecasts/network", params={
                                "origin_timestamp": origin, "model": model,
                                "horizon_minutes": horizon,
                            })
                            assert network.status_code == 200, network.text
                            response = network.json()
                            expected_predictions = frozen[PREDICTION_KEYS[model]][row, i]
                            assert response == {
                                "model": model, "horizon_minutes": horizon,
                                "origin_timestamp": origin, "target_timestamp": result["target_timestamp"],
                                "forecasts": [
                                    {"sensor_id": sensor, "prediction_mph": api.speed(value)}
                                    for sensor, value in zip(metadata["sensor_ids"], expected_predictions, strict=True)
                                ],
                            }
                            target = client.get("/api/observations", params={
                                "timestamp": response["target_timestamp"],
                            }).json()
                            assert [item["sensor_id"] for item in target] == metadata["sensor_ids"]
                            assert all(item["timestamp"] == response["target_timestamp"] for item in target)
                            actuals = np.array([item["speed_mph"] for item in target], dtype=frozen["targets_mph"].dtype)
                            np.testing.assert_array_equal(actuals, frozen["targets_mph"][row, i])
                            np.testing.assert_array_equal(np.isfinite(actuals), frozen["finite_including_zero_mask"][row, i])
                            np.testing.assert_array_equal(np.isfinite(actuals) & (actuals != 0), frozen["primary_nonzero_mask"][row, i])
        timestamp = metadata["observations"]["end"]
        observations = client.get("/api/observations", params={"timestamp": timestamp}).json()
        assert [item["sensor_id"] for item in observations] == metadata["sensor_ids"]
        assert all(item["timestamp"] == metadata["observations"]["end"] for item in observations)
        assert spatial_loads == [root]

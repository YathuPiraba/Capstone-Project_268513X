"""Geographic source and validation checks for the local asset loader."""

import copy
import json
from pathlib import Path
import shutil

import pytest

from backend.spatial import HIGHWAYS, load_spatial, read_sensors, road_segments


def test_verified_sensor_coordinates():
    root = Path(__file__).resolve().parents[1]
    path = root / "data/spatial/sensors.csv"
    if not path.is_file():
        pytest.skip("Restore the pinned METR-LA sensor coordinate CSV locally")
    ids = tuple((root / "data/raw/metr-la/graph_sensor_ids.txt").read_text().split(","))
    sensors = read_sensors(path, ids)
    assert len(sensors) == 207
    assert tuple(sensor["sensor_id"] for sensor in sensors) == ids
    with pytest.raises(ValueError, match="canonical replay order"):
        read_sensors(path, tuple(reversed(ids)))


def test_real_highway_geometry():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/spatial"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    roads = json.loads((directory / "highways.geojson").read_text(encoding="utf-8"))
    _, _, vertices = road_segments(roads)
    assert len(roads["features"]) == manifest["roads"]["feature_count"]
    assert vertices == manifest["roads"]["vertex_count"]
    assert {feature["properties"]["highway"] for feature in roads["features"]} <= HIGHWAYS
    assert len({feature["properties"]["osm_id"] for feature in roads["features"]}) == len(roads["features"])
    assert roads["attribution"] == manifest["roads"]["attribution"]
    assert roads["license"] == manifest["roads"]["license"]
    if not (directory / "sensors.csv").is_file():
        pytest.skip("Restore the pinned METR-LA coordinate CSV locally for proximity verification")
    ids = tuple((root / "data/raw/metr-la/graph_sensor_ids.txt").read_text().split(","))
    spatial = load_spatial(root, ids)
    assert spatial is not None
    assert spatial.roads == roads
    assert spatial.metadata["provenance"]["roads"]["proximity"]["within_50_metres"] == 207
    assert tuple(sensor["sensor_id"] for sensor in spatial.metadata["sensors"]) == ids


def test_geographic_validation_rejects_corruption(tmp_path):
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/spatial"
    roads = json.loads((directory / "highways.geojson").read_text(encoding="utf-8"))
    feature = roads["features"][0]
    with pytest.raises(ValueError, match="duplicate"):
        road_segments({"type": "FeatureCollection", "features": [feature, feature]})
    invalid = copy.deepcopy(feature)
    invalid["properties"]["highway"] = "residential"
    with pytest.raises(ValueError, match="highway feature"):
        road_segments({"type": "FeatureCollection", "features": [invalid]})
    invalid = copy.deepcopy(feature)
    invalid["geometry"]["coordinates"][0][0] = 181
    with pytest.raises(ValueError, match="Invalid coordinates"):
        road_segments({"type": "FeatureCollection", "features": [invalid]})
    if not (directory / "sensors.csv").is_file():
        pytest.skip("Restore the pinned METR-LA coordinate CSV locally for checksum verification")
    restored = tmp_path / "data/spatial"
    restored.mkdir(parents=True)
    shutil.copyfile(directory / "sensors.csv", restored / "sensors.csv")
    shutil.copyfile(directory / "manifest.json", restored / "manifest.json")
    (restored / "highways.geojson").write_bytes((directory / "highways.geojson").read_bytes() + b"\n")
    ids = tuple((root / "data/raw/metr-la/graph_sensor_ids.txt").read_text().split(","))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_spatial(tmp_path, ids)

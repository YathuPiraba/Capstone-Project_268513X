"""Validate and load the separate geographic context for historical replay."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.evaluation.comparison import file_sha256


BOUNDS = (34.03, -118.55, 34.24, -118.16)  # south, west, north, east
HIGHWAYS = frozenset({"motorway", "motorway_link", "trunk", "trunk_link"})
COORDINATE_SHA256 = "6c5e1b3d2a9462d2dbf7f8031fa62fd5e16c6000e4a1cbe8c0023c55ccc8c5c0"
COORDINATE_REVISION = "602afd9d767d3aa1c9b3eac51710d6aeee12c227"
COORDINATE_SOURCE = (
    f"https://github.com/liyaguang/DCRNN/blob/{COORDINATE_REVISION}/"
    "data/sensor_graph/graph_sensor_locations.csv"
)
OVERPASS_QUERY = (
    '[out:json][timeout:60];way["highway"~"^(motorway|motorway_link|trunk|trunk_link)$"]'
    '(34.03,-118.55,34.24,-118.16);out geom;'
)


@dataclass(frozen=True)
class Spatial:
    metadata: dict
    roads: dict


def read_sensors(path: Path, sensor_ids: tuple[str, ...]) -> list[dict]:
    if file_sha256(path).lower() != COORDINATE_SHA256:
        raise ValueError("METR-LA coordinate SHA-256 mismatch")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["index", "sensor_id", "latitude", "longitude"]:
            raise ValueError("Unexpected METR-LA coordinate columns")
        rows = list(reader)
    if len(rows) != 207 or tuple(row["sensor_id"] for row in rows) != sensor_ids:
        raise ValueError("Coordinate sensor IDs disagree with canonical replay order")
    if len(set(sensor_ids)) != 207:
        raise ValueError("Expected 207 unique sensor IDs")
    south, west, north, east = BOUNDS
    sensors = []
    for index, row in enumerate(rows):
        latitude, longitude = float(row["latitude"]), float(row["longitude"])
        if int(row["index"]) != index or not (south <= latitude <= north and west <= longitude <= east):
            raise ValueError(f"Invalid geographic coordinates or index for {row['sensor_id']}")
        sensors.append({"sensor_id": row["sensor_id"], "latitude": latitude, "longitude": longitude})
    return sensors


def road_segments(roads: dict) -> tuple[np.ndarray, np.ndarray, int]:
    if roads.get("type") != "FeatureCollection" or not roads.get("features"):
        raise ValueError("Expected a nonempty GeoJSON FeatureCollection")
    lines = []
    ids = set()
    for feature in roads["features"]:
        properties = feature["properties"]
        geometry = feature["geometry"]
        osm_id = properties["osm_id"]
        if (feature.get("type") != "Feature" or geometry.get("type") != "LineString"
                or type(osm_id) is not int or osm_id <= 0 or osm_id in ids
                or properties.get("highway") not in HIGHWAYS):
            raise ValueError("Invalid or duplicate OSM highway feature")
        ids.add(osm_id)
        coordinates = np.asarray(geometry["coordinates"], dtype=float)
        if (coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 2
                or not np.isfinite(coordinates).all()
                or (np.abs(coordinates[:, 0]) > 180).any()
                or (np.abs(coordinates[:, 1]) > 90).any()
                or not np.any(np.diff(coordinates, axis=0))):
            raise ValueError(f"Invalid coordinates for OSM way {osm_id}")
        lines.append(coordinates)
    return (np.concatenate([line[:-1] for line in lines]),
            np.concatenate([line[1:] for line in lines]), sum(map(len, lines)))


def proximity(sensors: list[dict], starts: np.ndarray, ends: np.ndarray) -> dict:
    """Approximate local point-to-line distances in metres using each sensor's latitude."""
    distances = []
    metres_per_degree = math.pi * 6_371_008.8 / 180
    for sensor in sensors:
        point = np.array([sensor["longitude"], sensor["latitude"]])
        scale = metres_per_degree * np.array([math.cos(math.radians(point[1])), 1.0])
        a = (starts - point) * scale
        delta = (ends - starts) * scale
        length_squared = np.sum(delta ** 2, axis=1)
        fraction = np.divide(-np.sum(a * delta, axis=1), length_squared,
                             out=np.zeros_like(length_squared), where=length_squared > 0)
        nearest = a + np.clip(fraction, 0, 1)[:, None] * delta
        distances.append(float(np.min(np.linalg.norm(nearest, axis=1))))
    return {"within_50_metres": sum(value <= 50 for value in distances),
            "median_metres": float(np.median(distances)), "maximum_metres": max(distances)}


def load_spatial(root: Path, sensor_ids: tuple[str, ...]) -> Spatial | None:
    directory = root / "data/spatial"
    paths = [directory / name for name in ("sensors.csv", "highways.geojson", "manifest.json")]
    if not all(path.is_file() for path in paths):
        return None
    sensor_path, road_path, manifest_path = paths
    sensors = read_sensors(sensor_path, sensor_ids)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["coordinates"]["sha256"].lower() != COORDINATE_SHA256
            or manifest["roads"]["sha256"].lower() != file_sha256(road_path).lower()
            or manifest["roads"]["query"] != OVERPASS_QUERY
            or manifest["roads"]["selection_bounds"] != list(BOUNDS)
            or manifest["roads"]["highway_classes"] != sorted(HIGHWAYS)):
        raise ValueError("Geographic asset provenance or SHA-256 mismatch")
    roads = json.loads(road_path.read_text(encoding="utf-8"))
    starts, ends, vertices = road_segments(roads)
    positions = np.concatenate((starts, ends))
    west, south = positions.min(axis=0).tolist()
    east, north = positions.max(axis=0).tolist()
    measured = proximity(sensors, starts, ends)
    expected = manifest["roads"]["proximity"]
    if (len(roads["features"]) != manifest["roads"]["feature_count"]
            or vertices != manifest["roads"]["vertex_count"]
            or road_path.stat().st_size != manifest["roads"]["bytes"]
            or manifest["roads"]["geometry_bounds"] != [south, west, north, east]
            or measured["within_50_metres"] != expected["within_50_metres"]
            or not math.isclose(measured["median_metres"], expected["median_metres"], abs_tol=1e-6)
            or not math.isclose(measured["maximum_metres"], expected["maximum_metres"], abs_tol=1e-6)
            or measured["within_50_metres"] != len(sensors)):
        raise ValueError("Geographic asset statistics or sensor proximity validation failed")
    return Spatial(metadata={"sensors": sensors, "bounds": dict(zip(
        ("south", "west", "north", "east"), BOUNDS)), "provenance": manifest}, roads=roads)

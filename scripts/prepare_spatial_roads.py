"""Merge four saved Overpass responses into the validated local highway asset."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.spatial import (  # noqa: E402
    BOUNDS, COORDINATE_REVISION, COORDINATE_SHA256, COORDINATE_SOURCE, HIGHWAYS,
    OVERPASS_QUERY, proximity, read_sensors, road_segments,
)

PARTITIONS = (
    (34.03, -118.55, 34.135, -118.355),
    (34.03, -118.355, 34.135, -118.16),
    (34.135, -118.55, 34.24, -118.355),
    (34.135, -118.355, 34.24, -118.16),
)
ATTRIBUTION = "© OpenStreetMap contributors"
LICENSE = "https://opendatacommons.org/licenses/odbl/1-0/"


def partition_query(bounds: tuple[float, ...]) -> str:
    return OVERPASS_QUERY.replace(
        "34.03,-118.55,34.24,-118.16", ",".join(map(str, bounds))
    )


def merge_partitions(directory: Path) -> tuple[dict, list[dict]]:
    features = {}
    sources = []
    for index, bounds in enumerate(PARTITIONS, start=1):
        path = directory / f"part-{index}.json"
        raw = path.read_bytes()
        response = json.loads(raw)
        snapshot = response.get("osm3s", {}).get("timestamp_osm_base")
        if response.get("remark") or not isinstance(response.get("elements"), list) or not snapshot:
            raise ValueError(f"Partition {index} is incomplete or has no source snapshot")
        datetime.fromisoformat(snapshot.replace("Z", "+00:00"))
        endpoint = (directory / f"part-{index}-source.txt").read_text(encoding="utf-8").strip()
        south, west, north, east = bounds
        for way in response["elements"]:
            osm_id = way["id"]
            highway = way.get("tags", {}).get("highway")
            if way.get("type") != "way" or highway not in HIGHWAYS:
                raise ValueError(f"Unexpected element or highway in partition {index}: {osm_id}")
            coordinates = [[point["lon"], point["lat"]] for point in way["geometry"]]
            if not any(west <= lon <= east and south <= lat <= north for lon, lat in coordinates):
                raise ValueError(f"OSM way {osm_id} has no vertex in its requested partition")
            feature = {
                "type": "Feature", "properties": {"osm_id": osm_id, "highway": highway},
                "geometry": {"type": "LineString", "coordinates": coordinates},
            }
            if osm_id in features and features[osm_id] != feature:
                raise ValueError(f"Conflicting geometry or highway class for duplicate OSM way {osm_id}")
            features[osm_id] = feature
        sources.append({
            "bounds": list(bounds), "query": partition_query(bounds), "endpoint": endpoint,
            "snapshot_utc": snapshot,
            "acquired_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "feature_count": len(response["elements"]), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    return {"type": "FeatureCollection", "attribution": ATTRIBUTION, "license": LICENSE,
            "features": [features[osm_id] for osm_id in sorted(features)]}, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partitions", type=Path, help="Directory with part-1.json through part-4.json and source text files")
    args = parser.parse_args()
    directory = ROOT / "data/spatial"
    sensors = read_sensors(directory / "sensors.csv", tuple(
        (ROOT / "data/raw/metr-la/graph_sensor_ids.txt").read_text().strip().split(",")
    ))
    roads, sources = merge_partitions(args.partitions)
    starts, ends, vertex_count = road_segments(roads)
    measured = proximity(sensors, starts, ends)
    if measured["within_50_metres"] != len(sensors):
        raise ValueError("Investigate sensors farther than 50 metres from the retrieved highways")
    positions = [point for feature in roads["features"] for point in feature["geometry"]["coordinates"]]
    longitude, latitude = zip(*positions)
    road_bytes = (json.dumps(roads, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    manifest = {
        "coordinates": {
            "source": COORDINATE_SOURCE, "source_revision": COORDINATE_REVISION,
            "sha256": COORDINATE_SHA256, "bytes": (directory / "sensors.csv").stat().st_size,
            "sensor_count": len(sensors), "redistribution": "Unresolved; obtain the original CSV locally.",
        },
        "roads": {
            "method": "partitioned_overpass", "query": OVERPASS_QUERY, "partitions": sources,
            "selection_bounds": list(BOUNDS), "highway_classes": sorted(HIGHWAYS),
            "geometry_bounds": [min(latitude), min(longitude), max(latitude), max(longitude)],
            "boundary_handling": "Select ways with a vertex in a query partition; preserve complete way geometry, including endpoints beyond the selection bounds.",
            "transformation": "Use original OSM IDs, highway class and unmodified lon/lat geometry; merge identical duplicate ways by ID and sort by ID.",
            "source": "OpenStreetMap via Overpass API", "attribution": ATTRIBUTION,
            "copyright_url": "https://www.openstreetmap.org/copyright", "license": LICENSE,
            "feature_count": len(roads["features"]), "vertex_count": vertex_count,
            "duplicates_removed": sum(source["feature_count"] for source in sources) - len(roads["features"]),
            "bytes": len(road_bytes), "sha256": hashlib.sha256(road_bytes).hexdigest(),
            "proximity": measured,
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    outputs = ((directory / "highways.geojson", road_bytes), (directory / "manifest.json", manifest_bytes))
    for path, content in outputs:
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Preserve existing geographic asset before replacing {path.name}")
    for path, content in outputs:
        path.write_bytes(content)
    print(json.dumps(manifest["roads"], indent=2))


if __name__ == "__main__":
    main()

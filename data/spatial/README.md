# Spatial data for the geographic replay

The separate geographic context uses genuine METR-LA sensor coordinates and an
OpenStreetMap highway extract. The traffic observations are from 2012. The road
extract represents modern geography and has no role in model
training, preprocessing, prediction or evaluation. The weighted adjacency used
by DCGRU remains the verified scientific graph. Geographic proximity is a
consistency check and does not establish exact road or carriageway association.

## Restore the coordinates locally

Obtain `graph_sensor_locations.csv` directly from the pinned [DCRNN reference
source](https://github.com/liyaguang/DCRNN/blob/602afd9d767d3aa1c9b3eac51710d6aeee12c227/data/sensor_graph/graph_sensor_locations.csv)
and save the original bytes as `data/spatial/sensors.csv`, or copy the identical
original from a local reference checkout. Verify its SHA-256 before use:

```powershell
Get-FileHash -Algorithm SHA256 data/spatial/sensors.csv
```

Expected SHA-256: `6C5E1B3D2A9462D2DBF7F8031FA62FD5E16C6000E4A1CBE8C0023C55CCC8C5C0`.
The current local verification copied the original 6,548-byte CSV from the
reference checkout at the pinned revision. All 207 unique IDs, their original order,
row indices and geographic bounds were validated against the project reference.
The repository's MIT software notice does not independently establish the
coordinate dataset's redistribution rights. Preserve the coordinates locally
and obtain them from the original source. The CSV is Git-ignored until rights
are resolved.

## Road acquisition and restoration

The approved Overpass query is:

```overpass
[out:json][timeout:60];
way["highway"~"^(motorway|motorway_link|trunk|trunk_link)$"](34.03,-118.55,34.24,-118.16);
out geom;
```

The full-area requests initially failed. On 18 December 2026, four smaller
queries to [the Overpass API](https://overpass-api.de/api/interpreter) succeeded.
The latitude midpoint was 34.135 and the longitude midpoint was -118.355.
Each request used the same highway filter and `out geom` clause, with these
bounding boxes in south, west, north, east order.

| Partition | Bounds | Source snapshot (UTC) | Returned ways |
| --- | --- | --- | ---: |
| 1 | 34.03, -118.55, 34.135, -118.355 | 2026-12-18 02:58:13 | 499 |
| 2 | 34.03, -118.355, 34.135, -118.16 | 2026-12-18 02:59:32 | 2,143 |
| 3 | 34.135, -118.55, 34.24, -118.355 | 2026-12-18 03:00:26 | 1,024 |
| 4 | 34.135, -118.355, 34.24, -118.16 | 2026-12-18 03:01:37 | 1,092 |

The conversion retains the original OSM way identifier, highway classification
and full longitude/latitude geometry. Twenty-two repeated way occurrences across
partitions had identical geometry and classification and were deduplicated by
OSM identifier. Complete selected ways can extend slightly beyond the selection
bounds. No additional area was queried and no road classifications were added.

The resulting `highways.geojson` and `manifest.json` are the local geographic
assets. The manifest records exact partition queries, source and acquisition
timestamps, raw response hashes and sizes, boundary handling, final file hash
and measured geographic validation. Restore these unchanged files with the
coordinate CSV before starting the backend. If the original four responses are
available, save them as `part-1.json` through `part-4.json`, each with its
corresponding `part-N-source.txt` containing the Overpass endpoint URL. Run from
the repository root:

```powershell
python scripts/prepare_spatial_roads.py path/to/saved-partitions
Get-FileHash -Algorithm SHA256 data/spatial/highways.geojson
```

The conversion checks coordinate alignment, original OSM way uniqueness and
duplicate compatibility, geographic line validity and proximity. It refuses
to replace different existing output files. Live Overpass queries can return a
newer road snapshot, so use the preserved GeoJSON for exact restoration.

| Geographic validation | Result |
| --- | ---: |
| Unique highway ways | 4,736 |
| Geometry vertices | 24,661 |
| File size | 1,230,288 bytes |
| Sensors within 50 m | 207/207 |
| Median nearest-road distance | 2.116 m |
| Maximum nearest-road distance | 11.884 m |

The full retained geometry bounds are south 34.0218446, west -118.5532995,
north 34.2557997, east -118.1511701. The selection bounds remain unchanged.
Distances are approximate point-to-polyline distances in a local equirectangular
projection around each sensor. These results match the preliminary feature and
vertex counts and approximately match the preliminary proximity measurements.

GeoJSON SHA-256: `e338b5a3a09b1d90fb294b61000d92567a3248b2a1ca7102554a27d395341617`.

The runtime loads and validates the assets once per worker and serves them
locally. Missing assets produce HTTP 503 on the two spatial endpoints while
the existing replay and network forecast APIs remain available.

OpenStreetMap data is licensed under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
The road asset retains OSM way identifiers and includes attribution
**© OpenStreetMap contributors**, with a link to the [copyright and license page](https://www.openstreetmap.org/copyright).
The map must display the required attribution when the geographic frontend is
implemented. The ODbL applies to the separately acquired road extract.

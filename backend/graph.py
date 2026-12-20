"""Read-only view of the verified METR-LA adjacency used by DCGRU."""

from pathlib import Path

import numpy as np

from src.data.inspection import load_graph_bundle
from src.evaluation.comparison import file_sha256


ADJACENCY_SHA256 = "A35687C6E15AA228DC45027B0ED2A0EA0F4EC78F573DEB992C595092D12F61B3"


def load_graph(root: Path, sensor_ids: tuple[str, ...]) -> dict | None:
    path = root / "data/raw/metr-la/adj_mx_METR-LA.pkl"
    if not path.is_file():
        return None
    if file_sha256(path).upper() != ADJACENCY_SHA256:
        raise ValueError("METR-LA adjacency SHA-256 mismatch")
    bundle = load_graph_bundle(path)
    if (tuple(bundle.sensor_ids) != sensor_ids
            or bundle.sensor_id_to_index != {sensor: i for i, sensor in enumerate(sensor_ids)}):
        raise ValueError("METR-LA graph and replay sensor order disagree")
    adjacency = bundle.adjacency
    count = len(sensor_ids)
    if (adjacency.shape != (count, count) or not np.isfinite(adjacency).all()
            or (adjacency < 0).any() or (adjacency > 1).any()):
        raise ValueError("Invalid METR-LA weighted adjacency")
    present = adjacency != 0
    off_diagonal = present & ~np.eye(count, dtype=bool)
    rows, columns = np.nonzero(present)
    return {
        "sensor_ids": sensor_ids,
        "adjacency_sha256": ADJACENCY_SHA256,
        "edge_count": int(present.sum()),
        "non_self_edge_count": int(off_diagonal.sum()),
        "self_loop_count": int(np.count_nonzero(np.diag(adjacency))),
        "density_including_self": float(present.mean()),
        "density_excluding_self": float(off_diagonal.sum() / (count * (count - 1))),
        "zero_non_self_in_degree": int((off_diagonal.sum(axis=0) == 0).sum()),
        "zero_non_self_out_degree": int((off_diagonal.sum(axis=1) == 0).sum()),
        "edges": [
            {"source": sensor_ids[i], "target": sensor_ids[j], "weight": float(adjacency[i, j])}
            for i, j in zip(rows, columns, strict=True)
        ],
    }

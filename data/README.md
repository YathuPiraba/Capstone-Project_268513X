# Dataset setup and provenance

This directory contains local data used by UrbanFlow AI. METR-LA is the required primary dataset. PEMS-BAY is optional and unnecessary for this project workflow.

## Expected local structure

Place the METR-LA files at these exact repository-relative paths:

```text
data/
|-- README.md
`-- raw/
    |-- metr-la/
    |   |-- METR-LA.csv
    |   |-- adj_mx_METR-LA.pkl
    |   `-- graph_sensor_ids.txt
    `-- pems-bay/                  # Optional future validation only
```

Reusable code uses repository-relative paths, so the repository can be moved without editing machine-specific absolute paths.

## Authoritative sources

- **METR-LA speed data and adjacency:** Semin Kwak, *PEMS-BAY and METR-LA in csv*, [Zenodo record 5724362](https://doi.org/10.5281/zenodo.5724362). The [record metadata](https://zenodo.org/api/records/5724362) and [DataCite metadata](https://api.datacite.org/dois/10.5281/zenodo.5724362) identify the record as open access under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **DCRNN sensor graph metadata:** [DCRNN `data/sensor_graph`](https://github.com/liyaguang/DCRNN/tree/master/data/sensor_graph)

Download or copy the following files:

| Local file | Source | Purpose |
| --- | --- | --- |
| `data/raw/metr-la/METR-LA.csv` | Zenodo | Five-minute traffic-speed measurements for 207 sensors |
| `data/raw/metr-la/adj_mx_METR-LA.pkl` | Zenodo | Weighted 207 × 207 adjacency matrix and its sensor metadata |
| `data/raw/metr-la/graph_sensor_ids.txt` | DCRNN sensor-graph directory | Independent reference ordering for the 207 graph sensor IDs |

The large `METR-LA.csv` file is intentionally excluded from Git and must be downloaded locally. The smaller `adj_mx_METR-LA.pkl` and `graph_sensor_ids.txt` files are included in the repository so the graph definition and sensor ordering can be reproduced. Do not add the optional PEMS-BAY files to the core workflow.

## Verified SHA-256 hashes

The dataset inspection recorded these hashes:

| File | SHA-256 |
| --- | --- |
| `METR-LA.csv` | `8D67A35472DB1719D7D4BE851F2BF64CB21D9C52577C8A6B4B873D43205AF381` |
| `adj_mx_METR-LA.pkl` | `A35687C6E15AA228DC45027B0ED2A0EA0F4EC78F573DEB992C595092D12F61B3` |
| `graph_sensor_ids.txt` | `3BA026CAA2E6263AB0EA54B0FA1B125DBFA7216544CD05313B555E826292B990` |

These hashes identify the exact local copies used in the experiments. A mismatch means the file differs and should be investigated before it is loaded or used in an experiment.

The repository copies of `METR-LA.csv` (72,467,662 bytes) and `adj_mx_METR-LA.pkl` (680,459 bytes) also match the published Zenodo MD5 values `7c463fcbd28ecc6c9cd93e1ca120aaaa` and `55996dfce3e39cc981e6e42e3f427da8`, respectively.

## Verify the files in PowerShell

From the repository root, verify all three files:

```powershell
Get-FileHash -Algorithm SHA256 `
  data/raw/metr-la/METR-LA.csv, `
  data/raw/metr-la/adj_mx_METR-LA.pkl, `
  data/raw/metr-la/graph_sensor_ids.txt
```

To check one file individually:

```powershell
Get-FileHash -Algorithm SHA256 data/raw/metr-la/METR-LA.csv
```

Compare the `Hash` values printed by PowerShell with the table above. PowerShell displays hexadecimal hashes using uppercase letters, but letter case does not change the hash value.

## Pickle security

Python pickle files can execute code when they are loaded. Only load `adj_mx_METR-LA.pkl` when it comes from the documented Zenodo record or another source that has been explicitly reviewed and trusted. Do not load arbitrary or user-supplied pickle files. Verify the hash before loading when file provenance is uncertain.

## Verified sensor alignment

Dataset inspection checked the 207 sensor identifiers in three places:

1. the `METR-LA.csv` column order;
2. the sensor-ID list and ID-to-index mapping stored in `adj_mx_METR-LA.pkl`; and
3. the ordering in `graph_sensor_ids.txt`.

For the verified files, all three sources contain the same sensor IDs in exactly the same order. The adjacency shape is also `207 × 207`, so no reorder mapping is required for these copies.

This alignment must still be asserted whenever data and graph artifacts are loaded. If the order changes silently, traffic measurements could be assigned to the wrong graph nodes even though the array dimensions still appear valid.

## Optional PEMS-BAY data

PEMS-BAY is a potential external validation dataset. It was not processed or used for training, testing, or the demonstrated application.

## Attribution and redistribution

The Zenodo record declares CC BY 4.0, which permits sharing and adaptation of covered materials with proper attribution, a license link, and identification of modifications. Cite both the CSV-format dataset deposit and Li et al. (2018), *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*. The [DCRNN reference repository](https://github.com/liyaguang/DCRNN) has an [MIT software license](https://github.com/liyaguang/DCRNN/blob/master/LICENSE). Preserve the original copyright and license notice if copying substantial portions of that software. The separate redistribution status of the DCRNN sensor ID reference and underlying source-data rights has not been independently established. The commonly used 207-ID reference is byte-identical to the comma-joined sensor header of the CC BY 4.0 METR-LA CSV, with no trailing newline (1,448 bytes, SHA-256 `3BA026CAA2E6263AB0EA54B0FA1B125DBFA7216544CD05313B555E826292B990`). This was verified in memory. An examiner can obtain the reference directly from the [DCRNN source](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/graph_sensor_ids.txt) or independently derive the identical bytes from the verified CSV header, with attribution. The existing reference file is preserved unchanged.

Prediction archives contain observed targets, sensor IDs, timestamps and masks alongside project-generated model predictions. The source record's CC BY 4.0 terms support reuse of the covered data with attribution, a license link and an identification of modifications. The published [urbanflow-v1.0.0 release](https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0) attributes the source and describes derived forecasts, selections, masks and timestamp alignment. The unchanged baseline, XGBoost and DCGRU archives were independently retrieved without authentication and verified by size and SHA-256; GRU predictions are Git-tracked. The original observations remain attributable to their source. Project-generated forecasts and project source code have no newly declared project-wide license; the project-wide decision is deferred. Coordinate redistribution permission remains unresolved. The [published asset restoration instructions](../docs/api.md#published-release-assets-and-restoration) list the exact archive names, destinations and checksums.

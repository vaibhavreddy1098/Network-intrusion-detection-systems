# GraphIDS Results

This file separates the published paper results from the local measurements. The local runs are supplementary checks on CICFlowMeter samples and are **not reproductions** of the paper's NetFlow benchmarks.

## Paper-reported results

GraphIDS results from the NeurIPS 2025 paper, averaged over multiple seeds:

| Dataset | Macro F1 | PR-AUC |
| --- | ---: | ---: |
| NF-UNSW-NB15-v3 | 0.9961 ± 0.0084 | 0.9998 ± 0.0007 |
| NF-CSE-CIC-IDS2018-v3 | 0.9447 ± 0.0213 | 0.8819 ± 0.0347 |
| NF-UNSW-NB15-v2 | 0.9264 ± 0.0217 | 0.8116 ± 0.0367 |
| NF-CSE-CIC-IDS2018-v2 | 0.9431 ± 0.0131 | 0.9201 ± 0.0238 |

Source: [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf), Table 3. PR-AUC is reported using scikit-learn average precision.

## Local measurements

Single-seed runs on the supplied 5% CICFlowMeter samples. Settings: seed 42, up to 100 epochs, early-stopping patience 20, autoencoder micro-batch of 2 windows, and NVIDIA GeForce RTX 3050 Laptop GPU. Thresholds were selected on validation labels; test labels were used only for final evaluation.

| Local sample | Input rows | Evaluated graph rows | Best epoch | Test macro F1 | Test PR-AUC | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIC-IDS2017 (5% sample) | 155,968 | 141,475 | 15 | 0.9687 | 0.7832 | 0.9083 | 0.9964 | 0.0246 |
| CIC-ToN-IoT (5% sample) | 267,588 | 267,588 | 3 | 0.9341 | 0.9188 | 0.9238 | 0.9553 | 0.0889 |

### Data-quality qualification

The CIC-IDS2017 sample has 14,493 rows with missing source or destination IPs. Every one of those rows is attack-labeled. They were excluded because the host graph requires endpoints. Therefore, its score describes only the retained 141,475 rows and is biased by excluding those attacks; it should not be read as a complete CIC-IDS2017 benchmark result. No rows were excluded for missing endpoints in the CIC-ToN-IoT sample.

The two local datasets differ from all four paper datasets, use one seed, and use two windows per optimization step instead of the paper's batch of 64 windows. Do not compare these local figures directly with the paper table.

## Result artifacts

- CIC-IDS2017: [metrics](results/graphids/cic_ids_2017_5_percent/metrics.json), [test predictions](results/graphids/cic_ids_2017_5_percent/predictions.csv), [checkpoint](results/graphids/cic_ids_2017_5_percent/graphids.pt).
- CIC-ToN-IoT: [metrics](results/graphids/cic_ton_iot_5_percent/metrics.json), [test predictions](results/graphids/cic_ton_iot_5_percent/predictions.csv), [checkpoint](results/graphids/cic_ton_iot_5_percent/graphids.pt).

The original sample datasets have been removed from this workspace as part of the GraphIDS-only cleanup. The metrics JSON files preserve the original input paths, run configuration, validation history, and test confusion counts.

## References

- Paper: [Self-Supervised Learning of Graph Representations for Network Intrusion Detection](https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf)
- Official implementation: [lorenzo9uerra/GraphIDS](https://github.com/lorenzo9uerra/GraphIDS)
- Dataset source: [NetFlow-based NIDS datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)

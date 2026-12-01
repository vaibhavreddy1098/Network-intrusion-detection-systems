# GraphIDS: Self-Supervised Network Intrusion Detection

This workspace contains a PyTorch implementation of the GraphIDS method from the NeurIPS 2025 paper.

- **Paper:** [Self-Supervised Learning of Graph Representations for Network Intrusion Detection](https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf)
- **Official code:** [lorenzo9uerra/GraphIDS](https://github.com/lorenzo9uerra/GraphIDS)
- **Preprint:** [arXiv:2509.16625](https://arxiv.org/abs/2509.16625)

The implementation combines a directed host-communication graph, one-hop E-GraphSAGE flow embeddings, and a Transformer masked autoencoder. It learns from benign training traffic; per-flow reconstruction error is the anomaly score.

## Files

- `graphids.py` — GraphSAGE encoder, Transformer autoencoder, and graph aggregation.
- `train_graphids.py` — preprocessing, benign-only training, validation, threshold selection, metrics, and checkpoints.
- `score_graphids.py` — load a checkpoint and score an unlabeled flow file.
- `tests/test_graphids.py` — focused model, graph, training, and inference tests.
- `results/graphids/` — measured local reports, test predictions, and checkpoints.
- `RESULTS.md` — concise results summary, with paper-reported and local results separated.

## Run

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train and evaluate a labeled CSV or Parquet dataset:

```powershell
python train_graphids.py --data path\to\flows.csv --output results\graphids
```

The input needs source and destination IP fields, a binary `Label` (`0` benign, non-zero attack), and numeric flow features. NF datasets with `IPV4_SRC_ADDR` and `IPV4_DST_ADDR` are recognized.

Score a separate, unlabeled capture with a saved checkpoint:

```powershell
python score_graphids.py results\graphids\dataset_name\graphids.pt path\to\flows.csv results\graphids\scored_flows.csv
```

Training saves `metrics.json`, `predictions.csv`, and `graphids.pt` for each dataset. The scaler and training graph are fit using benign training flows only. Validation and test graph context uses unlabeled features from the corresponding split. The best checkpoint is selected by validation PR-AUC; the alert threshold is selected by validation macro F1. The default micro-batch is four 512-flow windows for limited GPU memory; use `--ae-batch-size 64` with a larger GPU to match the paper's batch setting more closely.

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

## Paper datasets and reproduction

The paper evaluates NF-UNSW-NB15 v2/v3 and NF-CSE-CIC-IDS2018 v2/v3. Dataset links are available from the [dataset authors' site](https://staff.itee.uq.edu.au/marius/NIDS_datasets/); check the dataset reuse terms before downloading or using them. These four datasets are not included in this workspace. The paper's results are summarized separately from the local CIC sample results in [RESULTS.md](RESULTS.md).

The existing local results were produced on supplementary CIC-IDS2017 and CIC-ToN-IoT samples, not on the paper's NetFlow benchmarks. The original sample data was removed to keep this workspace focused on GraphIDS; the JSON reports retain the source paths and run configuration.

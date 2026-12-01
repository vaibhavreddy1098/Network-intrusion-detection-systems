"""Score flows with a saved GraphIDS checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graphids import GraphIDS, GraphIDSConfig, incoming_edge_means
from train_graphids import ENDPOINT_ALIASES, _windows, transform_features


def _column_lookup(columns):
    return {str(column).casefold(): column for column in columns}


def _find_column(columns, candidates):
    lookup = _column_lookup(columns)
    return next((lookup[name.casefold()] for name in candidates if name.casefold() in lookup), None)


def score(checkpoint_path, data_path, output_path, device_name="auto", batch_size=4):
    checkpoint_path = Path(checkpoint_path)
    data_path = Path(data_path)
    output_path = Path(output_path)
    if output_path.resolve() in {checkpoint_path.resolve(), data_path.resolve()}:
        raise ValueError("Output must differ from the input dataset and checkpoint")
    if not checkpoint_path.is_file() or not data_path.is_file():
        raise FileNotFoundError("Checkpoint or input dataset does not exist")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    frame = (
        pd.read_parquet(data_path)
        if data_path.suffix.lower() in {".parquet", ".pq"}
        else pd.read_csv(data_path)
    )
    frame.columns = frame.columns.astype(str).str.strip()
    if not frame.columns.is_unique or frame.empty:
        raise ValueError("Input must have unique columns and at least one flow")
    source_column = _find_column(frame.columns, ENDPOINT_ALIASES["source"])
    destination_column = _find_column(frame.columns, ENDPOINT_ALIASES["destination"])
    if source_column is None or destination_column is None:
        raise ValueError("Input must contain source and destination IP columns")
    endpoint_frame = frame[[source_column, destination_column]].astype("string").apply(
        lambda column: column.str.strip()
    )
    valid_endpoints = ~(
        endpoint_frame.isna().any(axis=1) | endpoint_frame.eq("").any(axis=1)
    )
    dropped_invalid_endpoints = int((~valid_endpoints).sum())
    frame = frame.loc[valid_endpoints].copy()
    endpoint_frame = endpoint_frame.loc[valid_endpoints]
    if frame.empty:
        raise ValueError("No flows remain after dropping rows without endpoint IPs")
    if dropped_invalid_endpoints:
        print(f"Skipped {dropped_invalid_endpoints:,} flows with missing endpoint IPs.")
    missing_features = set(checkpoint["feature_columns"]) - set(frame.columns)
    if missing_features:
        raise ValueError(f"Missing model features: {', '.join(sorted(missing_features))}")

    raw_features = frame[checkpoint["feature_columns"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    raw_features[~np.isfinite(raw_features)] = 0.0
    features = transform_features(
        raw_features,
        np.asarray(checkpoint["minimum"], dtype=np.float64),
        np.asarray(checkpoint["span"], dtype=np.float64),
    )
    sources = endpoint_frame[source_column].astype(str).to_numpy()
    destinations = endpoint_frame[destination_column].astype(str).to_numpy()
    host_to_id = {
        host: index
        for index, host in enumerate(dict.fromkeys(np.concatenate((sources, destinations))))
    }
    source_ids = np.fromiter((host_to_id[value] for value in sources), dtype=np.int64)
    destination_ids = np.fromiter((host_to_id[value] for value in destinations), dtype=np.int64)
    source_tensor = torch.as_tensor(source_ids, dtype=torch.long, device=device)
    destination_tensor = torch.as_tensor(destination_ids, dtype=torch.long, device=device)
    feature_tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    node_features = incoming_edge_means(
        feature_tensor, destination_tensor, len(host_to_id), checkpoint["fanout"]
    )
    model_config = GraphIDSConfig(**checkpoint["config"])
    model = GraphIDS(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scores = []
    indices = torch.arange(len(frame), dtype=torch.long, device=device)
    window_size = model_config.window_size
    with torch.inference_mode():
        for start in range(0, len(frame), window_size * batch_size):
            batch_indices = indices[start:start + window_size * batch_size]
            embeddings = model.encode(
                node_features, source_tensor[batch_indices], destination_tensor[batch_indices]
            )
            windows, valid = _windows(embeddings, window_size)
            reconstructed = model.reconstruct(windows, valid)
            errors = (reconstructed - windows).square().mean(dim=-1)
            scores.extend(errors[valid].cpu().numpy().tolist())

    threshold = float(checkpoint["threshold"])
    result = pd.DataFrame({
        "input_row": frame.index.to_numpy(),
        "source_ip": sources,
        "destination_ip": destinations,
        "anomaly_score": scores,
        "predicted_label": (np.asarray(scores) > threshold).astype(np.int64),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("flows", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Number of 512-flow windows per inference batch")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        count = score(args.checkpoint, args.flows, args.output, args.device, args.batch_size)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"GraphIDS scoring failed: {error}\n")
    print(f"Scored {count:,} flows to {args.output}")


if __name__ == "__main__":
    main()

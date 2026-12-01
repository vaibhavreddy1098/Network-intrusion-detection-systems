"""Train and evaluate GraphIDS on a labeled CSV or Parquet flow dataset."""

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from graphids import GraphIDS, GraphIDSConfig, incoming_edge_means


ENDPOINT_ALIASES = {
    "source": ("src ip", "ipv4_src_addr", "source ip", "src_ip", "source_ip"),
    "destination": ("dst ip", "ipv4_dst_addr", "destination ip", "dst_ip", "destination_ip"),
}
LABEL_ALIASES = ("label", "labels", "target", "y")
BENIGN_NAMES = {"benign", "normal", "background", "legitimate", "0", "false"}
METADATA_COLUMNS = {
    "label", "labels", "target", "y", "attack", "class", "category",
    "flow id", "flow_id", "src ip", "dst ip", "source ip", "destination ip",
    "src_ip", "dst_ip", "source_ip", "destination_ip",
    "ipv4_src_addr", "ipv4_dst_addr",
    "__graphids_input_row",
}
TIMESTAMP_COLUMNS = {
    "timestamp", "flow_start_milliseconds", "flow_end_milliseconds",
}


def load_flows(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {path}")
    frame = pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip()
    if not frame.columns.is_unique:
        raise ValueError("Dataset column names must be unique after trimming whitespace")
    by_normalized_name = {column.casefold(): column for column in frame.columns}

    def find_column(candidates):
        return next((by_normalized_name[name.casefold()] for name in candidates
                     if name.casefold() in by_normalized_name), None)

    source_column = find_column(ENDPOINT_ALIASES["source"])
    destination_column = find_column(ENDPOINT_ALIASES["destination"])
    label_column = find_column(LABEL_ALIASES)
    if source_column is None or destination_column is None or label_column is None:
        raise ValueError(
            "Dataset must contain source/destination IP columns and a binary Label column"
        )

    endpoints = frame[[source_column, destination_column]].astype("string").apply(
        lambda column: column.str.strip()
    )
    valid_endpoints = ~(
        endpoints.isna().any(axis=1) | endpoints.eq("").any(axis=1)
    )
    input_rows = frame.index.to_numpy()[valid_endpoints.to_numpy()]
    dropped_invalid_endpoints = int((~valid_endpoints).sum())
    frame = frame.loc[valid_endpoints].copy()
    endpoints = endpoints.loc[valid_endpoints]
    if frame.empty:
        raise ValueError("No flows remain after dropping rows without endpoint IPs")
    raw_labels = frame[label_column]
    numeric_labels = pd.to_numeric(raw_labels, errors="coerce")
    if numeric_labels.notna().all():
        labels = (numeric_labels != 0).astype(np.int64).to_numpy()
    else:
        text_labels = raw_labels.astype("string").str.strip().str.casefold()
        if text_labels.isna().any() or text_labels.eq("").any():
            raise ValueError("Label values cannot be missing")
        labels = (~text_labels.isin(BENIGN_NAMES)).astype(np.int64).to_numpy()
    if np.unique(labels).size != 2:
        raise ValueError("The input must contain both benign (0) and attack (1) flows")

    attack_column = find_column(("Attack", "attack_type", "category", "class"))
    if attack_column is not None:
        attack_names = frame[attack_column].astype("string").fillna("attack").str.strip().to_numpy()
    else:
        attack_names = np.where(labels == 0, "benign", "attack")
    attack_names = np.where(labels == 0, "benign", attack_names)

    excluded = set(METADATA_COLUMNS)
    excluded.update({source_column.casefold(), destination_column.casefold(), label_column.casefold()})
    if attack_column is not None:
        excluded.add(attack_column.casefold())
    feature_columns = []
    for column in frame.columns:
        normalized = column.casefold()
        if normalized in excluded or normalized.startswith("unnamed:"):
            continue
        if "timestamp" in normalized or normalized in TIMESTAMP_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            feature_columns.append(column)
    if not feature_columns:
        raise ValueError("No numeric flow features remain after excluding metadata")

    feature_values = frame[feature_columns].to_numpy(dtype=np.float64, copy=True)
    feature_values[~np.isfinite(feature_values)] = 0.0
    frame[source_column] = endpoints[source_column].to_numpy()
    frame[destination_column] = endpoints[destination_column].to_numpy()
    frame["__graphids_label"] = labels
    frame["__graphids_attack"] = attack_names
    return {
        "frame": frame,
        "features": feature_values,
        "feature_columns": feature_columns,
        "sources": frame[source_column].astype(str).to_numpy(),
        "destinations": frame[destination_column].astype(str).to_numpy(),
        "source_column": source_column,
        "destination_column": destination_column,
        "labels": labels,
        "attacks": attack_names,
        "input_rows": input_rows,
        "input_row_count": len(valid_endpoints),
        "dropped_invalid_endpoints": dropped_invalid_endpoints,
    }


def split_indices(labels, attacks, seed):
    indices = np.arange(len(labels))
    strata = np.asarray(attacks, dtype=object).copy()
    attack_counts = pd.Series(strata[labels == 1]).value_counts()
    rare_attacks = set(attack_counts[attack_counts < 10].index)
    if rare_attacks:
        rare_mask = (labels == 1) & np.isin(strata, list(rare_attacks))
        strata[rare_mask] = "__rare_attack__"
    strata[labels == 0] = "benign"
    train_and_validation, test = train_test_split(
        indices, test_size=0.1, random_state=seed, stratify=strata
    )
    train, validation = train_test_split(
        train_and_validation, test_size=1 / 9, random_state=seed + 1,
        stratify=strata[train_and_validation],
    )
    return train, validation, test


def fit_minmax(features, train_benign_indices):
    training = features[train_benign_indices]
    if not len(training):
        raise ValueError("Training split contains no benign flows")
    minimum = training.min(axis=0)
    maximum = training.max(axis=0)
    span = maximum - minimum
    span[span == 0] = 1.0
    return minimum, span


def transform_features(features, minimum, span):
    transformed = (features - minimum) / span
    return np.clip(np.nan_to_num(transformed, nan=0.0, posinf=10.0, neginf=-10.0), -10, 10)


def make_host_index(sources, destinations):
    hosts = list(dict.fromkeys(np.concatenate((sources, destinations)).tolist()))
    return {host: index for index, host in enumerate(hosts)}


def _windows(embeddings, window_size):
    count = len(embeddings)
    window_count = math.ceil(count / window_size)
    padded_count = window_count * window_size
    if padded_count > count:
        embeddings = torch.nn.functional.pad(embeddings, (0, 0, 0, padded_count - count))
    valid = torch.arange(padded_count, device=embeddings.device).reshape(
        window_count, window_size
    ) < count
    return embeddings.reshape(window_count, window_size, -1), valid


def _embed_batch(model, node_features, source_ids, destination_ids, flow_indices, window_size):
    indices = torch.as_tensor(flow_indices, dtype=torch.long, device=source_ids.device)
    embeddings = model.encode(
        node_features, source_ids[indices], destination_ids[indices]
    )
    return _windows(embeddings, window_size)


def collect_errors(model, node_features, source_ids, destination_ids, indices, window_size,
                   window_batch_size):
    model.eval()
    all_errors = []
    with torch.inference_mode():
        for start in range(0, len(indices), window_size * window_batch_size):
            batch_indices = indices[start:start + window_size * window_batch_size]
            windows, valid = _embed_batch(
                model, node_features, source_ids, destination_ids, batch_indices, window_size
            )
            reconstructed = model.reconstruct(windows, valid)
            errors = (reconstructed - windows).square().mean(dim=-1)
            all_errors.append(errors[valid].cpu().numpy())
    return np.concatenate(all_errors)


def select_threshold(labels, errors):
    best_threshold = float(errors.mean())
    best_f1 = -1.0
    for threshold in np.linspace(float(errors.min()), float(errors.max()), 500):
        score = f1_score(labels, errors > threshold, average="macro", zero_division=0)
        if score > best_f1:
            best_f1, best_threshold = float(score), float(threshold)
    return best_threshold, best_f1


def train_model(model, node_features, source_ids, destination_ids, train_indices,
                validation_node_features, validation_indices, labels, config, args):
    gnn_parameters = list(model.encoder.parameters())
    transformer_parameters = list(model.transformer.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": gnn_parameters, "weight_decay": args.gnn_weight_decay},
            {"params": transformer_parameters, "weight_decay": args.transformer_weight_decay},
        ],
        lr=args.learning_rate,
    )
    rng = np.random.default_rng(args.seed)
    best_pr_auc = -1.0
    best_state = None
    best_threshold = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    edge_batch_size = config.window_size * args.ae_batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_indices)
        losses = []
        for start in range(0, len(order), edge_batch_size):
            batch_indices = order[start:start + edge_batch_size]
            windows, valid = _embed_batch(
                model, node_features, source_ids, destination_ids, batch_indices,
                config.window_size,
            )
            reconstructed = model.reconstruct(windows, valid)
            per_flow_loss = (reconstructed - windows).square().mean(dim=-1)
            loss = (per_flow_loss * valid).sum() / valid.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        validation_errors = collect_errors(
            model, validation_node_features, source_ids, destination_ids,
            validation_indices, config.window_size, args.ae_batch_size,
        )
        validation_labels = labels[validation_indices]
        validation_pr_auc = float(average_precision_score(validation_labels, validation_errors))
        threshold, validation_macro_f1 = select_threshold(validation_labels, validation_errors)
        history.append({
            "epoch": epoch,
            "training_loss": float(np.mean(losses)),
            "validation_pr_auc": validation_pr_auc,
            "validation_macro_f1_at_selected_threshold": validation_macro_f1,
            "validation_threshold": threshold,
        })
        print(
            f"epoch {epoch:03d} loss={history[-1]['training_loss']:.6f} "
            f"validation_PR_AUC={validation_pr_auc:.5f} "
            f"validation_macro_F1={validation_macro_f1:.5f}",
            flush=True,
        )
        if validation_pr_auc > best_pr_auc:
            best_pr_auc = validation_pr_auc
            best_threshold = threshold
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training ended without producing a validation checkpoint")
    model.load_state_dict(best_state)
    return best_threshold, best_epoch, best_pr_auc, history


def evaluate(labels, scores, threshold):
    predictions = scores > threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion_matrix": {
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
    }


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    torch.set_num_threads(args.cpu_threads)

    dataset = load_flows(args.data)
    labels = dataset["labels"]
    train_indices, validation_indices, test_indices = split_indices(
        labels, dataset["attacks"], args.seed
    )
    train_benign = train_indices[labels[train_indices] == 0]
    minimum, span = fit_minmax(dataset["features"], train_benign)
    normalized = transform_features(dataset["features"], minimum, span)
    host_to_id = make_host_index(dataset["sources"], dataset["destinations"])
    all_sources = np.fromiter((host_to_id[value] for value in dataset["sources"]), dtype=np.int64)
    all_destinations = np.fromiter((host_to_id[value] for value in dataset["destinations"]), dtype=np.int64)
    feature_tensor = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    source_ids = torch.as_tensor(all_sources, dtype=torch.long, device=device)
    destination_ids = torch.as_tensor(all_destinations, dtype=torch.long, device=device)
    train_tensor_ids = torch.as_tensor(train_benign, dtype=torch.long, device=device)
    validation_tensor_ids = torch.as_tensor(
        validation_indices, dtype=torch.long, device=device
    )
    test_tensor_ids = torch.as_tensor(test_indices, dtype=torch.long, device=device)
    node_features = incoming_edge_means(
        feature_tensor[train_tensor_ids],
        destination_ids[train_tensor_ids],
        len(host_to_id),
        args.fanout,
    )
    validation_node_features = incoming_edge_means(
        feature_tensor[validation_tensor_ids],
        destination_ids[validation_tensor_ids],
        len(host_to_id),
        args.fanout,
    )
    test_node_features = incoming_edge_means(
        feature_tensor[test_tensor_ids],
        destination_ids[test_tensor_ids],
        len(host_to_id),
        args.fanout,
    )
    config = GraphIDSConfig(
        feature_dim=len(dataset["feature_columns"]),
        edge_embedding_dim=args.edge_embedding_dim,
        transformer_dim=args.transformer_dim,
        attention_heads=args.attention_heads,
        transformer_layers=args.transformer_layers,
        window_size=args.window_size,
        gnn_dropout=args.gnn_dropout,
        transformer_dropout=args.transformer_dropout,
        mask_ratio=args.mask_ratio,
        positional_encoding=args.positional_encoding,
    )
    model = GraphIDS(config).to(device)
    start_time = perf_counter()
    threshold, best_epoch, best_pr_auc, history = train_model(
        model, node_features, source_ids, destination_ids, train_benign,
        validation_node_features, validation_indices, labels, config, args,
    )
    training_seconds = perf_counter() - start_time
    inference_start = perf_counter()
    test_scores = collect_errors(
        model, test_node_features, source_ids, destination_ids, test_indices,
        config.window_size, args.ae_batch_size,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_ms = (perf_counter() - inference_start) * 1000
    test_metrics = evaluate(labels[test_indices], test_scores, threshold)
    validation_metrics = evaluate(
        labels[validation_indices],
        collect_errors(model, validation_node_features, source_ids, destination_ids,
                       validation_indices, config.window_size, args.ae_batch_size),
        threshold,
    )

    output = args.output / Path(args.data).stem
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config.as_dict(),
        "feature_columns": dataset["feature_columns"],
        "minimum": minimum.tolist(),
        "span": span.tolist(),
        "threshold": threshold,
        "seed": args.seed,
        "fanout": args.fanout,
    }
    torch.save(checkpoint, output / "graphids.pt")

    prediction_frame = pd.DataFrame({
        "input_row": dataset["input_rows"][test_indices],
        "source_ip": dataset["sources"][test_indices],
        "destination_ip": dataset["destinations"][test_indices],
        "attack": dataset["attacks"][test_indices],
        "label": labels[test_indices],
        "anomaly_score": test_scores,
        "predicted_label": (test_scores > threshold).astype(np.int64),
    })
    prediction_frame.to_csv(output / "predictions.csv", index=False)
    report = {
        "paper": "Self-Supervised Learning of Graph Representations for Network Intrusion Detection (NeurIPS 2025)",
        "paper_url": "https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf",
        "github_url": "https://github.com/lorenzo9uerra/GraphIDS",
        "dataset": str(Path(args.data).resolve()),
        "dataset_input_rows": dataset["input_row_count"],
        "dropped_rows_missing_endpoints": dataset["dropped_invalid_endpoints"],
        "dataset_rows": len(labels),
        "class_counts": {"benign": int((labels == 0).sum()), "attack": int((labels == 1).sum())},
        "split_rows": {
            "training_all": len(train_indices),
            "training_benign": len(train_benign),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "host_count": len(host_to_id),
        "feature_columns": dataset["feature_columns"],
        "device": str(device),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": best_pr_auc,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "training_seconds": training_seconds,
        "test_inference_ms": inference_ms,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "configuration": config.as_dict(),
        "training": {
            "max_epochs": args.epochs,
            "patience": args.patience,
            "ae_batch_size_windows": args.ae_batch_size,
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "gnn_weight_decay": args.gnn_weight_decay,
            "transformer_weight_decay": args.transformer_weight_decay,
            "scaler": "Min-Max fit on benign training flows only; transformed values clipped to [-10, 10]",
            "checkpoint_selection": "validation PR-AUC",
            "threshold_selection": "validation macro F1",
            "fanout": args.fanout,
        },
        "history": history,
        "artifacts": {
            "checkpoint": str((output / "graphids.pt").resolve()),
            "predictions": str((output / "predictions.csv").resolve()),
        },
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output.resolve()),
        "best_epoch": best_epoch,
        "validation_PR_AUC": best_pr_auc,
        "test_macro_F1": test_metrics["macro_f1"],
        "test_PR_AUC": test_metrics["pr_auc_average_precision"],
    }, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Labeled flow CSV or Parquet")
    parser.add_argument("--output", type=Path, default=Path("results/graphids"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--ae-batch-size", type=int, default=4,
                        help="Number of 512-flow windows per optimizer step (lower this on small GPUs)")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--fanout", type=int, default=32768,
                        help="Maximum sampled incoming flows per host")
    parser.add_argument("--edge-embedding-dim", type=int, default=64)
    parser.add_argument("--transformer-dim", type=int, default=32)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=1)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--gnn-dropout", type=float, default=0.5)
    parser.add_argument("--transformer-dropout", type=float, default=0.2)
    parser.add_argument("--positional-encoding", choices=("none", "learnable", "sinusoidal"),
                        default="none")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gnn-weight-decay", type=float, default=0.6)
    parser.add_argument("--transformer-weight-decay", type=float, default=0.04)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    positive = (args.epochs, args.patience, args.ae_batch_size, args.window_size,
                args.edge_embedding_dim, args.transformer_dim, args.attention_heads,
                args.transformer_layers, args.fanout, args.cpu_threads)
    if any(value < 1 for value in positive):
        parser.error("Epochs, patience, batch sizes, dimensions and CPU threads must be positive")
    if not 0 <= args.mask_ratio < 1:
        parser.error("--mask-ratio must be in [0, 1)")
    if not 0 <= args.gnn_dropout < 1 or not 0 <= args.transformer_dropout < 1:
        parser.error("Dropout values must be in [0, 1)")
    if args.learning_rate <= 0 or args.gnn_weight_decay < 0 or args.transformer_weight_decay < 0:
        parser.error("Learning rate must be positive and weight decays non-negative")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"GraphIDS failed: {error}") from error

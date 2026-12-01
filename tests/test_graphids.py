import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graphids import GraphIDS, GraphIDSConfig, incoming_edge_means
from score_graphids import score
from train_graphids import run


class GraphIDSTests(unittest.TestCase):
    def test_incoming_edge_means_are_directional_and_zero_for_isolates(self):
        features = torch.tensor([[2.0, 4.0], [4.0, 8.0], [9.0, 1.0]])
        destinations = torch.tensor([1, 1, 2])
        result = incoming_edge_means(features, destinations, node_count=4)
        torch.testing.assert_close(result[0], torch.zeros(2))
        torch.testing.assert_close(result[1], torch.tensor([3.0, 6.0]))
        torch.testing.assert_close(result[2], torch.tensor([9.0, 1.0]))
        torch.testing.assert_close(result[3], torch.zeros(2))

    def test_incoming_edge_means_respect_fanout(self):
        torch.manual_seed(7)
        features = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        destinations = torch.zeros(10, dtype=torch.long)
        result = incoming_edge_means(features, destinations, node_count=1, fanout=3)
        self.assertEqual(result.shape, (1, 2))
        self.assertTrue((result[0] >= features.min(dim=0).values).all())
        self.assertTrue((result[0] <= features.max(dim=0).values).all())

    def test_transformer_reconstructs_valid_padded_windows(self):
        config = GraphIDSConfig(
            feature_dim=3, edge_embedding_dim=8, transformer_dim=8,
            attention_heads=2, window_size=4, mask_ratio=0.15,
        )
        model = GraphIDS(config)
        values = torch.randn(2, 4, 8)
        valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
        model.train()
        train_output = model.reconstruct(values, valid)
        model.eval()
        eval_output = model.reconstruct(values, valid)
        self.assertEqual(train_output.shape, values.shape)
        self.assertEqual(eval_output.shape, values.shape)
        self.assertTrue(torch.isfinite(train_output).all())
        self.assertTrue(torch.isfinite(eval_output).all())

    def test_training_writes_loadable_outputs_on_synthetic_flows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "synthetic.csv"
            row_count = 80
            labels = np.tile([0, 1], row_count // 2)
            frame = pd.DataFrame({
                "Src IP": [f"10.0.0.{index % 8 + 1}" for index in range(row_count)],
                "Dst IP": [f"10.0.1.{index % 8 + 1}" for index in range(row_count)],
                "Label": labels,
                "Attack": np.where(labels == 0, "BENIGN", "attack"),
                "FLOW_START_MILLISECONDS": np.arange(row_count, dtype=np.int64),
                "FLOW_DURATION_MILLISECONDS": np.arange(row_count, dtype=np.float64) + 1,
                "Flow Duration": np.random.default_rng(42).normal(
                    loc=labels * 2, scale=0.2, size=row_count
                ),
                "Tot Fwd Pkts": np.random.default_rng(43).uniform(size=row_count),
            })
            frame.to_csv(input_path, index=False)
            args = type("Args", (), {
                "seed": 42,
                "device": "cpu",
                "cpu_threads": 1,
                "data": input_path,
                "output": root / "results",
                "epochs": 1,
                "patience": 1,
                "ae_batch_size": 1,
                "window_size": 4,
                "fanout": 32768,
                "edge_embedding_dim": 8,
                "transformer_dim": 8,
                "attention_heads": 2,
                "transformer_layers": 1,
                "gnn_dropout": 0.1,
                "transformer_dropout": 0.1,
                "mask_ratio": 0.15,
                "positional_encoding": "none",
                "learning_rate": 1e-4,
                "gnn_weight_decay": 0.01,
                "transformer_weight_decay": 0.01,
            })()
            run(args)
            result_dir = root / "results" / "synthetic"
            report = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(result_dir / "predictions.csv")
            checkpoint = torch.load(result_dir / "graphids.pt", map_location="cpu", weights_only=True)
            self.assertEqual(len(predictions), 8)
            self.assertIn("pr_auc_average_precision", report["test_metrics"])
            self.assertIn("FLOW_DURATION_MILLISECONDS", report["feature_columns"])
            self.assertNotIn("FLOW_START_MILLISECONDS", report["feature_columns"])
            self.assertIn("model_state_dict", checkpoint)
            scored_path = root / "scored.csv"
            scored_rows = score(
                result_dir / "graphids.pt", input_path, scored_path,
                device_name="cpu", batch_size=2,
            )
            self.assertEqual(scored_rows, row_count)
            self.assertEqual(len(pd.read_csv(scored_path)), row_count)
            input_with_missing_endpoint = root / "inference_with_missing_endpoint.csv"
            frame.loc[0, "Src IP"] = None
            frame.to_csv(input_with_missing_endpoint, index=False)
            skipped_output = root / "scored_without_invalid_endpoint.csv"
            scored_rows = score(
                result_dir / "graphids.pt", input_with_missing_endpoint, skipped_output,
                device_name="cpu", batch_size=2,
            )
            skipped_predictions = pd.read_csv(skipped_output)
            self.assertEqual(scored_rows, row_count - 1)
            self.assertNotIn(0, skipped_predictions["input_row"].to_numpy())


if __name__ == "__main__":
    unittest.main()

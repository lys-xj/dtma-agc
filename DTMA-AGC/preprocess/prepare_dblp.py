import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_feature_matrix, load_label_vector


def parse_args():
    parser = argparse.ArgumentParser(description="Convert DBLP features, labels, and native graph")
    parser.add_argument("--features", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--edges", default=None, help="Edge list with two or three columns")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--expected-dim", type=int, default=334)
    parser.add_argument("--expected-classes", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    x = load_feature_matrix(args.features)
    y = load_label_vector(args.labels)

    if x.ndim != 2 or x.shape[1] != args.expected_dim:
        raise ValueError(f"Expected {args.expected_dim} features, got shape {x.shape}")
    if len(x) != len(y):
        raise ValueError(f"Feature/label size mismatch: {len(x)} vs {len(y)}")
    if len(np.unique(y)) != args.expected_classes:
        raise ValueError(f"Expected {args.expected_classes} classes, got {len(np.unique(y))}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / "dblp.txt", x.astype(np.float32), fmt="%.6f")
    np.savetxt(output_dir / "dblp_label.txt", y.astype(np.int64), fmt="%d")

    if args.edges:
        edges = np.genfromtxt(args.edges, dtype=np.float32)
        if edges.ndim == 1:
            edges = edges.reshape(1, -1)
        if edges.shape[1] == 2:
            edges = np.column_stack([edges, np.ones(len(edges), dtype=np.float32)])
        graph_dir = output_dir.parent / "graph"
        graph_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(graph_dir / "dblp_graph.txt", edges[:, :3], fmt="%d %d %.6f")
        print(f"Saved DBLP graph to {graph_dir / 'dblp_graph.txt'}")

    print(f"Saved {x.shape[0]} DBLP samples to {output_dir / 'dblp.txt'}")


if __name__ == "__main__":
    main()

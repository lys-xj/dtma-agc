import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_label_vector, load_feature_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Convert the standard 561-dimensional HHAR features")
    parser.add_argument("--features", required=True, help="Path to hhar_features.txt/.npy/.csv")
    parser.add_argument("--labels", required=True, help="Path to hhar_labels.txt/.npy/.csv")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--expected-dim", type=int, default=561)
    parser.add_argument("--expected-classes", type=int, default=6)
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
    np.savetxt(output_dir / "hhar.txt", x.astype(np.float32), fmt="%.6f")
    np.savetxt(output_dir / "hhar_label.txt", y.astype(np.int64), fmt="%d")
    print(f"Saved {x.shape[0]} HHAR samples to {output_dir / 'hhar.txt'}")


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_feature_matrix, load_label_vector


def parse_args():
    parser = argparse.ArgumentParser(description="Validate and transform ACM bag-of-words features to TF-IDF with L2 normalization")
    parser.add_argument("--input", default="data/acm.txt")
    parser.add_argument("--labels", default="data/acm_label.txt")
    parser.add_argument("--output", default="data/acm_tfidf_l2.txt")
    parser.add_argument("--expected-dim", type=int, default=1870)
    parser.add_argument("--expected-classes", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    x = load_feature_matrix(args.input)
    y = load_label_vector(args.labels)

    if x.ndim != 2 or x.shape[1] != args.expected_dim:
        raise ValueError(f"Expected {args.expected_dim} features, got shape {x.shape}")
    if len(x) != len(y):
        raise ValueError(f"Feature/label size mismatch: {len(x)} vs {len(y)}")
    if len(np.unique(y)) != args.expected_classes:
        raise ValueError(f"Expected {args.expected_classes} classes, got {len(np.unique(y))}")

    x_tfidf = TfidfTransformer(norm="l2", use_idf=True).fit_transform(x).toarray().astype(np.float32)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, x_tfidf, fmt="%.6f")
    print(f"Saved TF-IDF L2-normalized ACM features to {output}")
    print("The original data/acm.txt is retained. The default loader applies the same transformation when transform_on_load is true.")


if __name__ == "__main__":
    main()

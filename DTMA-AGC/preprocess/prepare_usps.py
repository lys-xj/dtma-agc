import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_feature_matrix, load_label_vector


def parse_args():
    parser = argparse.ArgumentParser(description="Convert USPS images to 256-dimensional normalized vectors")
    parser.add_argument("--source", choices=["openml", "mat", "npy"], default="openml")
    parser.add_argument("--input", default=None, help="MAT file for --source mat")
    parser.add_argument("--features", default=None, help="Feature npy file for --source npy")
    parser.add_argument("--labels", default=None, help="Label npy file for --source npy")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--l2-normalize", action="store_true", default=True)
    parser.add_argument("--no-l2-normalize", dest="l2_normalize", action="store_false")
    return parser.parse_args()


def load_usps(args):
    if args.source == "openml":
        from sklearn.datasets import fetch_openml

        data = fetch_openml("usps", version=1, as_frame=False, parser="liac-arff")
        return data.data.astype(np.float32), data.target.astype(np.int64)

    if args.source == "mat":
        import scipy.io as sio

        mat = sio.loadmat(args.input)
        x_key = next((key for key in ["X", "x", "data", "features"] if key in mat), None)
        y_key = next((key for key in ["y", "Y", "labels", "target"] if key in mat), None)
        if x_key is None or y_key is None:
            raise KeyError("MAT file must contain feature and label arrays such as X and y")
        return mat[x_key].astype(np.float32), mat[y_key].ravel().astype(np.int64)

    if args.features is None or args.labels is None:
        raise ValueError("--source npy requires --features and --labels")
    return load_feature_matrix(args.features), load_label_vector(args.labels)


def main():
    args = parse_args()
    x, y = load_usps(args)

    if x.ndim != 2 or x.shape[1] != 256:
        raise ValueError(f"Expected 256 features, got shape {x.shape}")
    if len(x) != len(y):
        raise ValueError(f"Feature/label size mismatch: {len(x)} vs {len(y)}")

    if np.nanmax(x) > 1.0:
        x = x / 255.0
    if args.l2_normalize:
        x = normalize(x, norm="l2").astype(np.float32)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / "usps.txt", x, fmt="%.6f")
    np.savetxt(output_dir / "usps_label.txt", y.astype(np.int64), fmt="%d")
    print(f"Saved {x.shape[0]} USPS samples to {output_dir / 'usps.txt'}")


if __name__ == "__main__":
    main()

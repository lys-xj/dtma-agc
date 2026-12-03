import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description="Sample Reuters documents and build 2000-dim TF-IDF features")
    parser.add_argument("--input", required=True, help="JSONL/JSON/CSV file containing text and integer label fields")
    parser.add_argument("--labels", default=None, help="Optional label file when --input is a plain text file")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--stratified", action="store_true", help="sample with class stratification")
    return parser.parse_args()


def load_records(args):
    path = Path(args.input)
    if path.suffix.lower() in [".jsonl", ".json"]:
        with open(path, "r", encoding="utf-8") as f:
            if path.suffix.lower() == ".jsonl":
                records = [json.loads(line) for line in f if line.strip()]
            else:
                records = json.load(f)
        texts = [str(record[args.text_field]) for record in records]
        labels = np.array([int(record[args.label_field]) for record in records], dtype=np.int64)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        texts = frame[args.text_field].astype(str).tolist()
        labels = frame[args.label_field].astype(int).to_numpy()
    else:
        texts = path.read_text(encoding="utf-8").splitlines()
        if args.labels is None:
            raise ValueError("A plain text input requires --labels")
        labels = np.loadtxt(args.labels, dtype=np.int64).ravel()

    if len(texts) != len(labels):
        raise ValueError(f"Text/label size mismatch: {len(texts)} vs {len(labels)}")
    return texts, labels


def main():
    args = parse_args()
    texts, labels = load_records(args)
    valid = np.isin(labels, [0, 1, 2, 3])
    texts = [text for text, keep in zip(texts, valid) if keep]
    labels = labels[valid]

    if len(texts) < args.n_samples:
        raise ValueError(f"Only {len(texts)} valid documents, fewer than {args.n_samples}")

    rng = np.random.default_rng(args.seed)
    if args.stratified:
        from sklearn.model_selection import train_test_split

        selected, _ = train_test_split(
            np.arange(len(texts)),
            train_size=args.n_samples,
            stratify=labels,
            random_state=args.seed,
        )
    else:
        selected = rng.choice(len(texts), size=args.n_samples, replace=False)

    selected_texts = [texts[i] for i in selected]
    selected_labels = labels[selected]

    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b\w\w+\b",
    )
    features = vectorizer.fit_transform(selected_texts)
    features = normalize(features, norm="l2").toarray().astype(np.float32)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / "reuters.txt", features, fmt="%.6f")
    np.savetxt(output_dir / "reuters_label.txt", selected_labels.astype(np.int64), fmt="%d")
    print(f"Saved {features.shape} Reuters TF-IDF features to {output_dir / 'reuters.txt'}")
    print("Class counts:", np.bincount(selected_labels, minlength=4).tolist())


if __name__ == "__main__":
    main()

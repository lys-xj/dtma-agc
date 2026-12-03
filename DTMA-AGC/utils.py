import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch.utils.data import Dataset

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "datasets.json"


def load_config(dataset, config_path=None):
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)

    defaults = raw_config.get("defaults", {})
    if dataset not in raw_config:
        raise KeyError(f"Dataset '{dataset}' is not defined in {config_path}")

    config = dict(defaults)
    config.update(raw_config[dataset])
    config["dataset"] = dataset

    for key in ["data_path", "label_path", "graph_path", "pretrain_path", "result_dir"]:
        if key in config and isinstance(config[key], str):
            config[key] = config[key].format(dataset=dataset, top_k=config.get("top_k"))

    for key in ["data_path", "label_path", "graph_path", "pretrain_path", "result_dir"]:
        path = Path(config[key])
        if not path.is_absolute():
            config[key] = str(BASE_DIR / path)

    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_feature_matrix(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix == ".npz":
        with np.load(path) as data:
            key = "x" if "x" in data.files else data.files[0]
            return data[key].astype(np.float32)
    if path.suffix == ".csv":
        return pd.read_csv(path, header=None).values.astype(np.float32)
    return np.loadtxt(path, dtype=np.float32)


def load_label_vector(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.int64)
    if path.suffix == ".npz":
        with np.load(path) as data:
            key = "y" if "y" in data.files else data.files[0]
            return data[key].astype(np.int64)
    if path.suffix == ".csv":
        return pd.read_csv(path, header=None).values.ravel().astype(np.int64)
    return np.loadtxt(path, dtype=np.int64).ravel()


class AttributedGraphDataset(Dataset):
    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.x[idx]),
            torch.from_numpy(np.array(self.y[idx])),
            torch.tensor(idx, dtype=torch.long),
        )


def load_data(dataset, config=None):
    if config is None:
        config = load_config(dataset)

    x = load_feature_matrix(config["data_path"])
    if config.get("transform_on_load", False):
        if config.get("feature_normalization") == "tfidf_l2":
            x = TfidfTransformer(norm="l2", use_idf=True).fit_transform(x).toarray().astype(np.float32)
        elif config.get("feature_normalization") == "l2":
            x = normalize(x, norm="l2").astype(np.float32)
    y = load_label_vector(config["label_path"])
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Feature and label sizes do not match: {x.shape[0]} vs {y.shape[0]}")
    return AttributedGraphDataset(x, y)


def normalize_adj(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    return r_mat_inv.dot(mx)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def load_graph(dataset=None, k=None, graph_path=None, config=None, n_nodes=None):
    if config is None and dataset is not None:
        config = load_config(dataset)

    if graph_path is None:
        if config is not None and config.get("graph_path"):
            graph_path = config["graph_path"]
        elif k is not None and dataset is not None:
            graph_path = str(BASE_DIR / "graph" / f"{dataset}{k}_graph.txt")
        elif dataset is not None:
            graph_path = str(BASE_DIR / "graph" / f"{dataset}_graph.txt")
        else:
            raise ValueError("Either graph_path or dataset must be provided.")

    graph_path = Path(graph_path)
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph file not found: {graph_path}. Run calcu_graph.py or preprocess/build_graph.py first."
        )

    if n_nodes is None:
        if config is not None and Path(config["data_path"]).exists():
            n_nodes = load_feature_matrix(config["data_path"]).shape[0]
        else:
            edges = np.genfromtxt(graph_path, dtype=np.int64)
            n_nodes = int(edges[:, :2].max()) + 1

    edges_unordered = np.genfromtxt(graph_path, dtype=np.float32)
    if edges_unordered.ndim == 1:
        edges_unordered = edges_unordered.reshape(1, -1)

    if edges_unordered.shape[1] == 3:
        edges = edges_unordered[:, :2].astype(np.int64)
        weights = edges_unordered[:, 2].astype(np.float32)
    else:
        edges = edges_unordered[:, :2].astype(np.int64)
        weights = np.ones(edges.shape[0], dtype=np.float32)

    adj = sp.coo_matrix((weights, (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes), dtype=np.float32)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = adj + sp.eye(n_nodes)
    adj = normalize_adj(adj)
    return sparse_mx_to_torch_sparse_tensor(adj)


def build_mutual_knn_graph(features, k, metric="euclidean", mutual=True, binary=True):
    features = np.asarray(features, dtype=np.float32)
    n_nodes = features.shape[0]
    k_effective = min(int(k) + 1, n_nodes)

    nn = NearestNeighbors(n_neighbors=k_effective, metric=metric, n_jobs=-1)
    nn.fit(features)
    neighbor_indices = nn.kneighbors(features, return_distance=False)

    neighbor_sets = [set(int(j) for j in row if int(j) != i) for i, row in enumerate(neighbor_indices)]
    rows, cols, values = [], [], []

    for i in range(n_nodes):
        for j in neighbor_sets[i]:
            if mutual and i not in neighbor_sets[j]:
                continue
            rows.append(i)
            cols.append(j)
            values.append(1.0)

    adj = sp.coo_matrix((values, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj.eliminate_zeros()
    return adj


def save_graph_edges(adj, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adj = adj.tocoo()
    with open(output_path, "w", encoding="utf-8") as f:
        for i, j, weight in zip(adj.row, adj.col, adj.data):
            if i != j:
                f.write(f"{int(i)} {int(j)} {float(weight):.6f}\n")


def silhouette_kmeans(z, n_clusters, n_init=20, base_seed=42):
    z = np.asarray(z, dtype=np.float32)
    best_score = -np.inf
    best_model = None
    best_labels = None

    for init_id in range(n_init):
        kmeans = KMeans(
            n_clusters=n_clusters,
            n_init=1,
            random_state=base_seed + init_id,
        )
        labels = kmeans.fit_predict(z)
        if len(np.unique(labels)) < n_clusters:
            continue
        score = silhouette_score(z, labels, metric="euclidean")
        if score > best_score:
            best_score = score
            best_model = kmeans
            best_labels = labels

    if best_model is None:
        best_model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=base_seed)
        best_labels = best_model.fit_predict(z)
        best_score = silhouette_score(z, best_labels, metric="euclidean")

    return best_model, best_labels, float(best_score)


def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def summarize_metrics(run_results):
    metric_names = ["acc", "nmi", "ari", "f1"]
    summary = {}
    for metric in metric_names:
        values = np.array([run[metric] for run in run_results], dtype=np.float64)
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "values": [float(v) for v in values],
        }
    return summary

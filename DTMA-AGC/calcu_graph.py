import argparse
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

from utils import BASE_DIR, build_mutual_knn_graph, load_config, load_data, save_graph_edges

os.chdir(BASE_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Build dataset graphs for DTMA-AGC")
    parser.add_argument("--dataset", type=str, default="acm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--metric", type=str, default=None, choices=["euclidean", "cosine"])
    parser.add_argument("--mutual", dest="mutual", action="store_true", default=True)
    parser.add_argument("--no-mutual", dest="mutual", action="store_false")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="rebuild a native graph dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.dataset, args.config)

    if args.k is not None:
        config["top_k"] = args.k
    if args.metric is not None:
        config["metric"] = args.metric
    config["mutual_knn"] = args.mutual

    output_path = args.output or config["graph_path"]

    if config.get("graph_type") == "native" and not args.force:
        if os.path.exists(output_path):
            print(f"Native graph is already available: {output_path}")
            print("Use --force only when you intentionally want to rebuild it from features.")
            return
        raise FileNotFoundError(
            f"Native graph not found: {output_path}. Place the original edge file there or use --force."
        )

    dataset = load_data(args.dataset, config)
    adj = build_mutual_knn_graph(
        dataset.x,
        k=config["top_k"],
        metric=config["metric"],
        mutual=config["mutual_knn"],
        binary=True,
    )
    save_graph_edges(adj, output_path)
    print(
        f"Graph saved to {output_path} | nodes={adj.shape[0]} | "
        f"edges={adj.nnz} | k={config['top_k']} | metric={config['metric']} | mutual={config['mutual_knn']}"
    )


if __name__ == "__main__":
    main()

import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from sklearn.metrics import silhouette_score

from evaluation import eva
from models import DTMA, target_distribution
from utils import (
    BASE_DIR,
    load_config,
    load_data,
    load_graph,
    save_json,
    set_seed,
    silhouette_kmeans,
    summarize_metrics,
)

os.chdir(BASE_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DTMA-AGC")
    parser.add_argument("--dataset", type=str, default="acm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--pretrain-path", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def train_one_run(config, dataset, run_index, device):
    run_seed = config["seed"] + run_index
    set_seed(run_seed)

    adj = load_graph(config=config, n_nodes=len(dataset))
    adj = adj.to(device)
    data = torch.tensor(dataset.x, dtype=torch.float32, device=device)
    y = dataset.y

    model = DTMA(config, config["pretrain_path"], device).to(device)

    attention_modules = [model.mlp1, model.mlp2, model.mlp3, model.mlp_scale]
    attention_params = []
    for module in attention_modules:
        attention_params.extend(list(module.parameters()))
    attention_param_ids = {id(p) for p in attention_params}
    main_params = [p for p in model.parameters() if id(p) not in attention_param_ids]

    optimizer = Adam(
        [
            {"params": main_params, "lr": config["main_lr"]},
            {"params": attention_params, "lr": config["main_lr"] * 1.2},
        ],
        lr=config["main_lr"],
    )

    with torch.no_grad():
        _, _, _, _, initial_z = model.ae(data)
    kmeans, initial_labels, silhouette_score_value = silhouette_kmeans(
        initial_z.detach().cpu().numpy(),
        n_clusters=config["n_clusters"],
        n_init=config["kmeans_n_init"],
        base_seed=run_seed,
    )
    model.cluster_layer.data = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
    print(f"Run {run_index + 1}/{config['runs']} | seed={run_seed} | K-means silhouette={silhouette_score_value:.4f}")
    eva(y, initial_labels, "initial")

    start_time = time.time()
    p = None

    for epoch in range(config["epochs_main"]):
        model.train()
        x_bar, q, pred, _ = model(data, adj)
        p = target_distribution(q.detach())

        clustering_loss = F.kl_div(q.log(), p, reduction="batchmean")
        gcn_loss = F.kl_div(pred.log(), p, reduction="batchmean")
        align_loss = F.kl_div(pred.log(), q, reduction="batchmean")
        reconstruction_loss = F.mse_loss(x_bar, data)

        loss = (
            config["loss_weights"]["clustering"] * clustering_loss
            + config["loss_weights"]["gcn"] * gcn_loss
            + config["loss_weights"]["align"] * align_loss
            + config["loss_weights"]["reconstruction"] * reconstruction_loss
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % config["eval_every"] == 0 or epoch == config["epochs_main"] - 1:
            model.eval()
            with torch.no_grad():
                _, eval_q, eval_pred, _ = model(data, adj)
                q_labels = eval_q.argmax(dim=1).cpu().numpy()
                pred_labels = eval_pred.argmax(dim=1).cpu().numpy()
            eva(y, q_labels, f"{epoch}-Q")
            eva(y, pred_labels, f"{epoch}-P")

    model.eval()
    with torch.no_grad():
        _, final_q, _, final_z = model(data, adj)
        final_labels = final_q.argmax(dim=1).cpu().numpy()
    final_metrics = eva(y, final_labels, "final")
    final_silhouette = (
        float(silhouette_score(final_z.detach().cpu().numpy(), final_labels))
        if len(np.unique(final_labels)) > 1
        else None
    )
    elapsed_minutes = (time.time() - start_time) / 60.0

    result = {
        "dataset": config["dataset"],
        "run": run_index,
        "seed": run_seed,
        "initial_silhouette": silhouette_score_value,
        "final_silhouette": final_silhouette,
        "train_time_minutes": elapsed_minutes,
        **final_metrics,
    }

    run_path = os.path.join(config["result_dir"], f"{config['dataset']}_run{run_index}.json")
    save_json(result, run_path)
    print(f"Saved run result to {run_path}")
    return result


def main():
    args = parse_args()
    config = load_config(args.dataset, args.config)

    if args.runs is not None:
        config["runs"] = args.runs
    if args.seed is not None:
        config["seed"] = args.seed
    if args.lr is not None:
        config["main_lr"] = args.lr
    if args.epochs is not None:
        config["epochs_main"] = args.epochs
    if args.top_k is not None:
        config["top_k"] = args.top_k
    if args.alpha is not None:
        config["alpha"] = args.alpha
    if args.tau is not None:
        config["temperature"] = args.tau
    if args.pretrain_path is not None:
        config["pretrain_path"] = args.pretrain_path
    config["eval_every"] = args.eval_every

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = load_data(args.dataset, config)

    print("=" * 60)
    print(f"DTMA-AGC | dataset={args.dataset} | device={device}")
    print(f"n_clusters={config['n_clusters']} | n_input={config['n_input']} | top_k={config['top_k']}")
    print(f"main_lr={config['main_lr']} | alpha={config['alpha']} | tau={config['temperature']}")
    print(f"epochs={config['epochs_main']} | runs={config['runs']} | seed={config['seed']}")
    print("=" * 60)

    run_results = []
    for run_index in range(config["runs"]):
        run_results.append(train_one_run(config, dataset, run_index, device))

    summary = summarize_metrics(run_results)
    summary_payload = {
        "dataset": config["dataset"],
        "runs": config["runs"],
        "seed": config["seed"],
        "config": {
            "n_clusters": config["n_clusters"],
            "n_input": config["n_input"],
            "top_k": config["top_k"],
            "main_lr": config["main_lr"],
            "pretrain_lr": config["pretrain_lr"],
            "alpha": config["alpha"],
            "temperature": config["temperature"],
            "epochs_main": config["epochs_main"],
            "epochs_pretrain": config["epochs_pretrain"],
            "batch_size": config["batch_size"],
            "loss_weights": config["loss_weights"],
            "kmeans_n_init": config["kmeans_n_init"],
            "kmeans_selection": config["kmeans_selection"],
        },
        "summary": summary,
        "run_results": run_results,
    }
    summary_path = os.path.join(config["result_dir"], f"summary_{config['dataset']}.json")
    save_json(summary_payload, summary_path)

    print("=" * 60)
    print(f"Summary for {args.dataset}")
    for metric in ["acc", "nmi", "ari", "f1"]:
        values = summary[metric]
        print(f"{metric.upper()}: {values['mean']:.4f} ± {values['std']:.4f}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()

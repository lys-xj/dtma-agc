import argparse
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import AE
from utils import BASE_DIR, load_config, load_data, set_seed

os.chdir(BASE_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain the autoencoder for DTMA-AGC")
    parser.add_argument("--dataset", type=str, default="acm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--pretrain-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.dataset, args.config)

    if args.seed is not None:
        config["seed"] = args.seed
    if args.epochs is not None:
        config["epochs_pretrain"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.lr is not None:
        config["pretrain_lr"] = args.lr
    if args.pretrain_path is not None:
        config["pretrain_path"] = args.pretrain_path

    set_seed(config["seed"])
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = load_data(args.dataset, config)
    x = torch.from_numpy(dataset.x).float()
    train_loader = DataLoader(
        TensorDataset(x),
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=False,
    )

    dims = config["hidden_dims"]
    model = AE(
        n_enc_1=dims[0],
        n_enc_2=dims[1],
        n_enc_3=dims[2],
        n_dec_1=dims[2],
        n_dec_2=dims[1],
        n_dec_3=dims[0],
        n_input=config["n_input"],
        n_z=config["n_z"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["pretrain_lr"], weight_decay=1e-5)

    print("=" * 60)
    print(f"Pretraining AE | dataset={args.dataset} | device={device}")
    print(f"epochs={config['epochs_pretrain']} | batch_size={config['batch_size']} | lr={config['pretrain_lr']}")
    print("=" * 60)

    for epoch in range(config["epochs_pretrain"]):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            x_bar, _ = model(batch_x)
            loss = F.mse_loss(x_bar, batch_x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        if epoch % 5 == 0 or epoch == config["epochs_pretrain"] - 1:
            print(f"Epoch {epoch:03d} | recon loss {epoch_loss / max(n_batches, 1):.6f}")

    os.makedirs(os.path.dirname(config["pretrain_path"]), exist_ok=True)
    torch.save(model.state_dict(), config["pretrain_path"])
    print(f"Pretrained weights saved to {config['pretrain_path']}")


if __name__ == "__main__":
    main()

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from torch.nn.parameter import Parameter

from GNN import DynamicTopologyModule, GNNLayer


class DimensionAttention(nn.Module):
    def __init__(self, feat_dim, reduction_ratio=4):
        super(DimensionAttention, self).__init__()
        self.hidden_dim = max(1, feat_dim // reduction_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, self.hidden_dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(self.hidden_dim, feat_dim),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias, 5.0)

    def forward(self, x):
        attention = torch.sigmoid(self.mlp(x))
        return x * attention


class AE(nn.Module):
    def __init__(self, n_enc_1, n_enc_2, n_enc_3, n_dec_1, n_dec_2, n_dec_3, n_input, n_z):
        super(AE, self).__init__()
        self.enc_1 = Linear(n_input, n_enc_1)
        self.enc_2 = Linear(n_enc_1, n_enc_2)
        self.enc_3 = Linear(n_enc_2, n_enc_3)
        self.z_layer = Linear(n_enc_3, n_z)

        self.dec_1 = Linear(n_z, n_dec_1)
        self.dec_2 = Linear(n_dec_1, n_dec_2)
        self.dec_3 = Linear(n_dec_2, n_dec_3)
        self.x_bar_layer = Linear(n_dec_3, n_input)

        self.attention_enc = DimensionAttention(n_enc_3)

    def forward(self, x):
        enc_h1 = F.relu(self.enc_1(x))
        enc_h2 = F.relu(self.enc_2(enc_h1))
        enc_h3 = F.relu(self.enc_3(enc_h2))
        enc_h3_attn = self.attention_enc(enc_h3)
        z = self.z_layer(enc_h3_attn)

        dec_h1 = F.relu(self.dec_1(z))
        dec_h2 = F.relu(self.dec_2(dec_h1))
        dec_h3 = F.relu(self.dec_3(dec_h2))
        x_bar = self.x_bar_layer(dec_h3)
        return x_bar, enc_h1, enc_h2, enc_h3, z


class MLP_1(nn.Module):
    def __init__(self, n_mlp):
        super(MLP_1, self).__init__()
        self.w1 = Linear(n_mlp, 2)

    def forward(self, mlp_in):
        return F.softmax(F.leaky_relu(self.w1(mlp_in)), dim=1)


class MLP_2(nn.Module):
    def __init__(self, n_mlp):
        super(MLP_2, self).__init__()
        self.w2 = Linear(n_mlp, 2)

    def forward(self, mlp_in):
        return F.softmax(F.leaky_relu(self.w2(mlp_in)), dim=1)


class MLP_3(nn.Module):
    def __init__(self, n_mlp):
        super(MLP_3, self).__init__()
        self.w3 = Linear(n_mlp, 2)

    def forward(self, mlp_in):
        return F.softmax(F.leaky_relu(self.w3(mlp_in)), dim=1)


class MLP_L(nn.Module):
    def __init__(self, n_mlp):
        super(MLP_L, self).__init__()
        self.wl = Linear(n_mlp, 5)

    def forward(self, mlp_in):
        return F.softmax(F.leaky_relu(self.wl(mlp_in)), dim=1)


class DTMA(nn.Module):
    def __init__(self, config, pretrain_path, device, v=1.0):
        super(DTMA, self).__init__()
        self.config = config
        self.device = device
        self.v = v

        dims = config["hidden_dims"]
        n_input = config["n_input"]
        n_z = config["n_z"]
        n_clusters = config["n_clusters"]

        self.ae = AE(
            n_enc_1=dims[0],
            n_enc_2=dims[1],
            n_enc_3=dims[2],
            n_dec_1=dims[2],
            n_dec_2=dims[1],
            n_dec_3=dims[0],
            n_input=n_input,
            n_z=n_z,
        )

        pretrain_path = Path(pretrain_path)
        if pretrain_path.exists():
            state_dict = torch.load(pretrain_path, map_location=device)
            self.ae.load_state_dict(state_dict, strict=False)
        else:
            raise FileNotFoundError(
                f"Pretrained AE weights not found: {pretrain_path}. Run pretrain.py first."
            )

        self.dtm = DynamicTopologyModule(
            top_k=config["top_k"],
            temperature=config["temperature"],
            alpha=config["alpha"],
        )

        self.agcn_0 = GNNLayer(n_input, dims[0])
        self.agcn_1 = GNNLayer(dims[0], dims[1])
        self.agcn_2 = GNNLayer(dims[1], dims[2])
        self.agcn_3 = GNNLayer(dims[2], dims[3])
        self.agcn_z = GNNLayer(dims[3], n_clusters)

        self.mlp1 = MLP_1(2 * dims[0])
        self.mlp2 = MLP_2(2 * dims[1])
        self.mlp3 = MLP_3(2 * dims[2])
        self.mlp_scale = MLP_L(5 * n_z)

        self.fc_z1 = Linear(dims[0], n_z)
        self.fc_z2 = Linear(dims[1], n_z)
        self.fc_z3 = Linear(dims[2], n_z)
        self.fc_z4 = Linear(dims[3], n_z)

        self.cluster_layer = Parameter(torch.Tensor(n_clusters, n_z))
        torch.nn.init.xavier_normal_(self.cluster_layer.data)

    def forward(self, x, adj):
        x_bar, tra1, tra2, tra3, z = self.ae(x)

        adj = self.dtm(tra3, adj)

        z1 = self.agcn_0(x, adj)
        m1 = F.normalize(self.mlp1(torch.cat((tra1, z1), dim=1)), p=2, dim=1)
        z1_fused = m1[:, 0:1] * z1 + m1[:, 1:2] * tra1
        z1_mapped = self.fc_z1(z1_fused)

        z2 = self.agcn_1(z1_fused, adj)
        m2 = F.normalize(self.mlp2(torch.cat((tra2, z2), dim=1)), p=2, dim=1)
        z2_fused = m2[:, 0:1] * z2 + m2[:, 1:2] * tra2
        z2_mapped = self.fc_z2(z2_fused)

        z3 = self.agcn_2(z2_fused, adj)
        m3 = F.normalize(self.mlp3(torch.cat((tra3, z3), dim=1)), p=2, dim=1)
        z3_fused = m3[:, 0:1] * z3 + m3[:, 1:2] * tra3
        z3_mapped = self.fc_z3(z3_fused)

        z4 = self.agcn_3(z3_fused, adj)
        z4_mapped = self.fc_z4(z4)

        scale_features = torch.cat((z1_mapped, z2_mapped, z3_mapped, z4_mapped, z), dim=1)
        scale_weights = F.normalize(self.mlp_scale(scale_features), p=2, dim=1)
        fused_all = (
            scale_weights[:, 0:1] * z1_mapped
            + scale_weights[:, 1:2] * z2_mapped
            + scale_weights[:, 2:3] * z3_mapped
            + scale_weights[:, 3:4] * z4_mapped
            + scale_weights[:, 4:5] * z
        )

        predict = F.softmax(self.agcn_z(fused_all, adj, active=False), dim=1)

        q = 1.0 / (1.0 + torch.sum(torch.pow(z.unsqueeze(1) - self.cluster_layer, 2), 2) / self.v)
        q = q.pow((self.v + 1.0) / 2.0)
        q = (q.t() / torch.sum(q, 1)).t()

        return x_bar, q, predict, z


def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()

import torch
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter


class GNNLayer(Module):
    def __init__(self, in_features, out_features):
        super(GNNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=True):
        support = torch.mm(features, self.weight)
        if adj.is_sparse:
            adj = adj.to_dense()
        output = torch.mm(adj, support)
        if active:
            output = F.leaky_relu(output, negative_slope=0.2)
        return output


class DynamicTopologyModule(Module):
    def __init__(self, top_k, temperature=1.0, alpha=0.3, stop_gradient=True, eps=1e-12):
        super(DynamicTopologyModule, self).__init__()
        self.top_k = int(top_k)
        self.eps = eps
        self.stop_gradient = stop_gradient
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))
        self.register_buffer("alpha", torch.tensor(float(alpha), dtype=torch.float32))

    def forward(self, features, original_adj):
        n_nodes = features.shape[0]
        top_k = min(self.top_k, n_nodes - 1)

        features_norm = F.normalize(features, p=2, dim=1)
        semantic_similarity = torch.mm(features_norm, features_norm.t())

        similarity_without_self = semantic_similarity.clone()
        similarity_without_self.fill_diagonal_(-float("inf"))
        topk_values, topk_indices = torch.topk(similarity_without_self, k=top_k, dim=1)

        topology_mask = torch.zeros_like(semantic_similarity)
        topology_mask.scatter_(1, topk_indices, 1.0)

        if self.stop_gradient:
            topology_mask = topology_mask.detach()

        masked_similarity = semantic_similarity * topology_mask
        masked_similarity = masked_similarity.masked_fill(topology_mask == 0, -1e9)
        dynamic_adj = F.softmax(masked_similarity / self.temperature, dim=1)

        if original_adj.is_sparse:
            original_adj_dense = original_adj.to_dense()
        else:
            original_adj_dense = original_adj

        fused_adj = self.alpha * original_adj_dense + (1.0 - self.alpha) * dynamic_adj
        return fused_adj

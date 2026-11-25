"""Mesh-general local/global message passing without fixed spatial anchors."""
import torch
from torch import nn
from physgraph.models.gnn import mlp


class GeneralGraphNetwork(nn.Module):
    """Global means supplement local communication independently per graph.

    No coordinate envelope is assumed. Global means do not by themselves
    guarantee resolution generalization; this is an unqualified candidate.
    """
    def __init__(self, width=32, depth=3, *, outputs=1, global_exchange=True,
                 node_features=9, edge_features=8):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, depth, outputs)):
            raise ValueError('width, depth and outputs must be positive integers')
        if any(type(n) is not int or n < 1 for n in (node_features, edge_features)):
            raise ValueError('node_features and edge_features must be positive integers')
        if type(global_exchange) is not bool:
            raise ValueError('global_exchange must be boolean')
        self.outputs, self.global_exchange = outputs, global_exchange
        self.node_features, self.edge_features = node_features, edge_features
        self.encoder = mlp(node_features, width, width)
        self.messages = nn.ModuleList(mlp(2*width+edge_features, width, width) for _ in range(depth))
        self.updates = nn.ModuleList(mlp((3 if global_exchange else 2)*width, width, width) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.decoder = mlp(width+2, width, outputs)
        self.double().cpu()

    def forward(self, nodes, edges, edge_index, prescribed, values, graph_index=None):
        if nodes.dtype != torch.float64 or nodes.device.type != 'cpu':
            raise ValueError('CPU float64 inputs required')
        if nodes.ndim != 2 or nodes.shape[1] != self.node_features:
            raise ValueError('node feature schema does not match model')
        if edges.ndim != 2 or edges.shape[1] != self.edge_features:
            raise ValueError('edge feature schema does not match model')
        if graph_index is None:
            graph_index = torch.zeros(len(nodes), dtype=torch.long)
        if graph_index.shape != (len(nodes),) or torch.any(graph_index < 0):
            raise ValueError('invalid graph index')
        source, target = edge_index
        if torch.any(graph_index[source] != graph_index[target]):
            raise ValueError('edges cannot connect separate graphs')
        hidden = self.encoder(nodes)
        degree = torch.bincount(target, minlength=len(nodes)).clamp_min(1)[:, None]
        graph_count = int(graph_index.max())+1
        counts = torch.bincount(graph_index, minlength=graph_count).clamp_min(1)[:, None]
        for message, update, norm in zip(self.messages, self.updates, self.norms):
            local = message(torch.cat((hidden[source], hidden[target], edges), 1))
            aggregate = torch.zeros_like(hidden).index_add(0, target, local)/degree
            inputs = [hidden, aggregate]
            if self.global_exchange:
                pooled = torch.zeros((graph_count, hidden.shape[1]), dtype=hidden.dtype).index_add(0, graph_index, hidden)/counts
                inputs.append(pooled[graph_index])
            hidden = norm(hidden+update(torch.cat(inputs, 1)))
        prediction = self.decoder(torch.cat((hidden, nodes[:, :2]), 1))
        if self.outputs == 1:
            prediction = prediction.squeeze(1)
        if prescribed.shape != prediction.shape or values.shape != prediction.shape:
            raise ValueError('boundary mask/values must match output dimensions')
        return torch.where(prescribed, values, prediction)

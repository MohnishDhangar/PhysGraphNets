"""Learned map from weak graph moments to a boundary-conforming field."""
import torch
from torch import nn


class RitzOperator(nn.Module):
    """Predict a response matrix from projected stiffness and apply it to load.

    The identity term is a fixed strength scale in training-whitened coordinates.
    No current-instance linear system or iteration occurs in the forward pass.
    """

    def __init__(self, rank, width):
        super().__init__()
        self.rank = rank
        ij = torch.triu_indices(rank,rank)
        self.register_buffer('triangle',ij)
        self.network = nn.Sequential(nn.Linear(len(ij[0]),width),nn.SiLU(),
                                     nn.Linear(width,width),nn.SiLU(),
                                     nn.Linear(width,rank*rank))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.double()

    def response(self, stiffness):
        """Build the learned response for fixed stiffness moments."""
        diagonal = stiffness.diagonal(dim1=-2,dim2=-1)
        active = (diagonal > 1e-12*diagonal.amax(dim=-1,keepdim=True)).sum(dim=-1).clamp_min(1)
        strength = (diagonal.sum(dim=-1)/active).clamp_min(1e-8)
        i,j = self.triangle
        features = stiffness[:,i,j]/strength[:,None]
        correction = self.network(features).reshape(-1,self.rank,self.rank)
        correction = (correction+correction.transpose(1,2))*.5
        return strength,correction

    @staticmethod
    def apply_response(response, load):
        strength,correction = response
        scaled_load = load/strength[:,None]
        return scaled_load+torch.bmm(correction,scaled_load.unsqueeze(-1)).squeeze(-1)

    def forward(self, stiffness, load):
        return self.apply_response(self.response(stiffness),load)


def fit_whitening(stiffnesses, floor):
    """One fixed transform per training stratum, reused at inference."""
    matrix = torch.stack(stiffnesses).mean(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    return (eigenvectors*eigenvalues.clamp_min(eigenvalues[-1]*floor).rsqrt())@eigenvectors.T


def energy_increment(coefficients, stiffness, load, scale):
    """Return (2J(Bc+lift) - 2J(lift))/scale for each graph."""
    applied = torch.bmm(stiffness,coefficients.unsqueeze(-1)).squeeze(-1)
    return ((applied-2*load)*coefficients).sum(1)/scale

"""Synthetic graph generation for geometric memory experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch


@dataclass
class PathStarGraph:
    """A path-star graph: a hub node connected to ``degree`` arms, each a path
    of length ``path_length``.

    Node 0 is the hub.
    Arm ``i`` occupies nodes ``1 + i * path_length`` through
    ``i * path_length + path_length`` (0-indexed arms).
    """

    degree: int
    path_length: int
    nodes: List[int] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    arm_index: Dict[int, int] = field(default_factory=dict)  # node -> arm (-1 = hub)
    depth: Dict[int, int] = field(default_factory=dict)  # node -> depth from hub


def generate_path_star(degree: int, path_length: int) -> PathStarGraph:
    """Generate a path-star graph.

    The graph has ``1 + degree * path_length`` nodes total.

    Args:
        degree: Number of arms radiating from the hub.
        path_length: Number of nodes per arm (not counting the hub).

    Returns:
        Fully populated :class:`PathStarGraph`.
    """
    graph = PathStarGraph(degree=degree, path_length=path_length)

    n_nodes = 1 + degree * path_length
    graph.nodes = list(range(n_nodes))

    graph.arm_index[0] = -1
    graph.depth[0] = 0

    for arm in range(degree):
        arm_start = 1 + arm * path_length
        graph.edges.append((0, arm_start))
        graph.arm_index[arm_start] = arm
        graph.depth[arm_start] = 1

        for j in range(1, path_length):
            prev = arm_start + j - 1
            curr = arm_start + j
            graph.edges.append((prev, curr))
            graph.arm_index[curr] = arm
            graph.depth[curr] = j + 1

    return graph


def compute_adjacency_matrix(graph: PathStarGraph) -> torch.Tensor:
    """Compute the symmetric adjacency matrix for a PathStarGraph.

    Args:
        graph: A PathStarGraph.

    Returns:
        Float tensor of shape ``(n_nodes, n_nodes)``.
    """
    n = len(graph.nodes)
    A = torch.zeros(n, n)
    for u, v in graph.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    return A


def compute_laplacian_matrix(graph: PathStarGraph) -> torch.Tensor:
    """Compute the combinatorial graph Laplacian ``L = D - A``.

    Args:
        graph: A PathStarGraph.

    Returns:
        Float tensor of shape ``(n_nodes, n_nodes)``.
    """
    A = compute_adjacency_matrix(graph)
    D = torch.diag(A.sum(dim=1))
    return D - A


def compute_laplacian_eigenvectors(L: torch.Tensor, k: int) -> torch.Tensor:
    """Compute the ``k`` smallest eigenvectors of the Laplacian.

    Uses ``torch.linalg.eigh`` which returns real, orthonormal eigenvectors
    sorted by eigenvalue in ascending order.

    Args:
        L: Laplacian matrix of shape ``(n, n)``.
        k: Number of eigenvectors to return.

    Returns:
        Tensor of shape ``(n, k)`` whose columns are the ``k`` eigenvectors
        corresponding to the smallest eigenvalues.
    """
    _, eigenvectors = torch.linalg.eigh(L)
    return eigenvectors[:, :k]

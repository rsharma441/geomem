"""Synthetic graph generation for geometric memory experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


@dataclass
class Graph:
    """Minimal graph representation: a list of node IDs and undirected edges.

    All training, loss, and diagnostics functions accept any :class:`Graph`
    (or subclass), so custom graphs can be constructed directly::

        g = Graph.from_adjacency(A)          # from a tensor
        g = Graph(nodes=[0,1,2], edges=[(0,1),(1,2)])  # by hand

    Parametric subclasses (e.g. :class:`CycleGraph`, :class:`GridGraph`) add
    structured metadata but are otherwise interchangeable with :class:`Graph`.
    """

    nodes: List[int] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)

    @classmethod
    def from_adjacency(cls, A: torch.Tensor) -> "Graph":
        """Build a :class:`Graph` from an adjacency matrix.

        Any non-zero entry ``A[i, j]`` is treated as the edge ``(i, j)``.
        For symmetric matrices each undirected edge appears twice (both
        directions), which matches the convention used by
        :func:`build_edge_dataset`.

        Args:
            A: Square float or int tensor of shape ``(n, n)``.

        Returns:
            A plain :class:`Graph` (not a typed subclass).
        """
        n = A.shape[0]
        nodes = list(range(n))
        rows, cols = A.nonzero(as_tuple=True)
        edges = [(int(i), int(j)) for i, j in zip(rows.tolist(), cols.tolist())]
        return cls(nodes=nodes, edges=edges)


# ---------------------------------------------------------------------------
# PathStar
# ---------------------------------------------------------------------------


@dataclass
class PathStarGraph(Graph):
    """A path-star graph: a hub node connected to ``degree`` arms, each a path
    of length ``path_length``.

    Node 0 is the hub.
    Arm ``i`` occupies nodes ``1 + i * path_length`` through
    ``i * path_length + path_length`` (0-indexed arms).
    """

    degree: int = 0
    path_length: int = 0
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


# ---------------------------------------------------------------------------
# Cycle
# ---------------------------------------------------------------------------


@dataclass
class CycleGraph(Graph):
    """Nodes arranged in a ring.  Spectral structure matches the DFT basis."""

    n_nodes: int = 0


def generate_cycle(n: int) -> CycleGraph:
    """Generate a cycle graph on ``n`` nodes.

    Edges: ``0–1, 1–2, …, (n-2)–(n-1), (n-1)–0``.

    Args:
        n: Number of nodes (must be ≥ 3).

    Returns:
        Fully populated :class:`CycleGraph`.
    """
    if n < 3:
        raise ValueError(f"Cycle requires at least 3 nodes, got {n}.")
    graph = CycleGraph(n_nodes=n)
    graph.nodes = list(range(n))
    graph.edges = [(i, (i + 1) % n) for i in range(n)]
    return graph


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass
class GridGraph(Graph):
    """2-D lattice.  Node at position ``(r, c)`` has ID ``r * cols + c``."""

    rows: int = 0
    cols: int = 0


def generate_grid(rows: int, cols: int) -> GridGraph:
    """Generate a 2-D grid graph.

    Horizontal edges connect ``(r, c)`` to ``(r, c+1)``; vertical edges
    connect ``(r, c)`` to ``(r+1, c)``.

    Args:
        rows: Number of rows (must be ≥ 1).
        cols: Number of columns (must be ≥ 1).

    Returns:
        Fully populated :class:`GridGraph`.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"Grid requires rows >= 1 and cols >= 1, got ({rows}, {cols}).")
    graph = GridGraph(rows=rows, cols=cols)
    graph.nodes = list(range(rows * cols))
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    graph.edges = edges
    return graph


# ---------------------------------------------------------------------------
# Balanced tree
# ---------------------------------------------------------------------------


@dataclass
class BalancedTreeGraph(Graph):
    """Complete k-ary tree.

    ``branching``: children per non-leaf node.
    ``depth``: number of edges from root to leaf.
    """

    branching: int = 0
    depth: int = 0


def generate_balanced_tree(branching: int, depth: int) -> BalancedTreeGraph:
    """Generate a complete k-ary tree.

    The root is node 0.  BFS ordering: children of node ``u`` are
    ``branching * u + 1`` through ``branching * u + branching``.

    Args:
        branching: Number of children per non-leaf node (must be ≥ 2).
        depth: Number of levels below the root (must be ≥ 1).

    Returns:
        Fully populated :class:`BalancedTreeGraph`.
    """
    if branching < 2:
        raise ValueError(f"Branching factor must be >= 2, got {branching}.")
    if depth < 1:
        raise ValueError(f"Depth must be >= 1, got {depth}.")

    graph = BalancedTreeGraph(branching=branching, depth=depth)

    # Total nodes in a complete k-ary tree of given depth
    n_nodes = sum(branching ** lvl for lvl in range(depth + 1))
    graph.nodes = list(range(n_nodes))

    edges = []
    for u in range(n_nodes):
        for k in range(branching):
            child = branching * u + k + 1
            if child < n_nodes:
                edges.append((u, child))
    graph.edges = edges
    return graph


# ---------------------------------------------------------------------------
# Stochastic block model (SBM)
# ---------------------------------------------------------------------------


@dataclass
class SBMGraph(Graph):
    """Stochastic block model with equal-size communities.

    ``community_index``: maps each node to its community ID.
    """

    n_communities: int = 0
    community_size: int = 0
    p_intra: float = 0.0
    p_inter: float = 0.0
    seed: int = 0
    community_index: Dict[int, int] = field(default_factory=dict)


def generate_sbm(
    n_communities: int,
    community_size: int,
    p_intra: float,
    p_inter: float,
    seed: int = 0,
) -> SBMGraph:
    """Generate a stochastic block model graph.

    Each of the ``n_communities`` communities has ``community_size`` nodes.
    Within-community edges are added with probability ``p_intra``; between-
    community edges with probability ``p_inter``.

    Args:
        n_communities: Number of communities.
        community_size: Nodes per community.
        p_intra: Edge probability within a community.
        p_inter: Edge probability between communities.
        seed: RNG seed for reproducibility.

    Returns:
        Fully populated :class:`SBMGraph`.
    """
    rng = random.Random(seed)
    n_nodes = n_communities * community_size
    graph = SBMGraph(
        n_communities=n_communities,
        community_size=community_size,
        p_intra=p_intra,
        p_inter=p_inter,
        seed=seed,
    )
    graph.nodes = list(range(n_nodes))

    for node in range(n_nodes):
        graph.community_index[node] = node // community_size

    edges = []
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            same = graph.community_index[u] == graph.community_index[v]
            p = p_intra if same else p_inter
            if rng.random() < p:
                edges.append((u, v))
    graph.edges = edges
    return graph


# ---------------------------------------------------------------------------
# Random regular
# ---------------------------------------------------------------------------


@dataclass
class RandomRegularGraph(Graph):
    """A d-regular random graph (every node has exactly ``degree`` neighbours).

    Useful as a control baseline: uniform degree but no geometric structure.
    """

    n_nodes: int = 0
    degree: int = 0
    seed: int = 0


def generate_random_regular(n_nodes: int, degree: int, seed: int = 0) -> RandomRegularGraph:
    """Generate a random d-regular graph via random perfect-matching pairing.

    Uses the configuration model: build ``degree`` stubs per node, shuffle,
    and pair into edges.  Self-loops and multi-edges are discarded and re-drawn
    up to a fixed number of attempts.

    Args:
        n_nodes: Number of nodes.  Must be even when ``degree`` is odd.
        degree: Degree of every node (must satisfy ``n_nodes * degree`` even).
        seed: RNG seed.

    Returns:
        Fully populated :class:`RandomRegularGraph`.

    Raises:
        ValueError: If the parameters cannot form a valid regular graph or if
            the configuration model fails to converge after many attempts.
    """
    if (n_nodes * degree) % 2 != 0:
        raise ValueError(
            f"n_nodes * degree must be even to form a regular graph "
            f"(got {n_nodes} * {degree} = {n_nodes * degree})."
        )
    if degree >= n_nodes:
        raise ValueError(f"degree ({degree}) must be less than n_nodes ({n_nodes}).")

    rng = random.Random(seed)
    max_attempts = 100

    for _ in range(max_attempts):
        stubs = list(range(n_nodes)) * degree
        rng.shuffle(stubs)
        edge_set: set[Tuple[int, int]] = set()
        adj: Dict[int, set] = {i: set() for i in range(n_nodes)}
        valid = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or v in adj[u]:
                valid = False
                break
            edge_set.add((min(u, v), max(u, v)))
            adj[u].add(v)
            adj[v].add(u)
        if valid and all(len(adj[i]) == degree for i in range(n_nodes)):
            graph = RandomRegularGraph(n_nodes=n_nodes, degree=degree, seed=seed)
            graph.nodes = list(range(n_nodes))
            graph.edges = list(edge_set)
            return graph

    raise ValueError(
        f"Configuration model failed to produce a valid {degree}-regular graph "
        f"on {n_nodes} nodes after {max_attempts} attempts.  "
        f"Try different parameters or a different seed."
    )


# ---------------------------------------------------------------------------
# Shared matrix utilities  (accept any Graph)
# ---------------------------------------------------------------------------


def compute_adjacency_matrix(graph: Graph) -> torch.Tensor:
    """Compute the symmetric adjacency matrix for any :class:`Graph`.

    Args:
        graph: Any :class:`Graph` (or subclass).

    Returns:
        Float tensor of shape ``(n_nodes, n_nodes)``.
    """
    n = len(graph.nodes)
    A = torch.zeros(n, n)
    for u, v in graph.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    return A


def compute_laplacian_matrix(graph: Graph) -> torch.Tensor:
    """Compute the combinatorial graph Laplacian ``L = D - A``.

    Args:
        graph: Any :class:`Graph` (or subclass).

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

"""Dataset construction for path-star graph tasks."""

from __future__ import annotations

import random
from typing import Tuple

import torch
from torch import Tensor

from geomem.data.graphs import PathStarGraph


def build_edge_dataset(graph: PathStarGraph) -> dict[str, Tensor]:
    """Build a dataset of directed edge pairs ``(src, dst)``.

    Both directions of each undirected edge are included.

    The task is autoregressive next-token prediction: given ``src`` at
    position 0, predict ``dst`` at position 1.  Position-0 labels are
    masked with ``-100`` so the loss is only computed at position 1.

    Args:
        graph: A PathStarGraph.

    Returns:
        Dict with:
            ``input_ids``: LongTensor of shape ``(N, 2)`` — ``[src, dst]`` pairs.
            ``labels``: LongTensor of shape ``(N, 2)`` — ``[-100, dst]``.
    """
    pairs = []
    for u, v in graph.edges:
        pairs.append((u, v))
        pairs.append((v, u))

    input_ids = torch.tensor([[u, v] for u, v in pairs], dtype=torch.long)
    labels = torch.full((len(pairs), 2), -100, dtype=torch.long)
    labels[:, 1] = torch.tensor([v for _, v in pairs], dtype=torch.long)
    return {"input_ids": input_ids, "labels": labels}


def build_path_dataset(graph: PathStarGraph) -> dict[str, Tensor]:
    """Build a dataset of hub-to-leaf paths.

    Each example is a sequence of node IDs from the hub (node 0) to a leaf,
    giving sequences of length ``path_length + 1``.

    Labels follow next-token prediction; the hub position is masked with -100.

    Args:
        graph: A PathStarGraph.

    Returns:
        Dict with:
            ``input_ids``: LongTensor of shape ``(degree, path_length + 1)``.
            ``labels``: LongTensor of shape ``(degree, path_length + 1)``
              with ``-100`` at position 0 (hub).
    """
    paths = []
    for arm in range(graph.degree):
        arm_start = 1 + arm * graph.path_length
        path = [0] + list(range(arm_start, arm_start + graph.path_length))
        paths.append(path)

    input_ids = torch.tensor(paths, dtype=torch.long)
    labels = input_ids.clone()
    labels[:, 0] = -100  # hub position has no prior context
    return {"input_ids": input_ids, "labels": labels}


def split_leaves(
    graph: PathStarGraph,
    holdout_fraction: float,
    seed: int = 42,
) -> Tuple[PathStarGraph, PathStarGraph]:
    """Split a graph's arms into train and test sub-graphs.

    Node IDs are preserved from the original graph so that a model trained on
    the full graph can be evaluated on the sub-graphs without re-tokenizing.

    Args:
        graph: A PathStarGraph.
        holdout_fraction: Fraction of arms to hold out for testing.
        seed: Random seed for the split.

    Returns:
        ``(train_graph, test_graph)``: Two PathStarGraph instances with
        disjoint arm sets and the same node IDs as the original.
    """
    rng = random.Random(seed)
    arms = list(range(graph.degree))
    rng.shuffle(arms)
    n_holdout = max(1, int(len(arms) * holdout_fraction))
    test_arms = set(arms[:n_holdout])
    train_arms = set(arms[n_holdout:])

    def _subgraph(arm_set: set) -> PathStarGraph:
        sub = PathStarGraph(degree=len(arm_set), path_length=graph.path_length)
        sub.nodes = [0]
        sub.edges = []
        sub.arm_index = {0: -1}
        sub.depth = {0: 0}

        for arm in sorted(arm_set):
            arm_start = 1 + arm * graph.path_length
            sub.edges.append((0, arm_start))
            sub.nodes.append(arm_start)
            sub.arm_index[arm_start] = arm
            sub.depth[arm_start] = 1

            for j in range(1, graph.path_length):
                prev = arm_start + j - 1
                curr = arm_start + j
                sub.edges.append((prev, curr))
                sub.nodes.append(curr)
                sub.arm_index[curr] = arm
                sub.depth[curr] = j + 1

        return sub

    return _subgraph(train_arms), _subgraph(test_arms)

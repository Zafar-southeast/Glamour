from __future__ import annotations

import random
from collections.abc import Iterator

from .kg import AttributedKnowledgeGraph
from .textualize import textualize_entity, textualize_walk


def attributed_random_walk(
    graph: AttributedKnowledgeGraph,
    rng: random.Random,
    *,
    termination_probability: float = 0.05,
    max_steps: int = 128,
    start_node: str | None = None,
) -> list[tuple[str, str | None]]:
    if not 0.0 < termination_probability <= 1.0:
        raise ValueError("termination_probability must be in (0, 1]")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if not graph.entities:
        raise ValueError("Cannot walk an empty graph")
    if start_node is not None and start_node not in graph.entities:
        raise ValueError(f"Unknown walk start node: {start_node}")
    adjacency = graph.adjacency
    current = start_node or rng.choice(sorted(graph.entities))
    walk: list[tuple[str, str | None]] = [(current, None)]
    for _ in range(max_steps):
        outgoing = adjacency[current]
        if not outgoing or rng.random() < termination_probability:
            break
        relation, target = rng.choice(outgoing)
        walk.append((target, relation))
        current = target
    return walk


def generate_walk_corpus(
    graph: AttributedKnowledgeGraph,
    *,
    num_walks: int,
    termination_probability: float = 0.05,
    max_steps: int = 128,
    seed: int = 1203,
    require_edge: bool = True,
) -> Iterator[str]:
    """Generate N attributed RWs, selecting outgoing edges uniformly (1/degree)."""
    if num_walks <= 0:
        raise ValueError("num_walks must be positive")
    rng = random.Random(seed)
    # GLAMOR states that rule-based F(.) is executed once per entity.
    entity_texts = {
        node_id: textualize_entity(entity) for node_id, entity in graph.entities.items()
    }
    produced = 0
    attempts = 0
    maximum_attempts = max(num_walks * 20, 100)
    while produced < num_walks and attempts < maximum_attempts:
        attempts += 1
        walk = attributed_random_walk(
            graph,
            rng,
            termination_probability=termination_probability,
            max_steps=max_steps,
        )
        if require_edge and len(walk) < 2:
            continue
        yield textualize_walk(graph, walk, entity_texts)
        produced += 1
    if produced != num_walks:
        raise RuntimeError(
            f"Generated only {produced}/{num_walks} non-trivial walks; "
            "graph may have too many sinks"
        )

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from citation_models.common.ranking import stable_top_k_indices
from citation_models.common.records import PaperRecord

from .kg import AttributedKnowledgeGraph, entity_id


def embedding_labels(graph: AttributedKnowledgeGraph) -> tuple[list[str], list[str]]:
    ids = sorted(graph.entities)
    labels = [graph.entities[node_id].name or node_id for node_id in ids]
    return ids, labels


def _query_labels(paper: PaperRecord) -> list[str]:
    labels = [paper.title or paper.id]
    labels.extend(author.name for author in paper.authors)
    if paper.venue:
        labels.append(paper.venue.name)
    labels.extend(x.name for x in paper.fields)
    labels.extend(x.name for x in paper.concepts)
    labels.extend(paper.keywords)
    # One vector per distinct query entity/attribute; prevent a keyword that is
    # already a concept from silently receiving double weight.
    unique: list[str] = []
    seen: set[str] = set()
    for label in labels:
        key = " ".join(label.casefold().split())
        if key and key not in seen:
            seen.add(key)
            unique.append(label)
    return unique


def rank_glamor_queries(
    encoder,
    graph: AttributedKnowledgeGraph,
    node_embeddings: np.ndarray,
    node_ids: Sequence[str],
    query_records: Sequence[PaperRecord],
    candidate_paper_ids: Sequence[str],
    *,
    embedding_batch_size: int = 64,
    max_length: int = 512,
    query_batch_size: int = 32,
    top_k: int | None = None,
) -> dict[str, list[str]]:
    """Sum dot products from query paper/author/venue/field/concept to candidates."""
    if embedding_batch_size <= 0 or max_length <= 0 or query_batch_size <= 0:
        raise ValueError("Embedding/query batch sizes and max length must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    index = {node_id: i for i, node_id in enumerate(node_ids)}
    if len(index) != len(node_ids):
        raise ValueError("node_ids contains duplicates")
    if node_embeddings.ndim != 2 or node_embeddings.shape[0] != len(node_ids):
        raise ValueError("GLAMOR node embeddings must be a 2D matrix aligned with node_ids")
    if not np.isfinite(node_embeddings).all():
        raise ValueError("GLAMOR node embeddings contain NaN or infinity")
    candidate_ids = [
        paper_id
        for paper_id in candidate_paper_ids
        if entity_id("paper", paper_id) in index
        and graph.entities.get(entity_id("paper", paper_id), None) is not None
        and graph.entities[entity_id("paper", paper_id)].kind == "paper"
    ]
    if not candidate_ids:
        raise ValueError("No candidate papers are present in the trained GLAMOR graph")
    candidate_vectors = np.stack(
        [node_embeddings[index[entity_id("paper", x)]] for x in candidate_ids]
    )
    requested_depth = len(candidate_ids) if top_k is None else min(top_k, len(candidate_ids))
    rankings: dict[str, list[str]] = {}
    for start in range(0, len(query_records), query_batch_size):
        papers = query_records[start : start + query_batch_size]
        label_groups = [_query_labels(paper) for paper in papers]
        flat_labels = [label for labels in label_groups for label in labels]
        query_vectors = encoder.encode(
            flat_labels,
            batch_size=embedding_batch_size,
            max_length=max_length,
        )
        if (
            query_vectors.ndim != 2
            or query_vectors.shape[1] != candidate_vectors.shape[1]
            or not np.isfinite(query_vectors).all()
        ):
            raise ValueError("Query embeddings must be finite and match candidate dimensions")
        # Sum of the paper and auxiliary-entity dot products specified in Sec. 2.3.
        offsets = np.cumsum([0, *(len(labels) for labels in label_groups)])
        query_sums = np.stack(
            [query_vectors[offsets[i] : offsets[i + 1]].sum(axis=0) for i in range(len(papers))]
        )
        scores = query_sums @ candidate_vectors.T
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite GLAMOR ranking scores")
        for paper, paper_scores in zip(papers, scores):
            order = stable_top_k_indices(paper_scores, requested_depth)
            rankings[paper.id] = [candidate_ids[i] for i in order]
    return rankings

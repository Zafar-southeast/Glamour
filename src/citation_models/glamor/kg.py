from __future__ import annotations

import base64
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from citation_models.common.records import PaperRecord


def entity_id(kind: str, raw_id: str) -> str:
    return f"{kind}::{raw_id}"


def text_entity_id(kind: str, text: str) -> str:
    """Create a bounded, deterministic ID for long extracted facet text."""
    normalized = " ".join(text.casefold().split())
    return entity_id(kind, hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24])


@dataclass(frozen=True)
class Entity:
    id: str
    kind: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, order=True)
class Edge:
    source: str
    relation: str
    target: str


@dataclass
class AttributedKnowledgeGraph:
    entities: dict[str, Entity]
    edges: list[Edge]

    def __post_init__(self) -> None:
        unknown = {
            endpoint
            for edge in self.edges
            for endpoint in (edge.source, edge.target)
            if endpoint not in self.entities
        }
        if unknown:
            raise ValueError(f"Edges reference unknown entities: {sorted(unknown)[:20]}")
        self.edges = sorted(set(self.edges))

    @cached_property
    def adjacency(self) -> dict[str, list[tuple[str, str]]]:
        result = {node_id: [] for node_id in self.entities}
        for edge in self.edges:
            result[edge.source].append((edge.relation, edge.target))
        for values in result.values():
            values.sort()
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entities": [asdict(self.entities[x]) for x in sorted(self.entities)],
            "edges": [asdict(x) for x in self.edges],
        }
        with path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> AttributedKnowledgeGraph:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        entities = {x["id"]: Entity(**x) for x in payload["entities"]}
        return cls(entities=entities, edges=[Edge(**x) for x in payload["edges"]])


def build_glamor_kg(records: Iterable[PaperRecord]) -> AttributedKnowledgeGraph:
    """Build the attributed scholarly KG shown in GLAMOR Figure 1."""
    records = list(records)
    known_papers = {record.id for record in records}
    author_paper_counts = Counter(
        author.id
        for paper in records
        for author in {item.id: item for item in paper.authors}.values()
    )
    field_paper_counts = Counter(
        field.id
        for paper in records
        for field in {item.id: item for item in paper.fields}.values()
    )
    concept_paper_counts = Counter(
        concept.id
        for paper in records
        for concept in {item.id: item for item in paper.concepts}.values()
    )
    author_citation_counts: Counter[str] = Counter()
    authors_with_citation_counts: set[str] = set()
    for paper in records:
        if paper.citation_count is None:
            continue
        for author_id in {author.id for author in paper.authors}:
            author_citation_counts[author_id] += paper.citation_count
            authors_with_citation_counts.add(author_id)
    entities: dict[str, Entity] = {}
    edges: list[Edge] = []

    def add(entity: Entity) -> None:
        previous = entities.get(entity.id)
        if previous and previous.kind != entity.kind:
            raise ValueError(f"Entity id collision: {entity.id}")
        if previous:
            merged_attributes = dict(previous.attributes)
            for key, value in entity.attributes.items():
                if value not in (None, "", []) and merged_attributes.get(key) in (None, "", []):
                    merged_attributes[key] = value
            entities[entity.id] = Entity(
                entity.id,
                entity.kind,
                previous.name or entity.name,
                merged_attributes,
            )
            return
        entities[entity.id] = entity

    for paper in records:
        pid = entity_id("paper", paper.id)
        add(
            Entity(
                id=pid,
                kind="paper",
                name=paper.title or paper.id,
                attributes={
                    "pid": paper.id,
                    "title": paper.title,
                    "abstract": paper.abstract,
                    "year": paper.year,
                    "citation_count": paper.citation_count,
                    "keywords": paper.keywords,
                },
            )
        )
        paper_author_ids: list[str] = []
        for author in paper.authors:
            aid = entity_id("author", author.id)
            if aid not in paper_author_ids:
                paper_author_ids.append(aid)
            add(
                Entity(
                    id=aid,
                    kind="author",
                    name=author.name,
                    attributes={
                        "aid": author.id,
                        "affiliation": author.affiliation,
                        "paper_count": author_paper_counts[author.id],
                        "citation_count": (
                            author_citation_counts[author.id]
                            if author.id in authors_with_citation_counts
                            else None
                        ),
                    },
                )
            )
            edges.append(Edge(aid, "writes", pid))
            edges.append(Edge(pid, "is written by", aid))
            if author.affiliation:
                institute_id = entity_id("institute", author.affiliation.casefold())
                add(
                    Entity(
                        institute_id,
                        "institute",
                        author.affiliation,
                        {"institute_name": author.affiliation},
                    )
                )
                edges.append(Edge(aid, "works in", institute_id))
        for index, source in enumerate(paper_author_ids):
            for target in paper_author_ids[index + 1 :]:
                edges.append(Edge(source, "coauthors with", target))
                edges.append(Edge(target, "coauthors with", source))
        if paper.venue:
            vid = entity_id("venue", paper.venue.id)
            add(Entity(vid, "venue", paper.venue.name, {"vid": paper.venue.id}))
            edges.append(Edge(pid, "published in", vid))
        for field_entity in paper.fields:
            fid = entity_id("field", field_entity.id)
            add(
                Entity(
                    fid,
                    "field",
                    field_entity.name,
                    {
                        "field_name": field_entity.name,
                        "paper_count": field_paper_counts[field_entity.id],
                    },
                )
            )
            edges.append(Edge(pid, "has field of study", fid))
            for aid in paper_author_ids:
                edges.append(Edge(aid, "has field of study", fid))
        for concept in paper.concepts:
            cid = entity_id("concept", concept.id)
            add(
                Entity(
                    cid,
                    "concept",
                    concept.name,
                    {
                        "name": concept.name,
                        "paper_count": concept_paper_counts[concept.id],
                    },
                )
            )
            edges.append(Edge(pid, "contains concept", cid))
        for keyword in paper.keywords:
            kid = entity_id("concept", keyword.casefold())
            add(Entity(kid, "concept", keyword, {"name": keyword, "source": "keyword"}))
            edges.append(Edge(pid, "contains concept", kid))
        facet_schema = {
            "objective": ("objective", "has objective", True),
            "objectives": ("objective", "has objective", True),
            "method": ("method", "has methodology", True),
            "methods": ("method", "has methodology", True),
            "methodology": ("method", "has methodology", True),
            "result": ("result", "has experimental result", True),
            "results": ("result", "has experimental result", True),
            "experimental results": ("result", "has experimental result", True),
            "task": ("task", "addresses task", False),
            "tasks": ("task", "addresses task", False),
            "dataset": ("dataset", "uses dataset", False),
            "datasets": ("dataset", "uses dataset", False),
            "metric": ("metric", "uses metric", False),
            "metrics": ("metric", "uses metric", False),
        }
        for facet, values in paper.facets.items():
            normalized_facet = facet.casefold()
            kind, relation, via_section = facet_schema.get(
                normalized_facet,
                (normalized_facet.replace(" ", "_"), f"has {normalized_facet}", False),
            )
            source = pid
            if via_section:
                section_id = entity_id("section", f"{paper.id}:{kind}")
                add(
                    Entity(
                        section_id,
                        "section",
                        f"{paper.title} - {kind} section",
                        {"paper_id": paper.id, "section_type": kind},
                    )
                )
                edges.append(Edge(pid, "has section", section_id))
                source = section_id
            for value in values:
                fid = text_entity_id(kind, value)
                add(Entity(fid, kind, value, {"text": value}))
                edges.append(Edge(source, relation, fid))
        for cited in paper.references:
            if cited in known_papers and cited != paper.id:
                edges.append(Edge(pid, "cites", entity_id("paper", cited)))

    return AttributedKnowledgeGraph(entities=entities, edges=edges)


def export_rdf(
    graph: AttributedKnowledgeGraph,
    path: str | Path,
    fmt: str = "turtle",
    base_uri: str = "https://example.org/glamor/",
) -> None:
    """Serialize the KG with RDFLib, matching GLAMOR's RDF generation stage."""
    from rdflib import RDF, Graph, Literal, Namespace, URIRef

    if not base_uri.endswith(("/", "#")):
        raise ValueError("base_uri must end with '/' or '#'")
    base = Namespace(base_uri)
    rdf_graph = Graph()
    rdf_graph.bind("glamor", base)

    def entity_uri(value: str):
        # URL-safe base64 is injective and also a legal Turtle prefixed-name
        # suffix. Percent-encoded spaces in prefixed names trigger invalid
        # Turtle in RDFLib for sufficiently large grouped serializations.
        token = base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")
        return URIRef(base + "entity_" + token)

    vocabulary_sources: dict[str, str] = {}

    def vocabulary_uri(value: str):
        local = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip()).strip("_").casefold()
        if not local:
            local = "term_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
        previous = vocabulary_sources.setdefault(local, value)
        if previous != value:
            raise ValueError(
                f"RDF vocabulary collision between {previous!r} and {value!r}: {local}"
            )
        return URIRef(base + local)

    for entity in (graph.entities[node_id] for node_id in sorted(graph.entities)):
        subject = entity_uri(entity.id)
        rdf_graph.add((subject, RDF.type, vocabulary_uri(entity.kind)))
        rdf_graph.add((subject, vocabulary_uri("name"), Literal(entity.name)))
        for key, value in entity.attributes.items():
            if value in (None, "", []):
                continue
            values = value if isinstance(value, list) else [value]
            for item in values:
                rdf_graph.add((subject, vocabulary_uri(key), Literal(item)))
    for edge in graph.edges:
        rdf_graph.add(
            (
                entity_uri(edge.source),
                vocabulary_uri(edge.relation),
                entity_uri(edge.target),
            )
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    rdf_graph.serialize(destination=str(temporary), format=fmt)
    temporary.replace(destination)

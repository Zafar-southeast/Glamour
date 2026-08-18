from __future__ import annotations

from collections.abc import Mapping

from .kg import AttributedKnowledgeGraph, Entity


def textualize_entity(entity: Entity) -> str:
    """Rule-based F(.) textualization from GLAMOR Section 2.2.2."""
    attrs = entity.attributes
    if entity.kind == "paper":
        parts = [f"A paper {attrs.get('pid', entity.id)} titled {entity.name}"]
        if attrs.get("year"):
            parts.append(f"published in year {attrs['year']}")
        if attrs.get("citation_count") is not None:
            parts.append(f"with citation count {attrs['citation_count']}")
        if attrs.get("keywords"):
            parts.append("with keywords " + ", ".join(attrs["keywords"]))
        return " ".join(parts)
    if entity.kind == "author":
        text = f"An author {attrs.get('aid', entity.id)} named {entity.name}"
        if attrs.get("affiliation"):
            text += f" affiliated with {attrs['affiliation']}"
        if attrs.get("paper_count") is not None:
            text += f" with paper count {attrs['paper_count']}"
        if attrs.get("citation_count") is not None:
            text += f" and citation count {attrs['citation_count']}"
        return text
    if entity.kind == "venue":
        return f"A venue {attrs.get('vid', entity.id)} named {entity.name}"
    article = "An" if entity.kind[:1].casefold() in "aeiou" else "A"
    text = f"{article} {entity.kind.replace('_', ' ')} {entity.id} named {entity.name}"
    duplicate_name_keys = {"name", "text", f"{entity.kind}_name"}
    for key in sorted(attrs):
        value = attrs[key]
        if key in duplicate_name_keys or value in (None, "", []):
            continue
        rendered = ", ".join(str(item) for item in value) if isinstance(value, list) else value
        text += f" with {key.replace('_', ' ')} {rendered}"
    return text


def textualize_edge(relation: str) -> str:
    # GLAMOR limits edges to already-textual simple relation labels.
    return relation


def textualize_walk(
    graph: AttributedKnowledgeGraph,
    walk: list[tuple[str, str | None]],
    entity_texts: Mapping[str, str] | None = None,
) -> str:
    if not walk:
        raise ValueError("Cannot textualize an empty walk")
    entity_texts = entity_texts or {
        node_id: textualize_entity(entity) for node_id, entity in graph.entities.items()
    }
    pieces = [entity_texts[walk[0][0]]]
    for node_id, incoming_relation in walk[1:]:
        if incoming_relation is None:
            raise ValueError("Every non-start node must have an incoming relation")
        pieces.append(textualize_edge(incoming_relation))
        pieces.append(entity_texts[node_id])
    return ". ".join(pieces) + "."

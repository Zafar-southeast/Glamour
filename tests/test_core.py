from __future__ import annotations

from citation_models import __version__
from citation_models.common.records import NamedEntity, PaperRecord
from citation_models.glamor.kg import build_glamor_kg
from citation_models.glamor.walks import generate_walk_corpus


def test_version_graph_and_walk_core() -> None:
    records = [
        PaperRecord(id="P1", title="Graph models", authors=[NamedEntity("A1", "Ada")]),
        PaperRecord(
            id="P2",
            title="Language models",
            authors=[NamedEntity("A2", "Ben")],
            references=["P1"],
            keywords=["language"],
        ),
    ]
    graph = build_glamor_kg(records)
    walks = list(
        generate_walk_corpus(
            graph,
            num_walks=4,
            termination_probability=0.2,
            max_steps=8,
            seed=1203,
        )
    )

    assert __version__ == "1.3.0"
    assert graph.entities
    assert graph.edges
    assert len(walks) == 4

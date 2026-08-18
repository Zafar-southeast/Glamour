from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from citation_models.common.config import load_config
from citation_models.common.io import load_id_list, load_papers, save_id_list
from citation_models.common.manifest import write_run_manifest
from citation_models.common.metrics import evaluate_rankings
from citation_models.common.ranking import required_ranking_depth
from citation_models.common.split import evaluable_truth, random_paper_split
from citation_models.common.validation import validate_records, validate_split


def _records_and_split(config: dict[str, Any]):
    records = load_papers(config["dataset"]["path"], config["dataset"].get("format", "auto"))
    report = validate_records(records)
    report.raise_for_errors()
    split = random_paper_split(
        records,
        train_ratio=float(config["dataset"].get("train_ratio", 0.8)),
        seed=int(config.get("seed", 1203)),
    )
    validate_split(split.train, split.test, {record.id for record in records})
    return records, split, report


def _records_and_saved_split(config: dict[str, Any], output: Path):
    records = load_papers(config["dataset"]["path"], config["dataset"].get("format", "auto"))
    report = validate_records(records)
    report.raise_for_errors()
    train = tuple(load_id_list(output / "train_ids.txt"))
    test = tuple(load_id_list(output / "test_ids.txt"))
    validate_split(train, test, {record.id for record in records})
    from citation_models.common.split import PaperSplit

    return records, PaperSplit(train, test), report


def command_validate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _, split, report = _records_and_split(config)
    payload = {
        "ok": report.ok,
        "errors": report.errors,
        "warnings": report.warnings,
        "statistics": report.statistics,
        "train_papers": len(split.train),
        "test_papers": len(split.test),
    }
    print(json.dumps(payload, indent=2))


def _evaluation_payload(rankings, test_records, train_ids, evaluation):
    missing_rankings = {record.id for record in test_records} - set(rankings)
    if missing_rankings:
        raise ValueError(
            f"Rankings are missing {len(missing_rankings)} held-out queries: "
            f"{sorted(missing_rankings)[:10]}"
        )
    candidates = set(train_ids)
    truth = {record.id: evaluable_truth(record, candidates) for record in test_records}
    metrics = evaluate_rankings(
        rankings,
        truth,
        recall_ks=tuple(evaluation.get("recall_ks", [20, 40, 60, 80, 100])),
        map_k=int(evaluation.get("map_k", 10)),
        ndcg_k=int(evaluation.get("ndcg_k", 100)),
    )
    cold_ids = {record.id for record in test_records if record.cold_start and truth[record.id]}
    cold_metrics = None
    if cold_ids:
        cold_metrics = evaluate_rankings(
            {x: rankings[x] for x in cold_ids},
            {x: truth[x] for x in cold_ids},
            recall_ks=(20,),
            map_k=int(evaluation.get("map_k", 10)),
            ndcg_k=int(evaluation.get("ndcg_k", 100)),
        )
    evaluable = sum(bool(values) for values in truth.values())
    return {
        "protocol": {
            "held_out_queries": len(test_records),
            "evaluable_queries": evaluable,
            "skipped_without_relevant_training_citations": len(test_records) - evaluable,
            "candidate_papers": len(candidates),
            "map_k": int(evaluation.get("map_k", 10)),
            "ndcg_k": int(evaluation.get("ndcg_k", 100)),
            "recall_ks": list(evaluation.get("recall_ks", [20, 40, 60, 80, 100])),
            "materialized_ranking_depth": required_ranking_depth(
                len(candidates),
                recall_ks=evaluation.get("recall_ks", [20, 40, 60, 80, 100]),
                map_k=int(evaluation.get("map_k", 10)),
                ndcg_k=int(evaluation.get("ndcg_k", 100)),
            ),
            "cold_start_definition": "held-out paper with no author metadata",
        },
        "overall": metrics,
        "cold_start_missing_author": cold_metrics,
    }


def _walk_validation_indices(num_walks: int, validation_ratio: float, seed: int) -> set[int]:
    """Reproduce WalkLM's sklearn train_test_split validation indices."""
    if num_walks < 2:
        raise ValueError("GLAMOR requires at least two walks for train/validation corpora")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("walk validation_ratio must be in (0, 1)")
    validation_count = max(
        1,
        min(num_walks - 1, math.ceil(num_walks * validation_ratio)),
    )
    return set(np.random.RandomState(seed).permutation(num_walks)[:validation_count].tolist())


def command_prepare_glamor(args: argparse.Namespace) -> None:
    from citation_models.glamor.kg import build_glamor_kg, export_rdf
    from citation_models.glamor.walks import generate_walk_corpus

    config = load_config(args.config)
    records, split, _ = _records_and_split(config)
    by_id = {record.id: record for record in records}
    train_records = [by_id[x] for x in split.train]
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    save_id_list(split.train, output / "train_ids.txt")
    save_id_list(split.test, output / "test_ids.txt")
    write_run_manifest(
        output / "run_manifest.json",
        model="GLAMOR",
        dataset_path=config["dataset"]["path"],
        config=config,
        train_ids=split.train,
        test_ids=split.test,
    )
    graph = build_glamor_kg(train_records)
    graph.save(output / "kg.json")
    export_rdf(
        graph,
        output / "kg.ttl",
        base_uri=config.get("knowledge_graph", {}).get(
            "base_uri", "https://example.org/glamor/"
        ),
    )
    (output / "kg_report.json").write_text(
        json.dumps(
            {
                "entities": len(graph.entities),
                "edges": len(graph.edges),
                "entity_kinds": dict(Counter(entity.kind for entity in graph.entities.values())),
                "relations": dict(Counter(edge.relation for edge in graph.edges)),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    walk_config = config["walks"]
    num_walks = int(walk_config["num_walks"])
    validation_ratio = float(walk_config.get("validation_ratio", 0.15))
    # Match sklearn.model_selection.train_test_split(..., random_state=42),
    # which is used by the official WalkLM code cited by GLAMOR.
    split_seed = int(walk_config.get("corpus_split_seed", 42))
    validation_indices = _walk_validation_indices(num_walks, validation_ratio, split_seed)
    validation_count = len(validation_indices)
    with (output / "walks_train.txt").open("w", encoding="utf-8") as train_stream, (
        output / "walks_validation.txt"
    ).open("w", encoding="utf-8") as validation_stream:
        for index, text in enumerate(
            generate_walk_corpus(
                graph,
                num_walks=num_walks,
                termination_probability=float(walk_config.get("termination_probability", 0.05)),
                max_steps=int(walk_config.get("max_steps", 128)),
                seed=int(config.get("seed", 1203)),
            )
        ):
            target = validation_stream if index in validation_indices else train_stream
            target.write(text + "\n")
    (output / "walk_report.json").write_text(
        json.dumps(
            {
                "total": num_walks,
                "train": num_walks - validation_count,
                "validation": validation_count,
                "termination_probability": float(
                    walk_config.get("termination_probability", 0.05)
                ),
                "max_steps": int(walk_config.get("max_steps", 128)),
                "walk_seed": int(config.get("seed", 1203)),
                "corpus_split_seed": int(walk_config.get("corpus_split_seed", 42)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def command_train_glamor(args: argparse.Namespace) -> None:
    from citation_models.glamor.kg import AttributedKnowledgeGraph
    from citation_models.glamor.language_model import (
        GraphLanguageModelEncoder,
        fine_tune_graph_language_model,
    )
    from citation_models.glamor.recommend import embedding_labels

    config = load_config(args.config)
    output = Path(config["output_dir"])
    settings = config["language_model"]
    training_metrics = fine_tune_graph_language_model(
        output / "walks_train.txt",
        output / "walks_validation.txt",
        output / "language_model",
        model_name=settings.get("model_name", "distilroberta-base"),
        mlm_probability=float(settings.get("mlm_probability", 0.15)),
        batch_size=int(settings.get("batch_size", 16)),
        epochs=int(settings.get("epochs", 6)),
        learning_rate=float(settings.get("learning_rate", 5e-4)),
        weight_decay=float(settings.get("weight_decay", 0.01)),
        gradient_accumulation_steps=int(settings.get("gradient_accumulation_steps", 20)),
        max_length=int(settings.get("max_length", 512)),
        fp16=settings.get("fp16"),
        dataloader_num_workers=int(settings.get("dataloader_num_workers", 8)),
        gradient_checkpointing=bool(settings.get("gradient_checkpointing", False)),
        resume_from_checkpoint=settings.get("resume_from_checkpoint", False),
        seed=int(settings.get("seed", 42)),
    )
    (output / "language_model_metrics.json").write_text(
        json.dumps(training_metrics, indent=2), encoding="utf-8"
    )
    graph = AttributedKnowledgeGraph.load(output / "kg.json")
    node_ids, labels = embedding_labels(graph)
    encoder = GraphLanguageModelEncoder(str(output / "language_model"), device=args.device)
    embedding_shape = encoder.encode_to_npy(
        labels,
        output / "node_embeddings.npy",
        batch_size=int(settings.get("embedding_batch_size", 64)),
        max_length=int(settings.get("max_length", 512)),
    )
    (output / "node_ids.json").write_text(json.dumps(node_ids, indent=2), encoding="utf-8")
    embeddings = np.load(output / "node_embeddings.npy", mmap_mode="r")
    finite = all(
        np.isfinite(embeddings[start : start + 16384]).all()
        for start in range(0, embeddings.shape[0], 16384)
    )
    (output / "embedding_report.json").write_text(
        json.dumps(
            {
                "rows": int(embedding_shape[0]),
                "dimensions": int(embedding_shape[1]),
                "storage_mib": embeddings.nbytes / (1024**2),
                "written_incrementally": True,
                "finite": bool(finite),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def command_validate_glamor_rdf(args: argparse.Namespace) -> None:
    from citation_models.glamor.enrichment import validate_rdf_shacl

    config = load_config(args.config)
    output = Path(config["output_dir"])
    shapes = config.get("knowledge_graph", {}).get(
        "shapes_path", "schemas/glamor_shapes.ttl"
    )
    validate_rdf_shacl(output / "kg.ttl", shapes)
    payload = {
        "ok": True,
        "rdf": str(output / "kg.ttl"),
        "shapes": str(shapes),
        "validator": "pyshacl",
    }
    (output / "rdf_validation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


def command_evaluate_glamor(args: argparse.Namespace) -> None:
    from citation_models.glamor.kg import AttributedKnowledgeGraph
    from citation_models.glamor.language_model import GraphLanguageModelEncoder
    from citation_models.glamor.recommend import rank_glamor_queries

    config = load_config(args.config)
    output = Path(config["output_dir"])
    records, split, _ = _records_and_saved_split(config, output)
    by_id = {record.id: record for record in records}
    test_records = [by_id[x] for x in split.test]
    graph = AttributedKnowledgeGraph.load(output / "kg.json")
    embeddings = np.load(output / "node_embeddings.npy", mmap_mode="r")
    node_ids = json.loads((output / "node_ids.json").read_text(encoding="utf-8"))
    if embeddings.shape[0] != len(node_ids):
        raise ValueError("GLAMOR node embedding rows do not match node_ids.json")
    encoder = GraphLanguageModelEncoder(str(output / "language_model"), device=args.device)
    settings = config["language_model"]
    evaluation = config["evaluation"]
    ranking_depth = required_ranking_depth(
        len(split.train),
        recall_ks=evaluation.get("recall_ks", [20, 40, 60, 80, 100]),
        map_k=int(evaluation.get("map_k", 10)),
        ndcg_k=int(evaluation.get("ndcg_k", 100)),
    )
    rankings = rank_glamor_queries(
        encoder,
        graph,
        embeddings,
        node_ids,
        test_records,
        split.train,
        embedding_batch_size=int(settings.get("embedding_batch_size", 64)),
        max_length=int(settings.get("max_length", 512)),
        query_batch_size=int(evaluation.get("query_batch_size", 32)),
        top_k=ranking_depth,
    )
    payload = _evaluation_payload(rankings, test_records, split.train, evaluation)
    payload["protocol"]["scoring"] = "sum of query-entity/candidate-paper dot products"
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def command_compare_reported(args: argparse.Namespace) -> None:
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    observed = json.loads(Path(args.observed).read_text(encoding="utf-8"))
    observed_metrics = observed.get("overall", observed)
    rows = []
    for key, reported in reference["metrics"].items():
        observed_key = reference.get("metric_mapping", {}).get(key, key)
        value = observed_metrics.get(observed_key)
        rows.append(
            {
                "metric": key,
                "reported": reported,
                "observed": value,
                "absolute_difference": None if value is None else abs(value - reported),
            }
        )
    print(
        json.dumps(
            {
                "paper": reference["paper"],
                "comparison": rows,
                "unresolved_cutoffs": reference.get("unresolved_cutoffs", []),
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glamor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def configured(name, function, *, device=True):
        command = subparsers.add_parser(name)
        command.add_argument("--config", required=True)
        if device:
            command.add_argument("--device")
        command.set_defaults(function=function)
        return command

    configured("validate-data", command_validate, device=False)
    configured("prepare", command_prepare_glamor)
    configured("validate-rdf", command_validate_glamor_rdf, device=False)
    configured("train", command_train_glamor)
    configured("evaluate", command_evaluate_glamor)
    compare = subparsers.add_parser("compare-reported")
    compare.add_argument("--reference", required=True)
    compare.add_argument("--observed", required=True)
    compare.set_defaults(function=command_compare_reported)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()

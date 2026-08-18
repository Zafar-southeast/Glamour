#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from citation_models.common.io import load_papers, save_papers
from citation_models.common.records import NamedEntity
from citation_models.glamor.enrichment import (
    classify_cso_topics,
    extract_pdf_facets,
    stanford_openie,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich canonical paper JSONL with GLAMOR discourse facets and CSO topics"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--pdf-dir",
        help="Optional directory of full texts named <paper-id>.pdf for PyMuPDF facet extraction",
    )
    parser.add_argument("--cso", action="store_true", help="Run the installed CSO Classifier")
    parser.add_argument(
        "--openie-endpoint",
        help="Optional Stanford CoreNLP endpoint used to reduce facet sections to triples",
    )
    args = parser.parse_args()

    records = load_papers(args.input, "auto")
    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else None
    for paper in records:
        if pdf_dir:
            pdf_path = pdf_dir / f"{paper.id}.pdf"
            if pdf_path.exists():
                extracted = extract_pdf_facets(pdf_path)
                for key, values in extracted.items():
                    if args.openie_endpoint:
                        sections = values
                        triples = [
                            triple
                            for section in values
                            for triple in stanford_openie(section, args.openie_endpoint)
                        ]
                        compact = [
                            " ".join(
                                str(triple.get(part, "")).strip()
                                for part in ("subject", "relation", "object")
                            ).strip()
                            for triple in triples
                        ]
                        values = [value for value in compact if value] or sections
                    paper.facets.setdefault(key, []).extend(values)
        if args.cso:
            known = {concept.name.casefold() for concept in paper.concepts}
            for topic in classify_cso_topics(paper.title, paper.abstract):
                if topic.casefold() not in known:
                    paper.concepts.append(
                        NamedEntity(id=f"cso:{topic.casefold()}", name=topic)
                    )
                    known.add(topic.casefold())
    save_papers(records, args.output)


if __name__ == "__main__":
    main()

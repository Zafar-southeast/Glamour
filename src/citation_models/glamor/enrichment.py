from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SECTION_ALIASES = {
    "objective": ("objective", "aim", "motivation", "introduction"),
    "method": ("method", "methodology", "approach", "model"),
    "result": ("result", "experiment", "evaluation", "finding"),
}


def extract_pdf_facets(pdf_path: str | Path) -> dict[str, list[str]]:
    """Extract objective/method/result discourse facets with PyMuPDF.

    The paper names PyMuPDF but not the facet boundary algorithm; this routine
    uses section headings and returns full section text for downstream IE.
    """
    import fitz

    with fitz.open(pdf_path) as document:
        lines = [
            line.strip()
            for page in document
            for line in page.get_text().splitlines()
            if line.strip()
        ]
    facets: dict[str, list[str]] = {"objective": [], "method": [], "result": []}
    current: str | None = None
    buffers: dict[str, list[str]] = {key: [] for key in facets}
    heading_pattern = re.compile(r"^(?:\d+(?:\.\d+)*)?\s*([A-Za-z][A-Za-z \-]{2,60})$")
    for line in lines:
        match = heading_pattern.match(line)
        if match:
            normalized = match.group(1).casefold()
            selected = next(
                (
                    key
                    for key, aliases in SECTION_ALIASES.items()
                    if any(x in normalized for x in aliases)
                ),
                None,
            )
            # Any detected heading closes the previous facet. A recognized
            # heading starts a new one; this prevents method/result text from
            # leaking into references or unrelated sections.
            current = selected
            if selected:
                continue
        if current:
            buffers[current].append(line)
    for key, values in buffers.items():
        if values:
            facets[key] = [" ".join(values)]
    return facets


def classify_cso_topics(title: str, abstract: str) -> list[str]:
    """Use the actual CSO Classifier named by GLAMOR when installed."""
    from cso_classifier import CSOClassifier

    classifier = CSOClassifier(modules="both", enhancement="all", explanation=False)
    result = classifier.run({"title": title, "abstract": abstract})
    topics = result.get("enhanced", []) or result.get("union", [])
    return sorted(set(topics))


def spacy_entities(text: str, model_name: str = "en_core_web_sm") -> list[dict[str, str]]:
    """Extract normalized named entities with the spaCy component named by GLAMOR."""
    import spacy

    model = spacy.load(model_name)
    document = model(text)
    return [
        {"text": entity.text, "label": entity.label_}
        for entity in document.ents
        if entity.text.strip()
    ]


def validate_rdf_shacl(data_graph: str | Path, shapes_graph: str | Path) -> None:
    """Validate RDF with PySHACL and fail on non-conformance."""
    from pyshacl import validate

    conforms, _, report = validate(
        data_graph=str(data_graph), shacl_graph=str(shapes_graph), inference="none"
    )
    if not conforms:
        raise ValueError("SHACL validation failed:\n" + str(report))


def run_dygiepp(
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    dygiepp_command: list[str],
) -> None:
    """Run a pinned external DyGIE++ checkout without silently changing its model."""
    command = [
        part.format(input=str(input_jsonl), output=str(output_jsonl))
        for part in dygiepp_command
    ]
    subprocess.run(command, check=True)
    if not Path(output_jsonl).exists():
        raise RuntimeError("DyGIE++ completed without producing the configured output")


def stanford_openie(text: str, endpoint: str = "http://localhost:9000") -> list[dict[str, str]]:
    """Call a user-managed Stanford CoreNLP OpenIE server."""
    properties = json.dumps(
        {
            "annotators": "tokenize,ssplit,pos,lemma,depparse,natlog,openie",
            "outputFormat": "json",
        }
    )
    url = f"{endpoint}/?{urllib.parse.urlencode({'properties': properties})}"
    request = urllib.request.Request(url, data=text.encode("utf-8"), method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        payload: dict[str, Any] = json.load(response)
    return [
        triple
        for sentence in payload.get("sentences", [])
        for triple in sentence.get("openie", [])
    ]

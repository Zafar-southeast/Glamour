# GLAMOR

Paper-grounded implementation of **GLAMOR**, a global citation recommendation model that learns scholarly-entity embeddings by fine-tuning a language model on textualized knowledge-graph walks.

**Paper:** Z. Ali et al., “GLAMOR: Graph-based LAnguage MOdel embedding for citation Recommendation,” *RecSys 2024*.
https://doi.org/10.1145/3640457.3688171

## Model

The pipeline:

1. Converts publication records into an attributed scholarly knowledge graph.
2. Represents entities and relations as natural-language text.
3. Generates attributed random walks.
4. Fine-tunes `distilroberta-base` using masked-language modeling.
5. Mean-pools entity representations and ranks candidate papers using query-entity dot products.

The graph supports papers, authors, venues, fields, concepts, institutes, sections, objectives, methods, results, tasks, datasets, and metrics when these fields are available.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[kg-validation]"
```

Optional enrichment dependencies:

```bash
python -m pip install -e ".[enrichment]"
```

A CUDA-capable GPU is recommended for full language-model training.

## Data

The paper evaluates GLAMOR on filtered AMiner DBLP-V12 and DBLP-V13 collections. These datasets are not redistributed.

* [AMiner DBLP-V12](https://originalstatic.aminer.cn/misc/dblp.v12.7z)
* [AMiner DBLP-V13](https://originalstatic.aminer.cn/misc/dblp.v13.7z)

```bash
python scripts/download_aminer.py dblp_v12
python scripts/download_aminer.py dblp_v13
```

After extraction, update `dataset.path` in:

```text
configs/glamor/dblp_v12.yaml
configs/glamor/dblp_v13.yaml
```

The loader supports JSON, JSONL, and legacy AMiner citation-network files.

## Running GLAMOR

DBLP-V12:

```bash
bash scripts/run_glamor.sh configs/glamor/dblp_v12.yaml cuda
```

DBLP-V13:

```bash
bash scripts/run_glamor.sh configs/glamor/dblp_v13.yaml cuda
```

Individual stages can also be executed:

```bash
citation-models validate-data --config configs/glamor/dblp_v12.yaml

citation-models prepare-glamor \
  --config configs/glamor/dblp_v12.yaml

citation-models validate-glamor-rdf \
  --config configs/glamor/dblp_v12.yaml

citation-models train-glamor \
  --config configs/glamor/dblp_v12.yaml \
  --device cuda

citation-models evaluate-glamor \
  --config configs/glamor/dblp_v12.yaml \
  --device cuda
```

## Evaluation

Only training papers are used to construct the knowledge graph and candidate collection. Held-out papers serve as queries, and their citations into the training collection define binary relevance.

Evaluation reports configurable MAP, nDCG, Recall, and cold-start metrics. The selected cutoffs are recorded because the paper does not state its MAP or nDCG cutoffs.

## Reproducibility boundary

Exact reproduction requires the original filtered records, split IDs, entity-resolution output, and omitted evaluation details. Paper-specified settings, settings inherited from the cited WalkLM implementation, and necessary reconstruction choices are kept separate and documented.

## Citation

```bibtex
@inproceedings{ali2024glamor,
  author    = {Zafar Ali and Guilin Qi and Irfan Ullah and
               Adam A. Q. Mohammed and Pavlos Kefalas and Muhammad Khan},
  title     = {{GLAMOR}: Graph-based {LAnguage MOdel} Embedding
               for Citation Recommendation},
  booktitle = {Proceedings of the 18th ACM Conference
               on Recommender Systems},
  pages     = {929--933},
  year      = {2024},
  doi       = {10.1145/3640457.3688171}
}
```

## License

Released under the MIT License. Datasets, pretrained models, and external enrichment tools remain subject to their respective licenses.


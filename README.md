# GLAMOR

Standalone, paper-grounded implementation of **GLAMOR** for global citation recommendation.

**Paper:** Z. Ali et al., “GLAMOR: Graph-based LAnguage MOdel embedding for citation
Recommendation,” *RecSys 2024*.  
[https://doi.org/10.1145/3640457.3688171](https://doi.org/10.1145/3640457.3688171)

## Method

GLAMOR converts scholarly records into an attributed knowledge graph, textualizes entities and
relations, and generates attributed random walks. The released `distilroberta-base` checkpoint is
fine-tuned with masked-language modeling on the walk corpus. Mean-pooled entity embeddings are then
used to rank candidate papers through query-entity dot products.

The graph supports papers, authors, venues, fields, concepts, institutes, sections, objectives,
methods, results, tasks, datasets, and metrics when the input provides them.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,kg-validation]"
```

Optional enrichment adapters:

```bash
python -m pip install -e ".[enrichment]"
```

A CUDA-capable GPU is recommended for full language-model training.

## Data

The paper uses filtered AMiner DBLP-V12 and DBLP-V13 collections. Dataset files are not included.

- [DBLP-V12](https://originalstatic.aminer.cn/misc/dblp.v12.7z)
- [DBLP-V13](https://originalstatic.aminer.cn/misc/dblp.v13.7z)

```bash
python scripts/download_aminer.py dblp_v12
python scripts/download_aminer.py dblp_v13
```

After extraction, update `dataset.path` in `configs/glamor/dblp_v12.yaml` or
`configs/glamor/dblp_v13.yaml`. JSON, JSONL, and legacy AMiner formats are supported.

## Run

```bash
bash scripts/run_glamor.sh configs/glamor/dblp_v12.yaml cuda
```

Or run each stage:

```bash
glamor validate-data --config configs/glamor/dblp_v12.yaml
glamor prepare --config configs/glamor/dblp_v12.yaml --device cuda
glamor validate-rdf --config configs/glamor/dblp_v12.yaml
glamor train --config configs/glamor/dblp_v12.yaml --device cuda
glamor evaluate --config configs/glamor/dblp_v12.yaml --device cuda
```

Only training papers construct the knowledge graph and candidate collection. Held-out citation
links are used only as relevance labels. Outputs include the persisted split, RDF graph, SHACL
report, walk corpora, fine-tuned model, node embeddings, and MAP/nDCG/Recall evaluation.

## Reproduction boundary

Exact table reproduction requires the authors’ filtered records, split IDs, entity-resolution
output, and undisclosed evaluation details. Paper-specified, WalkLM-lineage, and reconstruction
settings remain explicit and should not be presented as uniquely verified paper settings.

## Citation

```bibtex
@inproceedings{ali2024glamor,
  author    = {Zafar Ali and Guilin Qi and Irfan Ullah and
               Adam A. Q. Mohammed and Pavlos Kefalas and Muhammad Khan},
  title     = {{GLAMOR}: Graph-based {LAnguage MOdel} Embedding for Citation Recommendation},
  booktitle = {Proceedings of the 18th ACM Conference on Recommender Systems},
  pages     = {929--933},
  year      = {2024},
  doi       = {10.1145/3640457.3688171}
}
```

## License

MIT. Datasets, pretrained checkpoints, and enrichment tools retain their original licenses.

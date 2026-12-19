# Transformer-Based Product Retrieval

Retrieve e-commerce products with BM25 or a sentence-transformer bi-encoder.
The research pipeline uses the [Amazon ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5), and the serving pipeline packages a local encoder with a versioned FAISS index.

```mermaid
flowchart LR
    A[ESCI Parquet] --> B[Integrity and split audit]
    B --> C[Locale catalogs and query judgments]
    C --> D[BM25 and pretrained benchmarks]
    C --> E[Contrastive training]
    E --> F[Validation and export]
    F --> D
    D --> G[Metrics and paired intervals]
    F --> H[FAISS bundle]
    H --> I[FastAPI retrieval]
```

## Setup

Use Python 3.12 and uv on Apple Silicon or Linux x86-64. The dense extra installs the encoder and serving stack. On Linux, add `--extra cpu` for CPU-only use. On a compatible Linux GPU host, add `--extra cuda` for the CUDA 12.6 build.

```bash
uv sync --locked --no-editable --extra dense --python 3.12
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest -q
uv run --no-sync ruff check .
```

## Dataset and split policy

The [pinned Apache-2.0 release](https://github.com/amazon-science/esci-data/blob/7916cdf6ab75a462e77f20ab40428a10923998d5/LICENSE) supplies the Task 1 subset through the `small_version` flag. It contains 1,118,011 judgments across 48,300 query IDs, with official train and test splits and three locales: US English, Spanish from Spain, and Japanese. Obtain the two Git LFS Parquet objects from the pinned release and place them in `data/raw`. The loader checks exact byte lengths and upstream SHA-256 digests, then validates labels, official counts, keys and joins. The sources CSV is optional provenance and unused by the benchmark.

```bash
uv run --no-sync python -m product_retrieval prepare data/raw data/esci
```

The official test partition is held out. Normalized text groups use Unicode NFKC, casefolding, and collapsed whitespace across locales. Training groups that overlap test are dropped, then a fixed SHA-256 rule assigns approximately 10% of the remaining groups to validation. Same-locale repeated normalized queries are merged and conflicting product judgments retain the highest gain with separate audit counts. The audit quantifies product ID and text duplication and cross-locale query overlap. Literal normalization cannot detect paraphrases or translations.

Product reuse across partitions is allowed for warm-catalog evaluation. Training uses only training judgments and products appearing in those judgments, while validation ranks the union of products in train and validation in each locale. Final test ranks against the union of products across all retained partitions for that locale. Identical candidate universes are used for each method within each split. Since ESCI judgments are pooled, unjudged candidates receive zero gain, and scores are conditional on known judgments. These catalog results use a broader candidate universe than Amazon's judged-list ranking task.

## Experiments

```bash
uv run --no-sync python -m product_retrieval evaluate data/esci runs/bm25-val.json --method bm25
uv run --no-sync python -m product_retrieval evaluate data/esci runs/e0-val.json --method dense
uv run --no-sync python -m product_retrieval compare runs/bm25-val.json runs/e0-val.json
uv run --no-sync python -m product_retrieval report runs/report --scores runs/bm25-val.json runs/e0-val.json
```

| ID | Configuration |
|---|---|
| BM25 | Fixed parameters, Unicode words with Japanese character tokens |
| E0 | Pinned pretrained MiniLM checkpoint |
| E1 | Exact positives with masked in-batch contrastive negatives |
| E2 | E1 plus the top BM25-ranked judged irrelevant product per training query |
| E4 | E2 with all three locales in training, with per-locale metrics on the same benchmark |
| E4 in-batch | E1 with all three locales in training |

Training masks known Exact, Substitute and Complement text matches as alternative negatives and masks other locales. In-batch pairs with no known judgment can still contain unlabeled positives. The protocol uses Recall@10/50/100 and MRR@10 with Exact relevance, plus NDCG@10 with direct gains of 1, 0.1, 0.01 and 0 for E/S/C/I. Queries without positives contribute zero to Exact metrics. Ties use product ID order. Paired bootstrap resamples normalized query groups and reports percentile intervals for metric differences.

The [baseline validation report](docs/evidence/validation-baselines.md) includes retrieval metrics, latency, memory, paired intervals and per-locale failure counts. The [fine-tuning report](docs/evidence/full-seeds.md) compares E1 and E2 with both baselines on validation data for two training seeds. The [all-locale report](docs/evidence/full-e4-seeds.md) measures the effect of adding Spanish and Japanese training data with the same two seeds.

See the [experiment protocol and budget gates](docs/experiments.md) for training and checkpoint recovery. The [model card](docs/model-card.md) describes the encoder, intended use and limitations.

## Held-out results

The final model is E4 in-batch. It was selected on validation data, and the [test plan](docs/evidence/test-plan.md) was fixed before scoring. NDCG@10 on 14,495 official test queries over 883,500 products, with fine-tuned models averaged over two training seeds:

| Method | All | US English | Spanish | Japanese |
|---|---:|---:|---:|---:|
| BM25 | 0.3230 | 0.3046 | 0.3552 | 0.3510 |
| E0, pretrained | 0.2235 | 0.2666 | 0.2217 | 0.1012 |
| E1, US English training | 0.2567 | 0.3081 | 0.2554 | 0.1101 |
| E4 in-batch, all-locale training | 0.2801 | 0.2992 | 0.3263 | 0.1897 |

- BM25 scores higher than the final model overall and in every locale. The US English gap is 0.005, and the Japanese gap is 0.161.
- The final model improves on the pretrained encoder in every locale.
- In US English, the final model reaches 0.581 Recall@100, compared with 0.533 for BM25.
- Adding Spanish and Japanese training data improves both locales and lowers US English NDCG@10 by 0.009.

The encoder uses an English vocabulary that maps part of the Japanese text to an unknown token. The [test report](docs/evidence/test.md) includes paired intervals, per-seed scores, failure counts and runtime. The [index check](docs/evidence/index.md) covers the full-catalog build, served results and Japanese queries that the encoder cannot read.

## Build and serve an index

```bash
export OMP_NUM_THREADS=1
uv run --no-sync python -m product_retrieval index runs/e4-in-batch-seed17/model-epoch-0 data/esci runs/index-v1
uv run --no-sync python -m product_retrieval serve runs/index-v1
curl 'http://127.0.0.1:8000/retrieve?q=trail+running+shoes&locale=us&k=10'
```

Use the selected export in the run's `best.json`. The bundle includes local model weights, locale-specific product mappings, and checksums for every model and index file. Load bundles from trusted sources. `/health` and retrieval responses expose the bundle version.

## License

The code is released under the [MIT License](LICENSE). The ESCI dataset and the all-MiniLM-L6-v2 encoder are separate works under the Apache-2.0 license. This repository does not include either of them.

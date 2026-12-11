# Retrieval evaluation

Split **validation**.

| Run | Locale | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| esci-bm25-validation | all | 0.3015 | 0.4910 | 0.5615 | 0.3540 | 0.5175 |
| esci-bm25-validation | es | 0.3375 | 0.5482 | 0.6217 | 0.4059 | 0.5682 |
| esci-bm25-validation | jp | 0.2697 | 0.4509 | 0.5143 | 0.3611 | 0.5318 |
| esci-bm25-validation | us | 0.3029 | 0.4897 | 0.5619 | 0.3378 | 0.4992 |
| esci-e0-validation | all | 0.2220 | 0.3854 | 0.4555 | 0.2523 | 0.3897 |
| esci-e0-validation | es | 0.2262 | 0.3878 | 0.4477 | 0.2771 | 0.4303 |
| esci-e0-validation | jp | 0.0761 | 0.1282 | 0.1518 | 0.0948 | 0.1778 |
| esci-e0-validation | us | 0.2713 | 0.4736 | 0.5625 | 0.3001 | 0.4522 |

| Run | Build seconds | Retrieval seconds | Queries/s | Catalog embeddings/s | Peak RSS MiB | Peak CUDA MiB |
|---|---:|---:|---:|---:|---:|---:|
| esci-bm25-validation | 20.665 | 6.194 | 543.27 | n/a | 752.1 | 0.0 |
| esci-e0-validation | 1600.369 | 11.505 | 292.49 | 403.85 | 2727.4 | 0.0 |

Paired bootstrap intervals use **esci-bm25-validation** as the reference.

## Split and failure analysis

This validation set contains 3,365 normalized locale-query pairs drawn deterministically from the official training partition. The two official Parquet objects matched the pinned Git LFS sizes and SHA-256 digests. The [intake audit](esci-audit.json) recorded 17 normalized text collisions between the official partitions. Removing the 18 affected locale-specific training groups kept those texts in the official test partition. The prepared train and test splits share 61,589 locale-product keys, consistent with the warm-catalog protocol. The official test benchmark remains held out during model selection.

MiniLM's NDCG@10 was 0.102 lower than BM25 overall. The [paired bootstrap](validation-bootstrap.json) gives a 95% interval of −0.111 to −0.092. Japanese had the largest gap, with NDCG@10 of 0.0948 for MiniLM and 0.3611 for BM25. MiniLM returned no judged Exact match in the top ten for 531 of 722 Japanese queries, compared with 203 for BM25. On average, 9.06 of MiniLM's top ten Japanese products were unjudged, compared with 6.05 for BM25. Incomplete judgments and the English-oriented checkpoint both matter when interpreting this locale gap. The benchmark cannot determine the relevance of the unjudged candidates.

[Validation NDCG@10 by locale](validation-ndcg.svg)

The timings are from one CPU run per method on the Apple Silicon host, with overlapping execution. They describe the recorded runs and should not be treated as isolated performance benchmarks. Full-training comparisons and training-seed uncertainty require the GPU experiments.

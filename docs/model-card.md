# Product retrieval model card

The encoder starts from [all-MiniLM-L6-v2 at its pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), an Apache-2.0 English sentence encoder. A shared encoder maps normalized queries and product title, brand and color text to unit vectors. Dot product gives cosine similarity. The training setup uses a sequence length of 96 tokens, Exact positives and query-judgment masks.

**Intended use.** Locale-aware candidate retrieval from a product catalog. ESCI is a benchmark release and does not establish suitability for a live product catalog.

**Limitations.** The base encoder is English-oriented. Spanish and Japanese require separate measurement. The catalog pools judged products and relevance is incomplete. Product attributes such as size may be weakly represented in the embeddings. Unicode normalization only detects literal duplicates. This benchmark does not measure fairness, click response or business outcomes.

**Pilot export.** The local safetensors export comes from E2, seed 17, after 20 optimizer steps. It includes a checkpoint SHA-256, model revision, data and configuration hashes. It predates epoch validation and best-model selection. See the [pilot record](evidence/pilot.md) for the hardware and recovery evidence.

**Fine-tuned checkpoints.** E1 and E2 were trained on US English with seeds 17 and 29. On validation, E1 reached 0.2858 and 0.2907 NDCG@10 overall and E2 reached 0.2721 and 0.2713, compared with 0.2523 for the pretrained encoder and 0.3540 for BM25. Fine-tuning left Japanese quality far below BM25. See the [fine-tuning report](evidence/full-seeds.md) for per-locale results and intervals.

**All-locale checkpoints.** E4 and E4 in-batch were trained on US English, Spanish and Japanese with seeds 17 and 29. E4 in-batch has the highest validation NDCG@10 of the fine-tuned models, 0.3192 and 0.3185 overall, with 0.3387 and 0.3363 in US English, 0.3951 and 0.3887 in Spanish and 0.2047 and 0.2131 in Japanese. Its US English score is slightly below E1. BM25 remains ahead overall, mainly because of Japanese. The English vocabulary maps part of the Japanese text to an unknown token. See the [all-locale report](evidence/full-e4-seeds.md).

**Final model.** The final model is E4 in-batch, selected on validation data before the test split was scored. On 14,495 official test queries, its NDCG@10 averages 0.2801 over two seeds, compared with 0.3230 for BM25 and 0.2235 for the pretrained encoder. By locale, it averages 0.2992 in US English, 0.3263 in Spanish and 0.1897 in Japanese. BM25 scores higher in every locale on this metric. The final model has higher Recall@100 than BM25 in US English, 0.581 compared with 0.533. It is not suitable as the only retriever for Japanese. Checkpoint hashes are in the [test plan](evidence/test-plan.md), and intervals and failure counts are in the [test report](evidence/test.md).

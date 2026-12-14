# Held-out test plan

This plan was committed before any score was computed on the official test split. Model choice used validation data only. The results are in the [held-out test report](test.md).

## Final model

The final model is **E4 in-batch**: the pinned MiniLM encoder fine-tuned on US English, Spanish and Japanese with in-batch negatives. It had the highest mean validation NDCG@10 of the fine-tuned models across seeds 17 and 29. Both seeds are reported, and neither is preferred on the basis of test scores.

## Systems

| System | Seed | Export | `model.safetensors` SHA-256 |
|---|---|---|---|
| BM25 | n/a | n/a | n/a |
| E0, pretrained | n/a | pinned revision | n/a |
| E1 | 17 | `model-epoch-1` | `2a6f1510207b545a6100276367b4fbd31a69485c3a2a8bf58a7ca348e9388581` |
| E1 | 29 | `model-epoch-1` | `01ea6862d298ec3bc4ef2bc7b72c08b7e14d643dd04091fe8a79e084ecc22974` |
| E4 in-batch | 17 | `model-epoch-0` | `02a6d05b60033fd1b48ee6baa09d5987c540ec95fcf9b083fc16d556148fc236` |
| E4 in-batch | 29 | `model-epoch-1` | `f6d005195db90e5560666e58f1db07c5888724320118fd945a42a8da55eb3d05` |

E2 and E4 with hard negatives are excluded, since they ranked below their in-batch counterparts on validation with both seeds.

## Protocol

- **Queries:** 14,495 official test queries: 8,956 US English, 3,122 Japanese and 2,417 Spanish. Training queries whose normalized text also appears in the official test split were removed during data preparation.
- **Catalog:** 883,500 products: 482,016 US English, 233,754 Japanese and 167,730 Spanish. This is larger than the validation catalog, so test scores are not directly comparable with validation scores.
- **Primary metric:** NDCG@10. Recall@10, Recall@50, Recall@100 and MRR@10 are secondary.
- **Primary comparisons:** E4 in-batch minus BM25, minus E0 and minus E1, overall and by locale. Per-query scores are averaged over the two seeds. Each seed is also reported separately.
- **Intervals:** 95% paired bootstrap over normalized query groups, 2,000 repetitions, seed 2026, without adjustment for multiple comparisons.
- **Use:** each system is scored once. Models and settings will not change in response to the results.

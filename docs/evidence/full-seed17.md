# E1 and E2 fine-tuning, seed 17

Both models were trained on US English data only and evaluated on the full validation catalog in all three locales. The results cover one training seed. The [two-seed report](full-seeds.md) adds seed 29 and shows which findings held. The official test split was not used.

## Validation quality

| Method | NDCG@10 | Recall@10 | Recall@50 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3540 | 0.3015 | 0.4910 | 0.5615 | 0.5175 |
| E0, pretrained | 0.2523 | 0.2220 | 0.3854 | 0.4555 | 0.3897 |
| E1, in-batch negatives | 0.2858 | 0.2531 | 0.4375 | 0.5079 | 0.4224 |
| E2, hard negatives | 0.2721 | 0.2411 | 0.4108 | 0.4833 | 0.4118 |

NDCG@10 by locale:

| Method | US English | Spanish | Japanese |
|---|---:|---:|---:|
| BM25 | 0.3378 | 0.4059 | 0.3611 |
| E0 | 0.3001 | 0.2771 | 0.0948 |
| E1 | 0.3450 | 0.3111 | 0.0951 |
| E2 | 0.3231 | 0.3001 | 0.1030 |

![NDCG@10 by locale](full-seed17-ndcg.svg)

## Paired differences

NDCG@10 differences with 95% paired bootstrap intervals over normalized query groups:

| Comparison | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E1 minus BM25 | −0.0682 [−0.0779, −0.0585] | +0.0071 [−0.0032, +0.0174] | −0.0948 [−0.1185, −0.0718] | −0.2660 [−0.2878, −0.2449] |
| E2 minus BM25 | −0.0820 [−0.0920, −0.0720] | −0.0148 [−0.0265, −0.0032] | −0.1057 [−0.1294, −0.0826] | −0.2581 [−0.2802, −0.2368] |
| E1 minus E0 | +0.0335 [+0.0284, +0.0387] | +0.0448 [+0.0377, +0.0516] | +0.0340 [+0.0201, +0.0481] | +0.0003 [−0.0058, +0.0067] |
| E2 minus E0 | +0.0198 [+0.0148, +0.0250] | +0.0229 [+0.0155, +0.0303] | +0.0231 [+0.0090, +0.0368] | +0.0082 [+0.0015, +0.0149] |
| E2 minus E1 | −0.0137 [−0.0177, −0.0100] | −0.0219 [−0.0274, −0.0164] | −0.0109 [−0.0199, −0.0017] | +0.0079 [+0.0030, +0.0130] |

US English, E1 minus BM25:

| Metric | Difference |
|---|---|
| NDCG@10 | +0.0071 [−0.0032, +0.0174] |
| MRR@10 | −0.0026 [−0.0206, +0.0150] |
| Recall@10 | +0.0109 [−0.0005, +0.0219] |
| Recall@50 | +0.0536 [+0.0396, +0.0673] |
| Recall@100 | +0.0702 [+0.0568, +0.0838] |

- BM25 leads both fine-tuned models overall, in Spanish and in Japanese.
- On US English, E1 retrieves more judged Exact products than BM25 at depths 50 and 100. The NDCG@10, MRR@10 and Recall@10 intervals include zero, so top-ten quality is not distinguishable.
- E1 improves on E0 in US English and Spanish. Its Japanese difference is not distinguishable from zero.
- E2 is below E1 overall, in US English and in Spanish. It is slightly above E1 in Japanese, where both remain far below BM25.

The intervals describe variation across queries for these two checkpoints. They do not cover training-seed variation and are not adjusted for multiple comparisons. All metrics are conditional on pooled judgments: in Japanese, 9.01 of E1's top ten products were unjudged on average, compared with 6.05 for BM25.

## Failure counts

Queries with no judged Exact product in the top ten:

| Locale | Queries | BM25 | E0 | E1 | E2 |
|---|---:|---:|---:|---:|---:|
| US English | 2,089 | 639 | 673 | 573 | 623 |
| Spanish | 554 | 125 | 197 | 174 | 183 |
| Japanese | 722 | 203 | 531 | 542 | 521 |

## Training

| Measurement | E1 | E2 |
|---|---:|---:|
| Validation NDCG@10 after epoch 1 | 0.2834 | **0.2720** |
| Validation NDCG@10 after epoch 2 | **0.2858** | 0.2667 |
| Validation NDCG@10 after epoch 3 | 0.2850 | not run |
| Median optimizer step | 0.207 s | 0.234 s |
| Validation pass, range | 386 to 397 s | 404 s |
| Training process time | 2,024 s | 1,445 s |
| Peak allocated GPU memory | 862 MiB | 1,106 MiB |

Bold marks the selected export. Early stopping ended E2 after its second epoch. The loss curves are not directly comparable, because E2 scores additional hard negatives in each batch. The sharp drops at epoch ends come from the final step, which contains a single training pair.

![Training loss](full-seed17-loss.svg)

## Session and provenance

Both models trained concurrently from commit `75b5e57` in one private Kaggle session, with one Tesla T4 each and sharing the host CPU. The session script took 2,100.8 s. Counting both accelerators, the 2,106.5 s session log corresponds to 1.17 GPU-hours. Kaggle's reported quota usage rose by 0.59 hours, which matches session time and does not multiply by the two GPUs.

Both downloaded archives matched their recorded SHA-256 digests. The tables above come from a separate CPU evaluation of the restored exports on an Apple Silicon host, using the same protocol, data hashes and device type as the baselines. Its overall NDCG@10 agrees with the Kaggle validation within 0.0002 for both models. Interval data is in [full-seed17-bootstrap.json](full-seed17-bootstrap.json).

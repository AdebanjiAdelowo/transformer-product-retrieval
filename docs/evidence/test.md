# Held-out test results

On the official test split, the final model improves on the pretrained encoder in every locale and on English-only fine-tuning in Spanish and Japanese. BM25 scores higher than the final model on NDCG@10 overall and in every locale. The final model retrieves more judged Exact products than BM25 at depth 100 in US English.

The final model is E4 in-batch: MiniLM fine-tuned on US English, Spanish and Japanese with in-batch negatives. The model, systems and comparisons were fixed in the [test plan](test-plan.md) before scoring. Each system was scored once.

## Retrieval quality

| Method | NDCG@10 | Recall@10 | Recall@50 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3230 | 0.2756 | 0.4630 | 0.5306 | 0.4789 |
| E0 | 0.2235 | 0.1976 | 0.3536 | 0.4213 | 0.3553 |
| E1 seed 17 | 0.2547 | 0.2251 | 0.4008 | 0.4731 | 0.3903 |
| E1 seed 29 | 0.2586 | 0.2281 | 0.4058 | 0.4790 | 0.3954 |
| E4 in-batch seed 17 | 0.2787 | 0.2417 | 0.4359 | 0.5199 | 0.4240 |
| E4 in-batch seed 29 | 0.2816 | 0.2431 | 0.4406 | 0.5243 | 0.4286 |

NDCG@10 by locale, with fine-tuned models averaged over seeds 17 and 29:

| Method | All | US English | Spanish | Japanese |
|---|---:|---:|---:|---:|
| BM25 | 0.3230 | 0.3046 | 0.3552 | 0.3510 |
| E0 | 0.2235 | 0.2666 | 0.2217 | 0.1012 |
| E1 | 0.2567 | 0.3081 | 0.2554 | 0.1101 |
| E4 in-batch | 0.2801 | 0.2992 | 0.3263 | 0.1897 |

![Held-out NDCG@10 by locale](test-ndcg.svg)

## Primary comparisons

NDCG@10 differences with 95% paired bootstrap intervals over normalized query groups. The mean rows average each query's score over the two seeds before resampling queries.

| Comparison | Seed | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E4 in-batch minus BM25 | mean | −0.0429 [−0.0473, −0.0385] | −0.0054 [−0.0105, −0.0005] | −0.0289 [−0.0391, −0.0192] | −0.1613 [−0.1713, −0.1505] |
| E4 in-batch minus BM25 | 17 | −0.0444 [−0.0488, −0.0399] | −0.0054 [−0.0104, −0.0005] | −0.0294 [−0.0397, −0.0196] | −0.1676 [−0.1779, −0.1568] |
| E4 in-batch minus BM25 | 29 | −0.0414 [−0.0459, −0.0371] | −0.0054 [−0.0106, −0.0004] | −0.0284 [−0.0387, −0.0186] | −0.1549 [−0.1650, −0.1442] |
| E4 in-batch minus E0 | mean | +0.0566 [+0.0537, +0.0596] | +0.0326 [+0.0295, +0.0357] | +0.1046 [+0.0962, +0.1128] | +0.0885 [+0.0816, +0.0957] |
| E4 in-batch minus E0 | 17 | +0.0552 [+0.0524, +0.0581] | +0.0326 [+0.0295, +0.0357] | +0.1041 [+0.0959, +0.1123] | +0.0821 [+0.0751, +0.0892] |
| E4 in-batch minus E0 | 29 | +0.0581 [+0.0551, +0.0611] | +0.0326 [+0.0294, +0.0360] | +0.1051 [+0.0963, +0.1135] | +0.0948 [+0.0878, +0.1025] |
| E4 in-batch minus E1 | mean | +0.0234 [+0.0213, +0.0256] | −0.0089 [−0.0105, −0.0074] | +0.0709 [+0.0649, +0.0774] | +0.0796 [+0.0731, +0.0869] |
| E4 in-batch minus E1 | 17 | +0.0239 [+0.0217, +0.0262] | −0.0080 [−0.0100, −0.0061] | +0.0741 [+0.0677, +0.0809] | +0.0767 [+0.0702, +0.0839] |
| E4 in-batch minus E1 | 29 | +0.0230 [+0.0208, +0.0254] | −0.0099 [−0.0117, −0.0081] | +0.0677 [+0.0614, +0.0743] | +0.0825 [+0.0757, +0.0902] |

- **Against BM25:** the final model is lower overall and in every locale. The US English difference is small, with an interval just below zero. The Japanese difference is large.
- **Against the pretrained encoder:** the final model is higher in every locale.
- **Against English-only E1:** the final model is higher overall, in Spanish and in Japanese, and lower in US English.

## Secondary metrics

Two-seed mean differences:

| Comparison | Metric | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E4 in-batch minus BM25 | MRR@10 | −0.0526 [−0.0594, −0.0457] | −0.0081 [−0.0163, +0.0003] | −0.0238 [−0.0405, −0.0075] | −0.2026 [−0.2181, −0.1855] |
| E4 in-batch minus BM25 | Recall@10 | −0.0331 [−0.0372, −0.0289] | −0.0034 [−0.0088, +0.0020] | −0.0256 [−0.0352, −0.0164] | −0.1243 [−0.1330, −0.1154] |
| E4 in-batch minus BM25 | Recall@100 | −0.0085 [−0.0139, −0.0030] | +0.0482 [+0.0418, +0.0543] | −0.0028 [−0.0149, +0.0098] | −0.1757 [−0.1875, −0.1641] |
| E4 in-batch minus E0 | MRR@10 | +0.0710 [+0.0659, +0.0765] | +0.0325 [+0.0265, +0.0387] | +0.1346 [+0.1194, +0.1494] | +0.1320 [+0.1204, +0.1447] |
| E4 in-batch minus E0 | Recall@10 | +0.0449 [+0.0419, +0.0480] | +0.0293 [+0.0256, +0.0330] | +0.0815 [+0.0740, +0.0893] | +0.0611 [+0.0552, +0.0669] |
| E4 in-batch minus E0 | Recall@100 | +0.1008 [+0.0968, +0.1046] | +0.0582 [+0.0539, +0.0624] | +0.1698 [+0.1594, +0.1803] | +0.1695 [+0.1597, +0.1783] |
| E4 in-batch minus E1 | MRR@10 | +0.0334 [+0.0297, +0.0374] | −0.0126 [−0.0161, −0.0093] | +0.0929 [+0.0813, +0.1047] | +0.1194 [+0.1086, +0.1320] |
| E4 in-batch minus E1 | Recall@10 | +0.0158 [+0.0138, +0.0180] | −0.0082 [−0.0103, −0.0061] | +0.0534 [+0.0475, +0.0596] | +0.0558 [+0.0500, +0.0616] |
| E4 in-batch minus E1 | Recall@100 | +0.0461 [+0.0429, +0.0490] | −0.0118 [−0.0140, −0.0094] | +0.1167 [+0.1082, +0.1250] | +0.1573 [+0.1478, +0.1662] |

In US English, the final model's Recall@100 is higher than BM25's, while its MRR@10 and Recall@10 intervals include zero. In Spanish, its Recall@100 is not distinguishable from BM25.

## Supporting comparisons for E1

These NDCG@10 comparisons were not among the primary comparisons in the test plan:

| Comparison | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E1 minus BM25 | −0.0663 [−0.0707, −0.0619] | +0.0035 [−0.0014, +0.0084] | −0.0998 [−0.1105, −0.0902] | −0.2409 [−0.2516, −0.2302] |
| E1 minus E0 | +0.0332 [+0.0309, +0.0355] | +0.0415 [+0.0385, +0.0448] | +0.0337 [+0.0278, +0.0394] | +0.0089 [+0.0052, +0.0123] |

## Agreement with validation

Two-seed mean NDCG@10 differences on both splits:

| Comparison | Split | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E4 in-batch minus BM25 | Validation | −0.0352 [−0.0440, −0.0261] | −0.0003 [−0.0109, +0.0105] | −0.0139 [−0.0377, +0.0083] | −0.1522 [−0.1731, −0.1316] |
| E4 in-batch minus BM25 | Test | −0.0429 [−0.0473, −0.0385] | −0.0054 [−0.0105, −0.0005] | −0.0289 [−0.0391, −0.0192] | −0.1613 [−0.1713, −0.1505] |
| E4 in-batch minus E0 | Validation | +0.0666 [+0.0604, +0.0730] | +0.0374 [+0.0312, +0.0441] | +0.1149 [+0.0966, +0.1341] | +0.1141 [+0.0980, +0.1301] |
| E4 in-batch minus E0 | Test | +0.0566 [+0.0537, +0.0596] | +0.0326 [+0.0295, +0.0357] | +0.1046 [+0.0962, +0.1128] | +0.0885 [+0.0816, +0.0957] |
| E4 in-batch minus E1 | Validation | +0.0306 [+0.0255, +0.0356] | −0.0089 [−0.0120, −0.0057] | +0.0768 [+0.0624, +0.0919] | +0.1096 [+0.0941, +0.1253] |
| E4 in-batch minus E1 | Test | +0.0234 [+0.0213, +0.0256] | −0.0089 [−0.0105, −0.0074] | +0.0709 [+0.0649, +0.0774] | +0.0796 [+0.0731, +0.0869] |

Differences from E0 and E1 keep their direction on the test split. Validation did not separate the final model from BM25 in US English or Spanish. The test split has about four times as many queries, and places the final model below BM25 in both. Test searches a larger catalog, so absolute scores are not directly comparable between splits.

## Failure counts

Queries with no judged Exact product in the top ten:

| Locale | Queries | BM25 | E0 | E1 seed 17 | E1 seed 29 | E4 in-batch seed 17 | E4 in-batch seed 29 |
|---|---:|---:|---:|---:|---:|---:|---:|
| US English | 8,956 | 3,009 | 3,212 | 2,812 | 2,783 | 2,878 | 2,879 |
| Spanish | 2,417 | 667 | 1,076 | 932 | 907 | 646 | 657 |
| Japanese | 3,122 | 913 | 2,292 | 2,286 | 2,241 | 1,642 | 1,589 |

## Runtime

Measured on an Apple Silicon CPU, without a GPU, over 883,500 products and 14,495 queries. Dense retrieval uses exact search.

| Method | Catalog build, s | Queries per second | Peak RSS, MiB |
|---|---:|---:|---:|
| BM25 | 18 | 594 | 1,533 |
| E0 | 1555 | 253 | 2,114 |
| E1 seed 17 | 1520 | 247 | 2,291 |
| E1 seed 29 | 1596 | 251 | 2,663 |
| E4 in-batch seed 17 | 1536 | 252 | 2,033 |
| E4 in-batch seed 29 | 1567 | 268 | 2,196 |

## Limitations

- The intervals describe variation across queries for these checkpoints. Two seeds are too few to estimate training-seed variance, and the intervals are not adjusted for multiple comparisons.
- All metrics are conditional on pooled judgments. In Japanese, about 8.0 of the final model's top ten products were unjudged on average, compared with 6.3 for BM25. Unjudged products count as irrelevant, so the metrics may understate methods that return more of them.
- The encoder uses an English vocabulary that maps part of the Japanese text to an unknown token.

Interval data is in [test-bootstrap.json](test-bootstrap.json).

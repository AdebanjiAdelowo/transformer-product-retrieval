# All-locale fine-tuning, seed 17

Training on US English, Spanish and Japanese improved Spanish and Japanese retrieval by a wide margin over training on US English alone, with a small loss in US English. Two all-locale models were trained:

- **E4** uses hard negatives. Its English-only counterpart is E2.
- **E4 in-batch** uses in-batch negatives only. Its English-only counterpart is E1.

All models use seed 17 and were evaluated on the full validation catalog. The all-locale results cover one training seed. The [two-seed report](full-e4-seeds.md) adds seed 29. The official test split was not used.

## Validation quality

| Method | NDCG@10 | Recall@10 | Recall@50 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3540 | 0.3015 | 0.4910 | 0.5615 | 0.5175 |
| E0 | 0.2523 | 0.2220 | 0.3854 | 0.4555 | 0.3897 |
| E1 | 0.2858 | 0.2531 | 0.4375 | 0.5079 | 0.4224 |
| E4 in-batch | 0.3192 | 0.2778 | 0.4781 | 0.5601 | 0.4720 |
| E2 | 0.2721 | 0.2411 | 0.4108 | 0.4833 | 0.4118 |
| E4 | 0.3009 | 0.2616 | 0.4512 | 0.5313 | 0.4565 |

NDCG@10 by locale:

| Method | US English | Spanish | Japanese |
|---|---:|---:|---:|
| BM25 | 0.3378 | 0.4059 | 0.3611 |
| E0 | 0.3001 | 0.2771 | 0.0948 |
| E1 | 0.3450 | 0.3111 | 0.0951 |
| E4 in-batch | 0.3387 | 0.3951 | 0.2047 |
| E2 | 0.3231 | 0.3001 | 0.1030 |
| E4 | 0.3160 | 0.3784 | 0.1974 |

![NDCG@10 by locale](full-e4-ndcg.svg)

## Paired differences

NDCG@10 differences with 95% paired bootstrap intervals over normalized query groups:

| Comparison | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E4 in-batch minus E1 | +0.0335 [+0.0280, +0.0390] | −0.0063 [−0.0101, −0.0021] | +0.0841 [+0.0688, +0.0996] | +0.1096 [+0.0938, +0.1259] |
| E4 minus E2 | +0.0288 [+0.0235, +0.0340] | −0.0070 [−0.0112, −0.0028] | +0.0783 [+0.0636, +0.0950] | +0.0944 [+0.0800, +0.1097] |
| E4 in-batch minus E4 | +0.0184 [+0.0141, +0.0226] | +0.0227 [+0.0172, +0.0284] | +0.0167 [+0.0056, +0.0277] | +0.0073 [+0.0006, +0.0135] |
| E4 in-batch minus BM25 | −0.0348 [−0.0438, −0.0256] | +0.0009 [−0.0095, +0.0116] | −0.0107 [−0.0340, +0.0121] | −0.1564 [−0.1774, −0.1360] |
| E4 minus BM25 | −0.0532 [−0.0625, −0.0438] | −0.0218 [−0.0329, −0.0100] | −0.0274 [−0.0512, −0.0036] | −0.1637 [−0.1849, −0.1437] |
| E4 in-batch minus E0 | +0.0670 [+0.0607, +0.0735] | +0.0386 [+0.0323, +0.0453] | +0.1181 [+0.0998, +0.1376] | +0.1099 [+0.0944, +0.1262] |
| E4 minus E0 | +0.0486 [+0.0417, +0.0558] | +0.0159 [+0.0083, +0.0233] | +0.1014 [+0.0823, +0.1216] | +0.1026 [+0.0876, +0.1190] |

Recall@100 differences:

| Comparison | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E4 in-batch minus E1 | +0.0521 [+0.0455, +0.0588] | −0.0103 [−0.0151, −0.0051] | +0.1157 [+0.0977, +0.1334] | +0.1841 [+0.1622, +0.2059] |
| E4 minus E2 | +0.0479 [+0.0411, +0.0545] | −0.0100 [−0.0156, −0.0042] | +0.1114 [+0.0931, +0.1294] | +0.1669 [+0.1480, +0.1871] |
| E4 in-batch minus E4 | +0.0288 [+0.0238, +0.0339] | +0.0379 [+0.0307, +0.0452] | +0.0203 [+0.0089, +0.0311] | +0.0092 [+0.0001, +0.0181] |
| E4 in-batch minus BM25 | −0.0014 [−0.0125, +0.0096] | +0.0598 [+0.0466, +0.0737] | −0.0051 [−0.0297, +0.0203] | −0.1759 [−0.2000, −0.1524] |
| E4 minus BM25 | −0.0303 [−0.0416, −0.0191] | +0.0220 [+0.0080, +0.0362] | −0.0254 [−0.0507, +0.0016] | −0.1852 [−0.2100, −0.1608] |
| E4 in-batch minus E0 | +0.1046 [+0.0970, +0.1126] | +0.0593 [+0.0510, +0.0671] | +0.1689 [+0.1457, +0.1919] | +0.1865 [+0.1670, +0.2067] |
| E4 minus E0 | +0.0758 [+0.0674, +0.0840] | +0.0214 [+0.0120, +0.0306] | +0.1486 [+0.1246, +0.1731] | +0.1773 [+0.1583, +0.1969] |

- Both all-locale models improve on their English-only counterparts overall, in Spanish and in Japanese. Both lose 0.006 to 0.007 NDCG@10 in US English.
- E4 in-batch is above E4 overall and in every locale. Its Japanese interval is close to zero.
- BM25 leads both models overall on NDCG@10. The gap to E4 in-batch comes mainly from Japanese.
- E4 in-batch is not distinguishable from BM25 on NDCG@10 in US English or Spanish. It has higher Recall@100 in US English.

The pinned encoder uses an English vocabulary, and 17% of Japanese validation query tokens map to its unknown token. This may limit what training can recover in Japanese. These runs do not isolate that effect.

The intervals describe variation across queries for these checkpoints. They do not cover training-seed variation and are not adjusted for multiple comparisons. The US English loss is close in size to the overall E1 difference between [seeds 17 and 29](full-seeds.md), so it needs a second seed. Epoch selection used the same validation queries. All metrics are conditional on pooled judgments: in Japanese, 7.78 of E4 in-batch's top ten products were unjudged on average, compared with 9.01 for E1 and 6.05 for BM25.

## Failure counts

Queries with no judged Exact product in the top ten:

| Locale | Queries | BM25 | E0 | E1 | E4 in-batch | E2 | E4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| US English | 2,089 | 639 | 673 | 573 | 594 | 623 | 651 |
| Spanish | 554 | 125 | 197 | 174 | 113 | 183 | 121 |
| Japanese | 722 | 203 | 531 | 542 | 358 | 521 | 365 |

## Training

| Measurement | E4 in-batch | E4 |
|---|---:|---:|
| Training pairs | 306,805 | 306,805 |
| Optimizer steps per epoch | 2,397 | 2,397 |
| Validation NDCG@10 after epoch 1 | **0.3191** | **0.3009** |
| Validation NDCG@10 after epoch 2 | 0.3189 | 0.2933 |
| Median optimizer step | 0.212 s | 0.293 s |
| Validation pass, range | 379 to 383 s | 399 to 408 s |
| Training process time | 1,841 s | 2,278 s |
| Peak allocated GPU memory | 956 MiB | 1,204 MiB |

Bold marks the selected export. Early stopping ended both runs after their second epoch.

## Session and provenance

Both models trained concurrently from commit `92badad` in one private Kaggle session, with one Tesla T4 each. The training code, data and training settings match the earlier seed 17 runs. The configuration hash differs because the file gained the E4 in-batch entry. The session script took 2,370.2 s. Counting both accelerators, the 2,377.6 s session log corresponds to 1.32 GPU-hours.

Both downloaded archives matched their recorded SHA-256 digests. The tables come from a separate CPU evaluation of the restored exports with the same protocol and data hashes as the baselines. Its overall NDCG@10 agrees with the Kaggle validation within 0.0002 for both models. Interval data is in [full-e4-bootstrap.json](full-e4-bootstrap.json).

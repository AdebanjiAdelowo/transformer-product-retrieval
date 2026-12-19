# E1 and E2 fine-tuning, seeds 17 and 29

E1 scored above E2 overall, in US English and in Spanish with both training seeds. Both models were trained on US English data only and evaluated on the full validation catalog in all three locales. The official test split was not used. The [seed 17 report](full-seed17.md) covers the first run in more detail.

## Validation quality

| Method | NDCG@10 | Recall@10 | Recall@50 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3540 | 0.3015 | 0.4910 | 0.5615 | 0.5175 |
| E0 | 0.2523 | 0.2220 | 0.3854 | 0.4555 | 0.3897 |
| E1 seed 17 | 0.2858 | 0.2531 | 0.4375 | 0.5079 | 0.4224 |
| E1 seed 29 | 0.2907 | 0.2580 | 0.4426 | 0.5148 | 0.4308 |
| E2 seed 17 | 0.2721 | 0.2411 | 0.4108 | 0.4833 | 0.4118 |
| E2 seed 29 | 0.2713 | 0.2398 | 0.4093 | 0.4805 | 0.4120 |

NDCG@10 by locale:

| Method | US English | Spanish | Japanese |
|---|---:|---:|---:|
| BM25 | 0.3378 | 0.4059 | 0.3611 |
| E0 | 0.3001 | 0.2771 | 0.0948 |
| E1 seed 17 | 0.3450 | 0.3111 | 0.0951 |
| E1 seed 29 | 0.3478 | 0.3192 | 0.1035 |
| E2 seed 17 | 0.3231 | 0.3001 | 0.1030 |
| E2 seed 29 | 0.3222 | 0.2983 | 0.1032 |

![NDCG@10 by locale and seed](full-seeds-ndcg.svg)

## Paired differences

NDCG@10 differences with 95% paired bootstrap intervals over normalized query groups. The mean rows average each query's score over the two seeds before resampling queries.

| Comparison | Seed | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E1 minus BM25 | 17 | −0.0682 [−0.0779, −0.0585] | +0.0071 [−0.0032, +0.0174] | −0.0948 [−0.1185, −0.0718] | −0.2660 [−0.2878, −0.2449] |
| E1 minus BM25 | 29 | −0.0634 [−0.0731, −0.0540] | +0.0100 [−0.0009, +0.0207] | −0.0867 [−0.1101, −0.0648] | −0.2576 [−0.2791, −0.2369] |
| E1 minus BM25 | mean | −0.0658 [−0.0755, −0.0564] | +0.0086 [−0.0019, +0.0190] | −0.0907 [−0.1134, −0.0686] | −0.2618 [−0.2834, −0.2408] |
| E2 minus BM25 | 17 | −0.0820 [−0.0920, −0.0720] | −0.0148 [−0.0265, −0.0032] | −0.1057 [−0.1294, −0.0826] | −0.2581 [−0.2802, −0.2368] |
| E2 minus BM25 | 29 | −0.0827 [−0.0927, −0.0728] | −0.0156 [−0.0272, −0.0040] | −0.1075 [−0.1301, −0.0848] | −0.2579 [−0.2795, −0.2371] |
| E2 minus BM25 | mean | −0.0823 [−0.0923, −0.0725] | −0.0152 [−0.0265, −0.0036] | −0.1066 [−0.1297, −0.0840] | −0.2580 [−0.2798, −0.2370] |
| E1 minus E0 | 17 | +0.0335 [+0.0284, +0.0387] | +0.0448 [+0.0377, +0.0516] | +0.0340 [+0.0201, +0.0481] | +0.0003 [−0.0058, +0.0067] |
| E1 minus E0 | 29 | +0.0384 [+0.0334, +0.0432] | +0.0477 [+0.0409, +0.0546] | +0.0421 [+0.0281, +0.0558] | +0.0087 [+0.0023, +0.0153] |
| E1 minus E0 | mean | +0.0359 [+0.0310, +0.0410] | +0.0463 [+0.0395, +0.0531] | +0.0381 [+0.0242, +0.0514] | +0.0045 [−0.0016, +0.0108] |
| E2 minus E0 | 17 | +0.0198 [+0.0148, +0.0250] | +0.0229 [+0.0155, +0.0303] | +0.0231 [+0.0090, +0.0368] | +0.0082 [+0.0015, +0.0149] |
| E2 minus E0 | 29 | +0.0190 [+0.0138, +0.0242] | +0.0221 [+0.0151, +0.0292] | +0.0213 [+0.0071, +0.0354] | +0.0084 [+0.0022, +0.0150] |
| E2 minus E0 | mean | +0.0194 [+0.0143, +0.0244] | +0.0225 [+0.0154, +0.0296] | +0.0222 [+0.0085, +0.0356] | +0.0083 [+0.0021, +0.0147] |
| E2 minus E1 | 17 | −0.0137 [−0.0177, −0.0100] | −0.0219 [−0.0274, −0.0164] | −0.0109 [−0.0199, −0.0017] | +0.0079 [+0.0030, +0.0130] |
| E2 minus E1 | 29 | −0.0193 [−0.0232, −0.0155] | −0.0256 [−0.0309, −0.0200] | −0.0208 [−0.0298, −0.0124] | −0.0002 [−0.0050, +0.0043] |
| E2 minus E1 | mean | −0.0165 [−0.0201, −0.0130] | −0.0237 [−0.0287, −0.0187] | −0.0159 [−0.0240, −0.0080] | +0.0038 [−0.0003, +0.0083] |

US English, E1 minus BM25:

| Metric | Seed 17 | Seed 29 | Mean |
|---|---|---|---|
| NDCG@10 | +0.0071 [−0.0032, +0.0174] | +0.0100 [−0.0009, +0.0207] | +0.0086 [−0.0019, +0.0190] |
| MRR@10 | −0.0026 [−0.0206, +0.0150] | −0.0003 [−0.0189, +0.0178] | −0.0014 [−0.0194, +0.0160] |
| Recall@10 | +0.0109 [−0.0005, +0.0219] | +0.0163 [+0.0051, +0.0276] | +0.0136 [+0.0025, +0.0248] |
| Recall@50 | +0.0536 [+0.0396, +0.0673] | +0.0533 [+0.0395, +0.0663] | +0.0535 [+0.0399, +0.0669] |
| Recall@100 | +0.0702 [+0.0568, +0.0838] | +0.0711 [+0.0577, +0.0843] | +0.0706 [+0.0574, +0.0839] |

Seed 29 minus seed 17, NDCG@10:

| Model | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E1 | +0.0049 [+0.0029, +0.0069] | +0.0028 [+0.0002, +0.0057] | +0.0081 [+0.0025, +0.0138] | +0.0084 [+0.0052, +0.0115] |
| E2 | −0.0007 [−0.0029, +0.0015] | −0.0008 [−0.0037, +0.0021] | −0.0018 [−0.0077, +0.0042] | +0.0002 [−0.0026, +0.0033] |

Consistent across both seeds:

- E2 is below E1 overall, in US English and in Spanish.
- Both fine-tuned models improve on E0 overall, in US English and in Spanish.
- BM25 leads both fine-tuned models overall, in Spanish and in Japanese.
- On US English, E1 retrieves more judged Exact products than BM25 at depths 50 and 100. The NDCG@10 and MRR@10 intervals include zero.

Different between seeds:

- E2 was above E1 in Japanese with seed 17. With seed 29 the difference is not distinguishable from zero.
- E1's Japanese improvement over E0 has an interval above zero with seed 29 only.
- E1's US English Recall@10 gain over BM25 has an interval above zero with seed 29 only.

The intervals describe variation across queries for these checkpoints. Two seeds are too few to estimate training-seed variance, and the intervals are not adjusted for multiple comparisons. Epoch selection used the same validation queries. All metrics are conditional on pooled judgments: with seed 29 in Japanese, 8.92 of E1's top ten products were unjudged on average, compared with 6.05 for BM25.

## Failure counts

Queries with no judged Exact product in the top ten:

| Locale | Queries | BM25 | E0 | E1, seed 17 | E1, seed 29 | E2, seed 17 | E2, seed 29 |
|---|---:|---:|---:|---:|---:|---:|---:|
| US English | 2,089 | 639 | 673 | 573 | 555 | 623 | 637 |
| Spanish | 554 | 125 | 197 | 174 | 163 | 183 | 185 |
| Japanese | 722 | 203 | 531 | 542 | 521 | 521 | 523 |

## Seed 29 training

| Measurement | E1 | E2 |
|---|---:|---:|
| Validation NDCG@10 after epoch 1 | 0.2872 | **0.2712** |
| Validation NDCG@10 after epoch 2 | **0.2906** | 0.2623 |
| Validation NDCG@10 after epoch 3 | 0.2867 | not run |
| Validation pass, range | 372 to 380 s | 395 to 396 s |
| Training process time | 1,962 s | 1,415 s |
| Peak allocated GPU memory | 867 MiB | 1,075 MiB |

Bold marks the selected export. Each model selected the same epoch as with seed 17, and early stopping again ended E2 after its second epoch.

## Session and provenance

Both seed 29 models trained concurrently from commit `52a5f1e` in one private Kaggle session, with one Tesla T4 each. The training code, configuration and data match seed 17, and the recorded run identities differ only in the seed. The session script took 2,037.8 s. Counting both accelerators, the 2,043.3 s session log corresponds to 1.14 GPU-hours.

Both downloaded archives matched their recorded SHA-256 digests. The tables come from a separate CPU evaluation of the restored exports with the same protocol and data hashes as the baselines. Its overall NDCG@10 agrees with the Kaggle validation within 0.0002 for both models. Interval data is in [full-seeds-bootstrap.json](full-seeds-bootstrap.json).

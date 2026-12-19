# All-locale fine-tuning, seeds 17 and 29

Training on US English, Spanish and Japanese improved Spanish and Japanese retrieval with both seeds and both negative-sampling methods. It cost a small amount of US English quality, most clearly with in-batch negatives.

- **E4** uses hard negatives. Its English-only counterpart is E2.
- **E4 in-batch** uses in-batch negatives only. Its English-only counterpart is E1.

All models were evaluated on the full validation catalog. The official test split was not used. The [seed 17 report](full-e4.md) covers the first run in more detail, and the [English-only report](full-seeds.md) covers E1 and E2.

## Validation quality

| Method | NDCG@10 | Recall@10 | Recall@50 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3540 | 0.3015 | 0.4910 | 0.5615 | 0.5175 |
| E0 | 0.2523 | 0.2220 | 0.3854 | 0.4555 | 0.3897 |
| E1 seed 17 | 0.2858 | 0.2531 | 0.4375 | 0.5079 | 0.4224 |
| E1 seed 29 | 0.2907 | 0.2580 | 0.4426 | 0.5148 | 0.4308 |
| E4 in-batch seed 17 | 0.3192 | 0.2778 | 0.4781 | 0.5601 | 0.4720 |
| E4 in-batch seed 29 | 0.3185 | 0.2761 | 0.4826 | 0.5648 | 0.4703 |
| E2 seed 17 | 0.2721 | 0.2411 | 0.4108 | 0.4833 | 0.4118 |
| E2 seed 29 | 0.2713 | 0.2398 | 0.4093 | 0.4805 | 0.4120 |
| E4 seed 17 | 0.3009 | 0.2616 | 0.4512 | 0.5313 | 0.4565 |
| E4 seed 29 | 0.3024 | 0.2648 | 0.4549 | 0.5346 | 0.4570 |

NDCG@10 by locale:

| Method | US English | Spanish | Japanese |
|---|---:|---:|---:|
| BM25 | 0.3378 | 0.4059 | 0.3611 |
| E0 | 0.3001 | 0.2771 | 0.0948 |
| E1 seed 17 | 0.3450 | 0.3111 | 0.0951 |
| E1 seed 29 | 0.3478 | 0.3192 | 0.1035 |
| E4 in-batch seed 17 | 0.3387 | 0.3951 | 0.2047 |
| E4 in-batch seed 29 | 0.3363 | 0.3887 | 0.2131 |
| E2 seed 17 | 0.3231 | 0.3001 | 0.1030 |
| E2 seed 29 | 0.3222 | 0.2983 | 0.1032 |
| E4 seed 17 | 0.3160 | 0.3784 | 0.1974 |
| E4 seed 29 | 0.3194 | 0.3720 | 0.1997 |

![Mean NDCG@10 by locale](full-e4-seeds-ndcg.svg)

## Paired differences

NDCG@10 differences with 95% paired bootstrap intervals over normalized query groups. The mean rows average each query's score over the two seeds before resampling queries.

| Comparison | Seed | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E4 in-batch minus E1 | 17 | +0.0335 [+0.0280, +0.0390] | −0.0063 [−0.0101, −0.0021] | +0.0841 [+0.0688, +0.0996] | +0.1096 [+0.0938, +0.1259] |
| E4 in-batch minus E1 | 29 | +0.0278 [+0.0225, +0.0329] | −0.0115 [−0.0151, −0.0078] | +0.0695 [+0.0548, +0.0854] | +0.1096 [+0.0939, +0.1250] |
| E4 in-batch minus E1 | mean | +0.0306 [+0.0255, +0.0356] | −0.0089 [−0.0120, −0.0057] | +0.0768 [+0.0624, +0.0919] | +0.1096 [+0.0941, +0.1253] |
| E4 minus E2 | 17 | +0.0288 [+0.0235, +0.0340] | −0.0070 [−0.0112, −0.0028] | +0.0783 [+0.0636, +0.0950] | +0.0944 [+0.0800, +0.1097] |
| E4 minus E2 | 29 | +0.0311 [+0.0258, +0.0364] | −0.0028 [−0.0069, +0.0013] | +0.0736 [+0.0582, +0.0902] | +0.0965 [+0.0819, +0.1116] |
| E4 minus E2 | mean | +0.0299 [+0.0250, +0.0350] | −0.0049 [−0.0084, −0.0013] | +0.0760 [+0.0617, +0.0922] | +0.0954 [+0.0814, +0.1101] |
| E4 in-batch minus E4 | 17 | +0.0184 [+0.0141, +0.0226] | +0.0227 [+0.0172, +0.0284] | +0.0167 [+0.0056, +0.0277] | +0.0073 [+0.0006, +0.0135] |
| E4 in-batch minus E4 | 29 | +0.0161 [+0.0114, +0.0209] | +0.0169 [+0.0115, +0.0226] | +0.0167 [+0.0048, +0.0286] | +0.0134 [+0.0051, +0.0214] |
| E4 in-batch minus E4 | mean | +0.0172 [+0.0131, +0.0212] | +0.0198 [+0.0148, +0.0250] | +0.0167 [+0.0063, +0.0269] | +0.0103 [+0.0039, +0.0165] |
| E4 in-batch minus BM25 | 17 | −0.0348 [−0.0438, −0.0256] | +0.0009 [−0.0095, +0.0116] | −0.0107 [−0.0340, +0.0121] | −0.1564 [−0.1774, −0.1360] |
| E4 in-batch minus BM25 | 29 | −0.0355 [−0.0443, −0.0265] | −0.0015 [−0.0122, +0.0092] | −0.0172 [−0.0407, +0.0057] | −0.1480 [−0.1700, −0.1274] |
| E4 in-batch minus BM25 | mean | −0.0352 [−0.0440, −0.0261] | −0.0003 [−0.0109, +0.0105] | −0.0139 [−0.0377, +0.0083] | −0.1522 [−0.1731, −0.1316] |
| E4 minus BM25 | 17 | −0.0532 [−0.0625, −0.0438] | −0.0218 [−0.0329, −0.0100] | −0.0274 [−0.0512, −0.0036] | −0.1637 [−0.1849, −0.1437] |
| E4 minus BM25 | 29 | −0.0516 [−0.0609, −0.0423] | −0.0184 [−0.0299, −0.0070] | −0.0339 [−0.0587, −0.0093] | −0.1614 [−0.1831, −0.1413] |
| E4 minus BM25 | mean | −0.0524 [−0.0616, −0.0432] | −0.0201 [−0.0313, −0.0087] | −0.0306 [−0.0548, −0.0069] | −0.1626 [−0.1836, −0.1426] |
| E4 in-batch minus E0 | 17 | +0.0670 [+0.0607, +0.0735] | +0.0386 [+0.0323, +0.0453] | +0.1181 [+0.0998, +0.1376] | +0.1099 [+0.0944, +0.1262] |
| E4 in-batch minus E0 | 29 | +0.0662 [+0.0597, +0.0728] | +0.0361 [+0.0294, +0.0431] | +0.1116 [+0.0933, +0.1309] | +0.1183 [+0.1016, +0.1347] |
| E4 in-batch minus E0 | mean | +0.0666 [+0.0604, +0.0730] | +0.0374 [+0.0312, +0.0441] | +0.1149 [+0.0966, +0.1341] | +0.1141 [+0.0980, +0.1301] |
| E4 minus E0 | 17 | +0.0486 [+0.0417, +0.0558] | +0.0159 [+0.0083, +0.0233] | +0.1014 [+0.0823, +0.1216] | +0.1026 [+0.0876, +0.1190] |
| E4 minus E0 | 29 | +0.0501 [+0.0435, +0.0571] | +0.0193 [+0.0116, +0.0268] | +0.0949 [+0.0756, +0.1156] | +0.1049 [+0.0901, +0.1211] |
| E4 minus E0 | mean | +0.0493 [+0.0428, +0.0563] | +0.0176 [+0.0102, +0.0249] | +0.0982 [+0.0792, +0.1184] | +0.1037 [+0.0890, +0.1195] |

Recall@100 differences:

| Comparison | Seed | All | US English | Spanish | Japanese |
|---|---|---|---|---|---|
| E4 in-batch minus E1 | 17 | +0.0521 [+0.0455, +0.0588] | −0.0103 [−0.0151, −0.0051] | +0.1157 [+0.0977, +0.1334] | +0.1841 [+0.1622, +0.2059] |
| E4 in-batch minus E1 | 29 | +0.0500 [+0.0436, +0.0563] | −0.0103 [−0.0148, −0.0058] | +0.1046 [+0.0887, +0.1202] | +0.1826 [+0.1625, +0.2032] |
| E4 in-batch minus E1 | mean | +0.0511 [+0.0448, +0.0572] | −0.0103 [−0.0140, −0.0062] | +0.1102 [+0.0936, +0.1259] | +0.1833 [+0.1634, +0.2034] |
| E4 minus E2 | 17 | +0.0479 [+0.0411, +0.0545] | −0.0100 [−0.0156, −0.0042] | +0.1114 [+0.0931, +0.1294] | +0.1669 [+0.1480, +0.1871] |
| E4 minus E2 | 29 | +0.0541 [+0.0473, +0.0611] | −0.0022 [−0.0080, +0.0037] | +0.1081 [+0.0898, +0.1264] | +0.1754 [+0.1564, +0.1967] |
| E4 minus E2 | mean | +0.0510 [+0.0446, +0.0572] | −0.0061 [−0.0108, −0.0011] | +0.1097 [+0.0922, +0.1270] | +0.1711 [+0.1524, +0.1913] |
| E4 in-batch minus E4 | 17 | +0.0288 [+0.0238, +0.0339] | +0.0379 [+0.0307, +0.0452] | +0.0203 [+0.0089, +0.0311] | +0.0092 [+0.0001, +0.0181] |
| E4 in-batch minus E4 | 29 | +0.0302 [+0.0248, +0.0357] | +0.0348 [+0.0277, +0.0423] | +0.0311 [+0.0186, +0.0428] | +0.0161 [+0.0059, +0.0263] |
| E4 in-batch minus E4 | mean | +0.0295 [+0.0249, +0.0341] | +0.0363 [+0.0298, +0.0428] | +0.0257 [+0.0149, +0.0358] | +0.0127 [+0.0044, +0.0211] |
| E4 in-batch minus BM25 | 17 | −0.0014 [−0.0125, +0.0096] | +0.0598 [+0.0466, +0.0737] | −0.0051 [−0.0297, +0.0203] | −0.1759 [−0.2000, −0.1524] |
| E4 in-batch minus BM25 | 29 | +0.0033 [−0.0077, +0.0142] | +0.0608 [+0.0474, +0.0746] | +0.0012 [−0.0240, +0.0263] | −0.1616 [−0.1857, −0.1372] |
| E4 in-batch minus BM25 | mean | +0.0009 [−0.0099, +0.0119] | +0.0603 [+0.0473, +0.0740] | −0.0020 [−0.0265, +0.0226] | −0.1688 [−0.1929, −0.1453] |
| E4 minus BM25 | 17 | −0.0303 [−0.0416, −0.0191] | +0.0220 [+0.0080, +0.0362] | −0.0254 [−0.0507, +0.0016] | −0.1852 [−0.2100, −0.1608] |
| E4 minus BM25 | 29 | −0.0269 [−0.0382, −0.0157] | +0.0260 [+0.0122, +0.0405] | −0.0298 [−0.0557, −0.0034] | −0.1777 [−0.2025, −0.1531] |
| E4 minus BM25 | mean | −0.0286 [−0.0398, −0.0175] | +0.0240 [+0.0105, +0.0381] | −0.0276 [−0.0528, −0.0010] | −0.1814 [−0.2060, −0.1577] |
| E4 in-batch minus E0 | 17 | +0.1046 [+0.0970, +0.1126] | +0.0593 [+0.0510, +0.0671] | +0.1689 [+0.1457, +0.1919] | +0.1865 [+0.1670, +0.2067] |
| E4 in-batch minus E0 | 29 | +0.1093 [+0.1015, +0.1176] | +0.0602 [+0.0516, +0.0691] | +0.1752 [+0.1525, +0.1993] | +0.2009 [+0.1821, +0.2216] |
| E4 in-batch minus E0 | mean | +0.1070 [+0.0994, +0.1148] | +0.0598 [+0.0514, +0.0678] | +0.1721 [+0.1494, +0.1954] | +0.1937 [+0.1750, +0.2138] |
| E4 minus E0 | 17 | +0.0758 [+0.0674, +0.0840] | +0.0214 [+0.0120, +0.0306] | +0.1486 [+0.1246, +0.1731] | +0.1773 [+0.1583, +0.1969] |
| E4 minus E0 | 29 | +0.0792 [+0.0710, +0.0878] | +0.0254 [+0.0162, +0.0346] | +0.1442 [+0.1195, +0.1687] | +0.1848 [+0.1653, +0.2051] |
| E4 minus E0 | mean | +0.0775 [+0.0695, +0.0858] | +0.0234 [+0.0143, +0.0321] | +0.1464 [+0.1226, +0.1704] | +0.1811 [+0.1620, +0.2007] |

Seed 29 minus seed 17, NDCG@10:

| Model | All | US English | Spanish | Japanese |
|---|---|---|---|---|
| E4 in-batch | −0.0008 [−0.0034, +0.0019] | −0.0024 [−0.0057, +0.0006] | −0.0064 [−0.0131, +0.0001] | +0.0084 [+0.0023, +0.0147] |
| E4 | +0.0015 [−0.0012, +0.0042] | +0.0034 [−0.0000, +0.0068] | −0.0064 [−0.0134, +0.0004] | +0.0023 [−0.0029, +0.0079] |

Consistent across both seeds:

- Both all-locale models improve on their English-only counterparts overall, in Spanish and in Japanese.
- E4 in-batch is below E1 in US English.
- E4 in-batch is above E4 overall and in every locale.
- BM25 leads both all-locale models overall and in Japanese on NDCG@10.
- E4 in-batch is not distinguishable from BM25 on NDCG@10 in US English or Spanish. Its Recall@100 is higher in US English and not distinguishable overall.

Different between seeds:

- E4's US English loss against E2 has an interval below zero with seed 17 only. The two-seed mean interval is also below zero.

The pinned encoder uses an English vocabulary, and 17% of Japanese validation query tokens map to its unknown token. This may limit what training can recover in Japanese. These runs do not isolate that effect.

The intervals describe variation across queries for these checkpoints. Two seeds are too few to estimate training-seed variance, and the intervals are not adjusted for multiple comparisons. Epoch selection used the same validation queries. All metrics are conditional on pooled judgments: with seed 29 in Japanese, 7.65 of E4 in-batch's top ten products were unjudged on average, compared with 6.05 for BM25.

## Failure counts

Queries with no judged Exact product in the top ten:

| Locale | Queries | BM25 | E0 | E1 seed 17 | E1 seed 29 | E4 in-batch seed 17 | E4 in-batch seed 29 | E4 seed 17 | E4 seed 29 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| US English | 2,089 | 639 | 673 | 573 | 555 | 594 | 600 | 651 | 640 |
| Spanish | 554 | 125 | 197 | 174 | 163 | 113 | 112 | 121 | 124 |
| Japanese | 722 | 203 | 531 | 542 | 521 | 358 | 348 | 365 | 360 |

## Seed 29 training

| Measurement | E4 in-batch | E4 |
|---|---:|---:|
| Validation NDCG@10 after epoch 1 | 0.3154 | **0.3024** |
| Validation NDCG@10 after epoch 2 | **0.3183** | 0.2966 |
| Validation NDCG@10 after epoch 3 | 0.3182 | not run |
| Median optimizer step | 0.223 s | 0.307 s |
| Validation pass, range | 396 to 410 s | 440 s |
| Training process time | 2,911 s | 2,427 s |
| Peak allocated GPU memory | 954 MiB | 1,187 MiB |

Bold marks the selected export. E4 in-batch selected its first epoch with seed 17 and its second with seed 29.

## Session and provenance

Both seed 29 models trained concurrently from commit `f3ffdf0` in one private Kaggle session, with one Tesla T4 each. The training code, configuration and data match seed 17, and the recorded run identities differ only in the seed. The session script took 3,019.9 s. Counting both accelerators, the 3,031.7 s session log corresponds to 1.68 GPU-hours.

Both downloaded archives matched their recorded SHA-256 digests. The tables come from a separate CPU evaluation of the restored exports with the same protocol and data hashes as the baselines. Its overall NDCG@10 agrees with the Kaggle validation within 0.0003 for both models. Interval data is in [full-e4-seeds-bootstrap.json](full-e4-seeds-bootstrap.json).

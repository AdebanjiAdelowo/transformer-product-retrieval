# Full-catalog index check

This check covers the served index for the seed 17 final model (E4 in-batch). It compares served results with the saved test rankings and calculates no new retrieval scores.

## Build

| Item | Value |
| --- | --- |
| Products | 883,500: 482,016 US English, 167,730 Spanish, 233,754 Japanese |
| Index | FAISS `IndexFlatIP`, exact search, 384 dimensions |
| Bundle size | 1.4 GB |
| CPU time | 3,086 s (2,522 s user, 563 s system), one thread |
| Build peak RSS | 1.46 GB |
| Model SHA-256 | `02a6d05b60033fd1b48ee6baa09d5987c540ec95fcf9b083fc16d556148fc236` |
| Bundle version | `8eaf1b6ebda2f46237265ff2307cd83b3558b05006f0db2a15f41059f5985aa1` |

The build ran on an Apple Silicon Mac. Elapsed time was 14,936 s because the Mac slept during the run, so it does not measure build speed. With the default thread count, a build on a 6,144-product sample crashed with a segmentation fault on this machine. The same build passed with `OMP_NUM_THREADS=1`.

## Served results

The server verified the bundle checksums and loaded all three locales. For 200 test queries per locale, sampled with seed 2026, the top ten served products were compared with the saved test rankings. The comparison requested 100 products per query so that ties could be identified. Latency was measured separately on the same queries with ten products requested.

| Locale | Same products and order | Different only among tied scores | Median latency | p95 latency |
| --- | ---: | ---: | ---: | ---: |
| US English | 177 | 23 | 17.7 ms | 22.0 ms |
| Spanish | 181 | 19 | 9.5 ms | 10.8 ms |
| Japanese | 136 | 64 | 11.6 ms | 15.8 ms |

Latency covers sequential local HTTP requests from one client. It does not measure concurrent load. Server memory was about 1.65 GB RSS after these requests.

## Japanese queries that lose all their text

The encoder's English vocabulary replaces some Japanese words with one unknown token. When a whole query becomes unknown tokens, the encoder cannot distinguish it from other such text. For example, `ワイヤレスイヤホン` (wireless earphones) returns unrelated books with a score of 1.000, because their text also becomes a single unknown token. A high score is therefore not evidence of a good match.

| Japanese text | Total | Entirely unknown | At least one unknown token |
| --- | ---: | ---: | ---: |
| Validation queries | 722 | 37 (5.1%) | 422 (58.4%) |
| Test queries | 3,122 | 195 (6.2%) | 1,889 (60.5%) |
| Products | 233,754 | 413 (0.2%) | Not counted |

In the 200-query Japanese sample, seven queries returned 100 products all tied at 1.000, so their order is arbitrary. This affects only part of the Japanese gap to BM25, and its share was not measured. Fixing it requires an encoder with Japanese vocabulary.

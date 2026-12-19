# Kaggle T4 pilot evidence

The private pilot used one visible Tesla T4 within a dual-T4 allocation. Both accelerators count toward the budget. The training code came from `6a014d2`, and the mount fix from `be17fbb`. Both phases used E2, seed 17, the locked CUDA 12.6 environment, and verified train/validation inputs. The held-out test judgments were retained locally.

| Measurement | Observed value |
|---|---:|
| Training pairs per epoch | 163,073 |
| Optimizer steps per epoch | 1,275 |
| Uninterrupted control steps | 40 |
| Median optimizer step after warmup | 0.2213 s |
| Peak allocated accelerator memory | 981.3 MiB |
| Maximum sampled host RSS during control | 2,082.1 MiB |
| First successful session script wall time | 144.5 s |

The [control log](pilot-control.jsonl) and [loss plot](pilot-training-loss.svg) cover only the first 40 optimizer steps. They capture a one-seed pilot before epoch validation. A three-epoch E2 run would spend about 14.1 wall-clock minutes on optimizer steps alone at the observed median. Full cost also includes environment setup, initialization, validation, checkpointing and the dual-T4 allocation.

The 20-step archive was downloaded and checked against its recorded SHA-256. A local restore exported a safetensors model, and a fresh CPU process loaded it and generated a 384-dimensional embedding. The export is a provisional pilot checkpoint before best-model selection.

The first Kaggle attempt failed before training because Kaggle expanded the uploaded ZIP files into directories. The corrected runner verified the mounted files against their SHA-256 manifest. The failure increased the reported account usage by about 0.01 GPU-hours. Each remaining session was capped at 420 seconds.

## Cross-session recovery

The separate Kaggle session verified the archive digest, resumed the 20-step checkpoint, and matched the uninterrupted control after optimizer step 40. The equality check covered model tensors, optimizer, scheduler, AMP scaler, CPU and CUDA RNG state, and training progress. See [recovery evidence](pilot-recovery.json).

Full-catalog FP32 validation then exceeded the 287.85 seconds left in that phase. The timeout leaves a validation-duration lower bound and no completed metrics from that invocation. A separately approved sample-based timing probe estimates validation cost without additional training.

## Validation cost profile

The probe ran on one visible T4. It embedded 8,192 sampled products per locale (sample seed 2026) and ranked 160 sampled validation queries per locale against a full-width matrix. Times were scaled linearly to the full catalog and query counts.

| Locale | Products | Validation queries | Projected embedding | Projected ranking |
|---|---:|---:|---:|---:|
| es | 123,113 | 554 | 76.3 s | 1.2 s |
| jp | 171,334 | 722 | 110.4 s | 2.1 s |
| us | 351,867 | 2,089 | 172.4 s | 11.3 s |
| **Total** | **646,314** | **3,365** | **359.0 s** | **14.6 s** |

One full validation pass is projected at 373.6 s, excluding the probe's 11.2 s of setup. This is consistent with the 287.85 s lower bound from the timed-out pass. It is an extrapolation from one sample per locale, and no full T4 validation pass has completed.

## Full-training budget estimate

These figures use the formula in `scripts/pilot_evidence.py`, with validation after each of three epochs, both allocated T4s counted, and a 25% contingency for checkpointing, transfer and step-time variation.

| Quantity | Estimate |
|---|---:|
| Initialization | 16.5 s |
| Optimizer steps, three epochs | 846.5 s |
| Validation, three passes | 1,120.8 s |
| Wall time per E2 run | 33.1 min |
| GPU-hours per run, before contingency | 1.10 |
| GPU-hours per run, with contingency | 1.38 |
| Pilot GPU-hours already used | about 0.38 |

Pilot usage is derived from the final log timestamps of the three sessions (661.1 s in total, counted for two GPUs) plus the 0.01 GPU-hours from the failed first attempt. Kaggle's account usage is authoritative and may differ.

| Full runs | Total GPU-hours, including pilot | Within the 8-hour budget |
|---:|---:|---|
| 2 (E1 and E2, one seed) | 3.13 | Yes |
| 4 (E1 and E2, two seeds) | 5.89 | Yes |
| 5 | 7.27 | Yes |
| 6 (E1 and E2, three seeds) | 8.64 | No |

The totals assume that E1 costs the same as E2, since E1 has not been timed. They exclude per-session environment setup, E3, E4 and test evaluation. Early stopping could reduce the cost. Full experiments remain pending explicit approval.

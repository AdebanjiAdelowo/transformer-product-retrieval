# Kaggle T4 pilot evidence

The private pilot used one visible Tesla T4 within a dual-T4 allocation. Both accelerators count toward the budget. The training code came from `a2bfe74`, and the mount fix from `0055933`. Both phases used E2, seed 17, the locked CUDA 12.6 environment, and verified train/validation inputs. The held-out test judgments were retained locally.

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

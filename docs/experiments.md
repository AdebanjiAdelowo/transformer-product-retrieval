# Experiment protocol and acceptance gates

| Milestone | GO evidence | NO-GO action |
|---|---|---|
| CPU pipeline | Locked lint and offline fixture checks pass. Recovery reproduces uninterrupted training on CPU. | Fix failures before CUDA. |
| ESCI intake | Pinned file hashes and official counts match. Query split audit and real-data validation benchmark complete. | Inspect release or split discrepancies before training. |
| T4 pilot | CUDA FP16 training runs within 30 minutes. Resource and latency evidence permit an estimate. A fresh process restores an archived run and matches the control. | Retain failed logs, diagnose, and request approval for material changes. |
| Full experiments | Present estimated T4-hours for all approved seeds and scenarios, including validation, artifact export, and pilot. Obtain explicit approval, staying within the initial eight-hour total. | Leave full experiments pending. |
| Research release | Frozen held-out metrics, confidence intervals, figures, failure analysis, model export, and clean model/index reloading. | Publish only with authorization and clearly disclose missing evidence. |

## Workload and model selection

Start with seeds 17, 29 and 43 for E1 and E2 if the budget allows. Prioritize a paired E1/E2 run before secondary seeds and ablations. Document any one-seed limitation explicitly. Use validation NDCG@10 for early stopping and freeze model selection before running the test benchmark. For E4, compare English-only vs all-locale fine-tuning with the same encoder. An optional multilingual checkpoint comparison requires revision pinning, a license review and an incremental GPU estimate.

Record source revision, Python and torch versions, T4 SKU and driver, data/config hashes, seed, examples per epoch, wall time and peak allocated GPU memory. Time preprocessing, model download and initialization, validation indexing/ranking, and archive export separately from average optimizer step time. Estimate total using observed median step time after warmup, expected steps per epoch, full validation overhead, startup and checkpoint cost. Add a contingency and include previous pilot/recovery time. Multiply by accelerator count where a Kaggle session allocates two GPUs.

## Kaggle pilot

The Kaggle T4 accelerator allocates two GPUs. The scripts use one visible GPU, with both GPUs counted against the budget. Cap each of the two server-side sessions at 450 seconds, for a combined maximum of 30 accelerator-minutes. Stage the official release's LICENSE and NOTICE beside the pilot archives. The staging script includes a committed source snapshot and the verified train and validation inputs. The official test judgments stay local.

```bash
uv run --no-sync python scripts/stage_kaggle_pilot.py data/esci runs/kaggle-staging \
  --owner "$KAGGLE_USERNAME" --esci-license data/raw/LICENSE --esci-notice data/raw/NOTICE
kaggle datasets create -p runs/kaggle-staging/input --keep-tabular
kaggle datasets status "$KAGGLE_USERNAME/esci-retrieval-pilot-inputs"
kaggle kernels push -p runs/kaggle-staging/cut --accelerator NvidiaTeslaT4 --timeout 450
```

The first session saves a checksummed 20-step checkpoint and a 40-step uninterrupted control. Wait for successful completion and confirm the archive is available before launching the second session. It mounts the first session's outputs, verifies the archive SHA-256, restores the training state, runs another 20 steps, and compares parameters, optimizer, RNG, scaler and scheduler state against the control. It then measures the validation build and retrieval time if the phase deadline permits.

```bash
kaggle kernels status "$KAGGLE_USERNAME/esci-retrieval-pilot-cut"
kaggle kernels push -p runs/kaggle-staging/resume --accelerator NvidiaTeslaT4 --timeout 450
kaggle kernels status "$KAGGLE_USERNAME/esci-retrieval-pilot-resume"
```

If either session fails or times out, preserve the available evidence and account for its GPU allocation before any retry. A short training probe alone gives a step-time estimate. Include measured validation cost before projecting full-training cost. Use `scripts/pilot_evidence.py CONTROL RECOVERED` to recheck exported states. Add `--validation-seconds`, `--candidate-runs`, `--gpu-count` and `--pilot-gpu-hours` to estimate the full workload.

When full validation exceeds the pilot deadline, the staged `profile` kernel can measure sampled embeddings and full-width ranking to estimate validation cost. Use it only within the approved remaining pilot budget. Report the sample sizes, projected time and the full-pass lower bound together.

```bash
kaggle kernels push -p runs/kaggle-staging/profile --accelerator NvidiaTeslaT4 --timeout 270
```

## Full experiment commands

Run only after completing the budget gate. Omit the pilot step/time caps. Select exports via `best.json`; report every retained seed and dataset failure.

```bash
uv run --no-sync python -m product_retrieval train data/esci runs/e2-seed17 --experiment E2 --seed 17 --device cuda
uv run --no-sync python -m product_retrieval evaluate data/esci runs/e2-test.json \
  --method dense --split test --device cuda --model runs/e2-seed17/model-epoch-0
```

The Kaggle runner trains E1 and E2 concurrently, with one T4 each, since the session allocates both. This project counts both accelerators against its GPU-hour budget. Kaggle's reported quota usage tracks session time. The runner stops itself after 3,300 seconds, and the 3,600-second platform cap limits the session to 2.0 GPU-hours. Training pauses with a resumable checkpoint if too little time remains for a final validation pass. The runner works in a temporary `retrieval-full-*` folder and prints its path. It deletes the folder once every exported archive passes its checksums, and keeps it if the run fails or is interrupted.

```bash
uv run --no-sync python scripts/stage_kaggle_full.py runs/kaggle-full-seed17 --owner "$KAGGLE_USERNAME"
kaggle kernels push -p runs/kaggle-full-seed17 --accelerator NvidiaTeslaT4 --timeout 3600
```

Use `--seed` and `--limit-seconds` to stage another seed or a shorter session, and keep the platform `--timeout` at least 180 seconds above the script limit. The seed 29 session uses a 2,700-second script limit and a 2,880-second platform cap, for at most 1.6 GPU-hours.

## E4 cost estimate

E4 trains with hard negatives on all three locales. Pair counts come from the prepared training split. Step time comes from a linear fit of the four measured E1 and E2 runs against padded token and text counts. Reapplied to those runs, the fit gives epoch times from 4% below to 1% above the measured values.

| Quantity | E2 (measured) | E4 (projected) |
|---|---:|---:|
| Training pairs | 163,073 | 306,805 |
| Optimizer steps per epoch | 1,275 | 2,397 |
| Padded tokens per step | about 14,900 | about 21,600 |
| Training time per epoch | 303 to 309 s | 656 to 834 s |
| Validation pass | 395 to 404 s | about 400 s |

The E4 pairs are 163,073 US English, 86,682 Japanese and 57,050 Spanish. The upper training time assumes that step time grows in proportion to tokens, since E4 batches are larger than any measured. The seed 17 and 29 sessions spent about 80 s outside the longer training process.

| Session outcome | Wall time | GPU-hours, both T4s counted |
|---|---:|---:|
| Stops after two epochs | 38 to 43 min | 1.3 to 1.5 |
| Runs three epochs | 55 to 64 min | 1.8 to 2.2 |
| Proposed cap (4,200 s script, 4,380 s platform) | 73 min | 2.43 |

The second T4 is allocated either way, so a second all-locale model can train in the same session without raising the cap. Previous sessions used about 2.7 GPU-hours, so a capped E4 session would bring the total to at most about 5.1 of 8.

The approved session pairs E4 with `E4_in_batch`, which applies the E1 objective to all three locales. Each model then has an English-only counterpart with the same negatives: E2 for E4, and E1 for `E4_in_batch`. Adding this configuration changes the recorded configuration hash; the earlier experiment definitions and training settings are unchanged.

The unrun E3 definitions, random negatives and a half-data hard-negative ablation, were later removed from the configuration. This changes the configuration hash again. Recorded runs keep the hash of the file they used, and the remaining experiment definitions are unchanged.

```bash
uv run --no-sync python scripts/stage_kaggle_full.py runs/kaggle-full-e4-seed17 \
  --owner "$KAGGLE_USERNAME" --experiments E4 E4_in_batch --limit-seconds 4200
kaggle kernels push -p runs/kaggle-full-e4-seed17 --accelerator NvidiaTeslaT4 --timeout 4380
```

Both runs stopped after two epochs. The session used 1.32 GPU-hours, within the two-epoch projection. The seed 29 session used 1.68 GPU-hours, because E4 in-batch ran for three epochs. See the [all-locale report](evidence/full-e4-seeds.md).

**Tokenizer limit.** The pinned encoder uses an English vocabulary. In Japanese, 17% of validation query tokens and 19% of product tokens (20,000 sampled products) map to the unknown token; 58% of queries contain at least one, and 5% contain nothing else. One US English query contains only unknown tokens, and no Spanish query contains any. E4 can measure the effect of training language, but it cannot recover this lost text.

Checkpoints are saved at optimizer-step boundaries and contain model, optimizer, RNG, scheduler and scaler state. Resume validates hashes and run identity. Only restore trusted archives and checkpoints.

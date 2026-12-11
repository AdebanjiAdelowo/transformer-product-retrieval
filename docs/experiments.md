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

Use a private GPU session with a single visible T4 where available and mount verified prepared data. Stage dependencies and the pinned model snapshot before starting the timer where the platform allows. Check driver compatibility with the locked CUDA 12.6 build using `nvidia-smi` and `torch.cuda.get_device_capability()`. Reserve time for archive export and use an outer wall-clock limit, since a cooperative training deadline only takes effect between optimizer steps. The commands below are the training and restore entry points for the pilot. Use different run directories for separate sessions.

```bash
export CUDA_VISIBLE_DEVICES=0
uv sync --locked --extra dense --extra cuda --python 3.12
timeout 8m uv run --no-sync python -m product_retrieval train data/esci runs/pilot-cut \
  --experiment E2 --seed 17 --device cuda --max-steps 20 --max-seconds 360
uv run --no-sync python -m product_retrieval pack runs/pilot-cut runs/pilot-cut.zip
```

Transfer the archive through private storage and verify a separately recorded archive SHA-256 after transfer. Restore it in a fresh session with matching inputs and run 20 more steps. Use the same config and seed in a 40-step uninterrupted control. Compare the epoch/step, scheduler state, validation or probe retrieval metrics, and exact parameter tensors where deterministic CUDA operations permit. Report any mismatch and keep the full-training gate closed.

```bash
uv run --no-sync python -m product_retrieval restore runs/pilot-cut.zip runs/pilot-resume
timeout 8m uv run --no-sync python -m product_retrieval train data/esci runs/pilot-resume \
  --experiment E2 --seed 17 --device cuda --resume --max-steps 20 --max-seconds 360
timeout 8m uv run --no-sync python -m product_retrieval train data/esci runs/pilot-control \
  --experiment E2 --seed 17 --device cuda --max-steps 40 --max-seconds 360
```

Total pilot GPU allocation, including startup and artifact transfers, must remain within 30 minutes. Use a single shared deadline across pilot sessions. If the measured throughput makes the control or export infeasible in the remaining time, stop and retain the evidence. Step-targeted pilot runs do not establish full validation cost. Time a bounded independent validation probe and account for candidate count, sequence length, and query count when extrapolating.

## Full experiment commands

Run only after completing the budget gate. Omit the pilot step/time caps. Select exports via `best.json`; report every retained seed and dataset failure.

```bash
uv run --no-sync python -m product_retrieval train data/esci runs/e2-seed17 --experiment E2 --seed 17 --device cuda
uv run --no-sync python -m product_retrieval evaluate data/esci runs/e2-test.json \
  --method dense --split test --device cuda --model runs/e2-seed17/model-epoch-0
```

Checkpoints are saved at optimizer-step boundaries and contain model, optimizer, RNG, scheduler and scaler state. Resume validates hashes and run identity. Only restore trusted archives and checkpoints.

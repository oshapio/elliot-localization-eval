# 0019 — Prior pre-RL Elliot local7145 on the same routine850 requests

Status: archived routine850 predictions recovered and request identity verified. No new GPU inference submitted. Current canonical CPU rescoring completed0:0 at2026-12-04T12:25Z; family values match the archived results. Full JSON parity inspection remains pending SSH renewal. The originally prepared fresh-inference command below was not executed.

- Model: historical worker-safe run093 local7145, HF export60043667 at `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/cache/eval-hf-exports/60043667`. Its own tokenizer, processor and model assets remain unchanged. The earlier smoke0004 verified its extended spatial vocabulary; recheck before submission.
- Config: [0019-prior-elliot7145-routine850.json](inputs/0019-prior-elliot7145-routine850.json). Compared with native step1000, only name, model path and required output format differ. Generation remains greedy,4096output tokens, repetition1.05, TP1,16K context,4MP cap, min pixels65536,max_num_seqs64,batch64,four GPU replicas.
- Manifest: `manifests/benchmark_850_v4.jsonl`,850queries/22groups, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Protocol: canonical elliot-loc tasks with the old model’s `mixed_special_xyxy_grouped_all_instances_v2` response instructions and decoder. It retains atomic coordinate tokens until decoding, then converts0–1000 xyxy/xy coordinates to original-image pixels. GUI boxes become centers only at scoring. Do not send this checkpoint through the strict ordinary-number decoder.
- Comparator: native campaign step1000/run0017 and eventual step5000/run0016. Same requests, GT, scorer and generation limits; tokenizer/prompt/output-format differences are required model contracts and must remain explicit. This is a practical checkpoint comparison, not a controlled ablation of training data/optimizer/lineage or training duration.
- Existing evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; no adapter/decoder/scorer implementation changes. Actual launcher checkout revision will be recorded at submission.
- Runtime: same isolated evaluator Python as runs0015–0018 (torch2.11.0+cu129,vLLM0.24.0+cu129,transformers5.12.1). Reuse the compiled FasterEvaluate binary from the existing canonical worktree; heavy artifacts stay on Leonardo.

## Why the existing full predictions cannot substitute for this run

The historical full result is at `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/full/worker-safe-v006-59984237-v5-final-step7145`.
Its scores match validation SHA256 `e432a891a6aff1ecbd2bedbac9909cc064e62bfcb0067dcd51b298057f01c2b8`:228133samples,44groups,zero scorer errors. Prediction file SHA256 is `e77818481b8aee0e53f44361a747b913acd0b217ace008ced43c05d971d8e3f5`.

Read-only audit normalized the old `:qNNNN` suffix only to look for candidate source rows, then compared dataset/task/protocol/image/categories and GT (instance order ignored; numeric values rounded to1e-6 for comparison; masks preserved). All850base IDs exist, but only739requests match exactly, with no ambiguous exact matches. The other111differ in requested labels and/or GT; for example OCR and pointing queries use different request grouping. No predictions were selected, combined or rescored from that incomplete match. Fresh inference on the exact850manifest avoids hiding those differences.

## Preflight and launch

Before submission: verify model shards/assets exist, the tokenizer still has1001distinct atomic coordinate tokens, current decoder reproduces the saved seven-query smoke outputs, and no existing job/output belongs to this run. Commit/push the config and command before GPU execution.

The selected worktree must be a clean committed/pushed Git revision; record its actual hash and do not mutate it during evaluation.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-prior-comparison
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0019-prior-elliot7145-routine850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0019-prior-elliot7145-routine850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --job-name=elliot-prior0019 --time=02:00:00 \
 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" \
 orchestration/vllm_benchmark.sbatch
```

The existing batch script validates plugin/scorer imports, runs exactly four shards, merges with exact manifest-ID coverage checks and scores automatically. Output: `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0019-prior-elliot7145-routine850/{predictions.jsonl,scores/scores.json,logs/}`.

Actual job, runtime, parse coverage, caps, errors and scores remain pending. Keep empty/capped/error rows in the evaluation; do not relabel outputs or change prompts after observing scores.

Preflight correction: an initial auxiliary image check incorrectly joined historical `image_path` values under EvalData, which fails for ScreenSpot stored in a separate directory. Inference uses the manifest’s explicit `image_file` paths. Check those exact paths; do not rewrite the manifest, relocate images or change the evaluator. Historical seven-query decoder parity uses the same resolved image locations. No GPU job had been submitted when this check failed.

## Recovered routine850 results — avoids redundant GPU inference

The full-suite mismatch above does not apply to the separately archived routine850 results. Found29 routine checkpoints at evaluations/auto/worker-safe-v006-59984237-v5/step_*/scores/scores.json, steps250 through7000 every250, plus7145. For all29, validation reports850 samples/zero errors, manifest SHA matches today’s76d50a..., score hash matches validation, and all850 saved requests match current IDs, dataset/task/protocol/image/categories/GT exactly. Predictions can be in either predictions.jsonl or predictions/predictions.jsonl. No answers combined or relabelled.

[Archived curve and per-checkpoint provenance](../results/worker-safe-v006-curve.json). These are historical scores, not yet proof of parity with the current scorer. Old atomic-token prompts/decoder differ intentionally from the new ordinary-number model contract. Same requests do not make the training recipes a controlled ablation.

Before any further GPU inference, rescore the existing7145 predictions unchanged through this repository:

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-checkpoint-curve
/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python evaluator/score.py \
 --predictions /leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/auto/worker-safe-v006-59984237-v5/step_0007145/predictions.jsonl \
 --eval-data /leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData \
 --output-dir /leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0019-prior-elliot7145-routine850/scores
```

This is CPU scoring only. Preserve historical predictions and scores. Record actual revision and compare all family/group metrics before calling scorer parity verified.

CPU rescore completed0:0 through evaluator checkout0e98658, same scorer code as0017. Output reports850 samples/22 groups. Family metrics match archived7145 exactly: detection0.6595357127302188, dense0.32536563687249387, layout0.5726613897795196, GUI0.66, OCR0.6347732752399906, pointing0.6858593743126474, referring0.8729481481481481. Full per-group JSON equality remains to be inspected; do not extend family equality to uninspected diagnostics.

Model preflight independently passed: all850 actual image_file paths exist, all7 saved old-smoke decoded predictions reproduced,1001 atomic token IDs248077–249077 verified,761 indexed tensors and three model-shard hashes recorded in OUTPUT_DIR/PREFLIGHT.json. No fresh GPU inference is needed or submitted.

SSH certificate expired2026-12-04T12:25:24Z after the CPU rescore. Running Slurm jobs are independent; remote observation and new evaluation submissions require renewal. The attempted intermediate-evaluation submission failed at SSH authentication before any remote command ran; no evaluation job ID was returned.

## Historical checkpoint progression

Archived family primary metrics ×100; each family has its own metric. The full29-point curve is in the linked JSON. These are local steps in the last worker-safe stage, after earlier localization training; step0 was not recovered here.

| Old local step | Detection | Dense | Layout | GUI | OCR | Pointing | Referring |
|---|---:|---:|---:|---:|---:|---:|---:|
| 250 | 65.56 | 31.32 | 56.69 | 63.00 | 63.63 | 69.28 | 86.44 |
| 1000 | 64.79 | 31.56 | 56.08 | 64.00 | 63.95 | 69.39 | 88.76 |
| 2000 | 65.20 | 34.59 | 56.14 | 61.00 | 65.23 | 68.49 | 86.01 |
| 3000 | 65.09 | 33.93 | 55.25 | 63.00 | 64.02 | 68.88 | 87.81 |
| 4000 | 65.24 | 35.24 | 56.92 | 65.00 | 64.40 | 70.34 | 86.60 |
| 5000 | 64.74 | 34.00 | 57.68 | 65.00 | 64.62 | 68.96 | 85.55 |
| 6000 | 66.21 | 33.10 | 56.38 | 64.00 | 64.43 | 69.21 | 85.57 |
| 7000 | 64.85 | 31.24 | 56.40 | 67.00 | 63.92 | 70.49 | 85.95 |
| 7145 | 65.95 | 32.54 | 57.27 | 66.00 | 63.48 | 68.59 | 87.29 |

This final historical stage starts strong by step250 and has small, non-monotonic changes afterward. Do not describe it as a fresh-base learning curve. The new original25k campaign begins from a generalist model with a different output contract, trains all modules, and consumes32 packed rows/update versus260 in the old stage. At5000 new updates it consumes160000 rows; old7145 consumed1857700 rows in this stage alone. No claim that these row counts equal identical token budgets or source-example counts.

Post-renewal parity inspection: all family and group metrics match the historical scores exactly. Full JSON differs only because the current scorer adds `invalid_target_dimensions` diagnostics to each of22 groups; no metric values differ. Retain the current scores rather than claiming byte-identical JSON. No new GPU inference submitted.

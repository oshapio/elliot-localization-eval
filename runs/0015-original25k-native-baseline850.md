# 0015 — original25k-native-baseline850

Status: COMPLETED, job **66128074**, Slurm `0:0`, elapsed `00:09:15`, executed checkout `2af8d0d`. Matched native-number routine850 comparison; no accuracy claim yet.

- Model: `/leonardo_scratch/large/userexternal/auselis0/elliot-sft-recovery/models/sft25k/acde5302988caa102c2ec489c84c9712b341dc86`. Original generalist25k, before any localization updates.
- Tokenizer: original25k unextended 248077 vocabulary; processor assets from the same base.
- Config: [0015-original25k-native-baseline850.json](inputs/0015-original25k-native-baseline850.json).
- Manifest: `manifests/benchmark_850_v4.jsonl`, 850 queries, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Prompt/decoder: explicit `native_xyxy_grouped_all_instances_v1`; ordinary integer 0–1000 xyxy boxes / xy points, all instances grouped by label; converted to original image pixels. Historical FindIt-native outputs are not passed through this decoder.
- Generation: greedy, 4096 new tokens, repetition penalty 1.05, TP1, 4MP image cap, 16K context; four GPU replicas.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; actual launcher checkout revision captured with submission. Same code and query manifest for both models.
- Output: `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0015-original25k-native-baseline850`; predictions, validation and scores use existing evaluator orchestration.
- This comparison measures a new native-number protocol and bounded 104-view/FindIt recipe, not an exact replay of historical atomic-coordinate checkpoints.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-native-comparison
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0015-original25k-native-baseline850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0015-original25k-native-baseline850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --job-name=elliot-native0015 --time=02:00:00 \
 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" \
 orchestration/vllm_benchmark.sbatch
```

Coverage: 850/850 predictions, 22 dataset/protocol groups, zero evaluator errors, 56/850 nonempty decoded predictions. Most original25k responses do not follow the newly requested localization format; these are results for this explicit native-number contract, not historical best-localizer scores. Check jobs and existing output before submission.

## Actual baseline scores

| Dataset/protocol | Primary score (%) | Nonempty / queries |
|---|---:|---:|
| box/COCO | 0.0000 | 0 / 50 |
| box/Dense200 | 0.1636 | 8 / 50 |
| box/DocLayNet | 0.3138 | 19 / 50 |
| box/HierText | 0.1000 | 3 / 50 |
| box/HumanRef | 0.0000 | 0 / 50 |
| box/IC15 | 0.6000 | 1 / 50 |
| box/LVIS | 0.0000 | 1 / 50 |
| box/M6Doc | 0.4242 | 14 / 50 |
| box/RefCOCOg_test | 2.0000 | 1 / 50 |
| box/RefCOCOg_val | 0.0000 | 0 / 50 |
| box/SROIE | 0.0000 | 5 / 50 |
| box/TotalText | 0.0000 | 0 / 50 |
| box/VisDrone | 0.0000 | 0 / 50 |
| gui/screenspot_v2 | 0.0000 | 0 / 50 |
| gui/sspro | 0.0000 | 3 / 50 |
| point/COCO | 0.0000 | 0 / 15 |
| point/Dense200 | 0.0000 | 0 / 15 |
| point/HumanRef | 0.0000 | 0 / 15 |
| point/LVIS | 0.0000 | 0 / 15 |
| point/RefCOCOg_test | 0.0000 | 0 / 10 |
| point/RefCOCOg_val | 0.0000 | 1 / 15 |
| point/VisDrone | 0.0000 | 0 / 15 |

Canonical result: `scores/scores.json` in the output directory above. Inference used four A100 GPUs; 9m15s elapsed is approximately 0.617 allocated GPU-hours including startup.

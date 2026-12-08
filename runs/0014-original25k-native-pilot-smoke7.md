# 0014 — Original25k native-number full-FT pilot: smoke7

Status: COMPLETED, job **66127525**, Slurm `0:0`, seven predictions and all seven groups scored. Training pilot 66125994 completed 20 updates (Slurm 0:0). Export job 66126647 passed validation: 761 finite tensors, matching shapes and identical tokenizer/processor assets. Four of seven responses decoded to nonempty geometry; all seven primary scores are zero. Three responses did not follow the requested geometry/JSON format. This tiny 20-update repeated-COCO pilot establishes execution/export/scoring compatibility only, and is not evidence of localization quality. The initial pilot 66125535 failed during precompile before any updates. This evaluation is a compatibility check, not an accuracy claim or the final full-suite evaluation.

- Training repository: private `oshapio/jupiter-based-vlm-training`, branch `feat/localization-full-ft-native`, executed revision `5f660f10aae4f1ee035da3ef460bdfffa31bbc48`.
- Model: original generalist25k initialized afresh, all components trainable, Muon, ordinary numeric coordinate answers. Planned source DCP: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-smokes/native-fullft-pilot-0005-v002/checkpoints/checkpoint-step-20`.
- Export: training repository's `utils/dcp_to_hf.py`, with the nested image-processor asset fix, into the model path in [the config](inputs/0014-original25k-native-pilot.json). Export and tokenizer/processor identity validation passed.
- Tokenizer: original25k's unextended vocabulary (248077 tokens); training processor combines native Qwen processor configuration with that exact tokenizer. Shared generic-tokenizer IDs were checked; seven original-only tokens are preserved. No atomic coordinate vocabulary extension.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; this record/config will be committed and pushed before submission.
- Manifest: `manifests/smoke_manifest_7_v1.jsonl`, SHA256 `0ecb79959cf9e38e869781bcab9a1e3f2d879e4a35d9ba362b2a9c8acebb09ca`, 7 queries / 7 groups.
- Protocol: `elliot-loc` with `native_xyxy_grouped_all_instances_v1`. Group all instances under labels, xyxy boxes / xy points, ordinary numeric coordinates 0–1000 converted to original pixels. Special coordinate tokens and legacy grouped text are rejected in this explicit native mode. FindIt is not routed through this decoder.
- Generation: greedy, 4096-token cap, no retry, repetition penalty 1.05, TP1, 16K context, 4MP cap. Native training row packing may select other formats, while this smoke explicitly requests grouped xyxy/xy JSON.
- Environment: `/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python`; scorer and plugin revisions/asset hashes will be captured by the existing orchestration verification.
- Output: `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0014-original25k-native-pilot-smoke7`.

## Prepared command — do not submit before a complete verified export

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0014-original25k-native-pilot.json"
export MANIFEST="$PWD/manifests/smoke_manifest_7_v1.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0014-original25k-native-pilot-smoke7
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=1 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=0ecb79959cf9e38e869781bcab9a1e3f2d879e4a35d9ba362b2a9c8acebb09ca
export EXPECTED_GROUP_COUNT=7
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --account=EUHPC_E07_125 --partition=boost_usr_prod \
  --qos=boost_qos_dbg --job-name=elliot-native0014 --nodes=1 \
  --ntasks=1 --ntasks-per-node=1 --gpus-per-task=1 --cpus-per-task=8 \
  --time=00:20:00 --output="$OUTPUT_DIR/logs/%x-%j.out" \
  --error="$OUTPUT_DIR/logs/%x-%j.err" orchestration/vllm_benchmark.sbatch
```

Job IDs, raw predictions, decoded geometry, scores and final validation are pending. Inspect jobs/output before submission; do not duplicate this evaluation.

Artifacts: `predictions.jsonl`, `shard_0.jsonl`, `scores/scores.json` beneath the output directory above. Raw `[[580,492,998,731]]` for a 500×364 image decoded to `[290,179.088,499,266.084]`, confirming the requested 0–1000 to original-pixel scaling. Strict native mode rejected legacy grouped text and box answers to point queries.

# 0022 — Native campaign step4000 learning-curve evaluation

Status: export SUBMITTED **66173865** at2026-12-04T12:20Z; evaluation SUBMITTED **66174902**. Same main training66137968 as run0017; no new training.

- Checkpoint: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/checkpoints/checkpoint-step-4000`. Require its CHECKPOINT4000_VERIFIED.json, all32 loader states and DCP shards, completed save and resumed updates before export.
- Export: unchanged private trainer revision763a9791f096575790efc30de6be5fb278d041de. Require DCP_EXPORT_VERIFIED.json PASS (tensor shapes/finiteness and base tokenizer/processor identity) before evaluation.
- Config: [inputs/0022-native80-findit20-step4000-routine850.json](inputs/0022-native80-findit20-step4000-routine850.json); only name and checkpoint path differ from step1000/run0017.
- Original25k tokenizer248077; native_xyxy_grouped_all_instances_v1, ordinary integers0–1000, xyxy boxes/xy points to original-image pixels. FindIt-native outputs remain separate.
- Manifest: manifests/benchmark_850_v4.jsonl,850 queries/22 groups, SHA25676d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1.
- Greedy4096 output tokens, repetition1.05, TP1,16K context,4MP cap,min65536 pixels,batch64,max_num_seqs64,four GPU replicas. Same runtime as0017 (torch2.11.0+cu129,vLLM0.24.0+cu129,transformers5.12.1), same protocol code830b40bb3b6755e087dbd6fd18ddeb34191eb148.
- Before each submission inspect queue and output to avoid duplicates. Record actual Git revision, jobs and artifact identity after submission; preserve failed attempts and original checkpoints.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/jupiter-localization-native-export
export LOCALIZATION_CHECKPOINT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/checkpoints/checkpoint-step-4000
export LOCALIZATION_BASE=/leonardo_scratch/large/userexternal/auselis0/elliot-sft-recovery/models/sft25k/acde5302988caa102c2ec489c84c9712b341dc86
export LOCALIZATION_EXPORT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/hf_export-step4000
sbatch --parsable --job-name=loc-native-export4000 --output=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/export4000-%j.log scripts/export_localization_native_leo.sh
```

After completed0:0 export and PASS:

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-checkpoint-curve
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0022-native80-findit20-step4000-routine850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0022-native80-findit20-step4000-routine850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --job-name=elliot-native0022 --time=02:00:00 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" orchestration/vllm_benchmark.sbatch
```

Output: OUTPUT_DIR/predictions.jsonl, scores/scores.json and logs/. Actual coverage, caps, errors and scores pending. Keep empty/capped/error rows; do not modify prompts after seeing scores. Compare identical ordered850 IDs with0015/0017/0016 and0019, with old-model protocol differences explicit.

Submission: export66173865, unchanged763a979 exporter; checkpoint proof PASS re-read before submission and no matching export job/output existed. Evaluator checkout0e98658 committed/pushed in draft PR13. Durable export receipt: main run root/EXPORT4000_SUBMITTED.json.

Evaluation submitted **66174902** at2026-12-04T12:32Z through clean committed/pushed evaluator checkout0e98658, using the prepared command unchanged. Export66173865 completed0:0 with761 finite tensors, matching shapes/assets and exact checkpoint metadata hash. Queue and outputs checked before submission; no duplicate evaluation. Durable receipt OUTPUT_DIR/submission.json. Coverage and scores pending.

## Verified completion — inspected2026-12-07

Completed0:0;850 unique predictions/22 groups/zero runtime or scorer errors. 1 capped responses retained. Score SHA256 `decf3bccb0c8754f1e9f116b188beacaa545f5d3c1acfd1d9c0508766f7513d6`.

| Family | Primary metric ×100 |
|---|---:|
| common_detection | 59.61 |
| dense_detection | 13.37 |
| document_layout | 41.05 |
| gui_grounding | 57.00 |
| ocr_localization | 43.29 |
| pointing | 61.52 |
| referring | 82.06 |

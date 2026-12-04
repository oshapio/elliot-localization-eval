# 0017 — Native localization step1000: matched early routine850

Status: INFERENCE_SUBMITTED, job **66143930**. Export **66143582** completed0:0 with PASS; no evaluation results yet. This is an early quality check alongside the continuing 5000-update target, not a replacement for run0016.

- Training: original generalist25k initialization, all LLM/ViT/projector modules trainable, Muon, production job66137968, training revision `a23224d`.
- DCP source: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/checkpoints/checkpoint-step-1000`. Before export, require `.metadata` and a later logged training update confirming checkpoint completion; the original checkpoint stays unchanged.
- Export: private training revision `763a9791f096575790efc30de6be5fb278d041de`, `scripts/export_localization_native_leo.sh`. Set LOCALIZATION_CHECKPOINT to the DCP path above, LOCALIZATION_BASE to the original25k snapshot, and LOCALIZATION_EXPORT to the model path in the config. Export tensor shapes/finiteness and identical tokenizer/processor assets must pass before inference.
- Config: [0017-native80-findit20-step1000-routine850.json](inputs/0017-native80-findit20-step1000-routine850.json).
- Manifest: `manifests/benchmark_850_v4.jsonl`, 850 queries, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Protocol: same as original25k baseline0015 and final0016: `native_xyxy_grouped_all_instances_v1`, all instances grouped by label, ordinary integer 0–1000 xyxy boxes / xy points converted to original image pixels. FindIt-native outputs are not routed through this decoder.
- Generation: greedy, 4096 new tokens, repetition penalty1.05, TP1, 4MP image cap,16K context, four GPU replicas. Original unextended248077-token vocabulary.
- Preparation:104-view capped source reservoirs, family-balanced regular80% + verified historical FindIt36 20%, no synthetic examples. Dataset build and media proof passed; not an exact replay of historical best-localizer training.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; actual launcher checkout revision will be captured at submission.

## Export command — submitted as66143582 after checkpoint verification

Executed unchanged after checkpoint metadata, all32loader states and resumed training updates were verified; existing jobs/output were checked before submission.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/jupiter-localization-native-export
test "$(git rev-parse HEAD)" = 763a9791f096575790efc30de6be5fb278d041de
export LOCALIZATION_CHECKPOINT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/checkpoints/checkpoint-step-1000
export LOCALIZATION_BASE=/leonardo_scratch/large/userexternal/auselis0/elliot-sft-recovery/models/sft25k/acde5302988caa102c2ec489c84c9712b341dc86
export LOCALIZATION_EXPORT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/hf_export-step1000
sbatch --parsable --job-name=loc-native-export1000 \
 --output=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/export1000-%j.log \
 scripts/export_localization_native_leo.sh
```

Require `hf_export-step1000/DCP_EXPORT_VERIFIED.json` with status PASS before the inference command below. Record the actual export job ID in this receipt.

## Prepared command — run after verified export

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-native-comparison
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0017-native80-findit20-step1000-routine850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0017-native80-findit20-step1000-routine850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --job-name=elliot-native0017 --time=02:00:00 \
 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" \
 orchestration/vllm_benchmark.sbatch
```

Export66143582 completed0:0; inference66143930 submitted. Actual coverage, runtime and scores remain pending. Inspect jobs/output before submission; do not duplicate this evaluation.

Production queue replacement: old66130377 cancelled with zero runtime before any checkpoint/log; identical higher-priority job66137968 now owns the same fresh output path. Step1000 export66143582 and inference66143930 were subsequently submitted after verification.

Checkpoint verification: training resumed through step1007; nonempty DCP metadata SHA256 `308bd1fc422553873a6b448dd12a0b6c57ee3d1a57d7e415c504780ac3c4cbda`, all32nonempty loader-state files for ranks0–31, no logged checkpoint/loader-save exception. Native log reports10.4seconds checkpoint save, excluded from step timing. Proof: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/CHECKPOINT1000_VERIFIED.json`. The original checkpoint is preserved and training continues toward5000.

Export submission**66143582** uses unchanged native exporter revision `763a9791f096575790efc30de6be5fb278d041de`. Inference waits for completed0:0 export and PASS in `hf_export-step1000/DCP_EXPORT_VERIFIED.json`. Main training66137968 continues toward5000.

Export66143582 completed0:0: all761 tensor shapes match, all tensors finite, tokenizer/processor assets identical, DCP metadata SHA matches the checkpoint proof above. Inference66143930 uses canonical Git worktree revision `5ba66e30e1b217a90aa37513891ca87bcfa83d10`, protocol source `830b40bb3b6755e087dbd6fd18ddeb34191eb148`, unchanged prepared command. Queue/output checked before submission; no duplicate evaluation.

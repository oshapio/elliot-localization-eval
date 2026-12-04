# 0018 — Full-mixture pilot step100: matched routine850

Status: INFERENCE_RUNNING, job**66136447**, four GPUs. Export**66136277** completed0:0 in3m37s and verification passed. Supplemental quality check of completed full-mixture pilot66132923 (100 updates, COMPLETED0:0), while the independent fresh5000update production66130377 waits for priority. This does not replace run0016 or the5000update goal. No quality result is claimed yet.

- Training: original generalist25k initialization, all LLM/ViT/projector modules trainable, Muon, pilot job66132923, training revision `a23224d`.
- DCP source: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native-fullmixture-pilot-0007-v001/checkpoints/checkpoint-step-100`. Pilot completion, checkpoint metadata and32loader states are verified. Preserve the checkpoint unchanged.
- Export: private training revision `763a9791f096575790efc30de6be5fb278d041de`, `scripts/export_localization_native_leo.sh`. Set LOCALIZATION_CHECKPOINT to the DCP path above, LOCALIZATION_BASE to the original25k snapshot, and LOCALIZATION_EXPORT to the model path in the config. Export tensor shapes/finiteness and identical tokenizer/processor assets must pass before inference.
- Config: [0018-native-fullmixture-step100-routine850.json](inputs/0018-native-fullmixture-step100-routine850.json).
- Manifest: `manifests/benchmark_850_v4.jsonl`, 850 queries, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Protocol: same as original25k baseline0015 and final0016: `native_xyxy_grouped_all_instances_v1`, all instances grouped by label, ordinary integer 0–1000 xyxy boxes / xy points converted to original image pixels. FindIt-native outputs are not routed through this decoder.
- Generation: greedy, 4096 new tokens, repetition penalty1.05, TP1, 4MP image cap,16K context, four GPU replicas. Original unextended248077-token vocabulary.
- Preparation:104-view capped source reservoirs, family-balanced regular80% + verified historical FindIt36 20%, no synthetic examples. Dataset build and media proof passed; not an exact replay of historical best-localizer training.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; actual launcher checkout revision will be captured at submission.

## Export command — executed as66136277

Executed after pilot66132923 completed0:0 and checkpoint metadata was verified; existing jobs/output were checked to prevent duplication.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/jupiter-localization-native-export
test "$(git rev-parse HEAD)" = 763a9791f096575790efc30de6be5fb278d041de
export LOCALIZATION_CHECKPOINT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native-fullmixture-pilot-0007-v001/checkpoints/checkpoint-step-100
export LOCALIZATION_BASE=/leonardo_scratch/large/userexternal/auselis0/elliot-sft-recovery/models/sft25k/acde5302988caa102c2ec489c84c9712b341dc86
export LOCALIZATION_EXPORT=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native-fullmixture-pilot-0007-v001/hf_export-step100
sbatch --parsable --job-name=loc-native-export100 \
 --output=/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native-fullmixture-pilot-0007-v001/export100-%j.log \
 scripts/export_localization_native_leo.sh
```

Require `hf_export-step100/DCP_EXPORT_VERIFIED.json` with status PASS before the inference command below. Record the actual export job ID in this receipt.

## Inference command — executed as66136447 after verified export

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-native-comparison
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0018-native-fullmixture-step100-routine850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0018-native-fullmixture-step100-routine850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --job-name=elliot-native0018 --time=02:00:00 \
 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" \
 orchestration/vllm_benchmark.sbatch
```

Actual inference coverage, runtime and scores remain pending. Do not duplicate this evaluation.

Export66136277 completed0:0:761 tensors,4.30GiB, all shapes match the original base, all tensors finite, tokenizer and processor assets byte-identical. Proof: `hf_export-step100/DCP_EXPORT_VERIFIED.json` under the pilot root. Representative LLM, ViT and projector matrices all changed versus original25k (`WEIGHT_UPDATES_VERIFIED.json`, one matrix per component; does not assert every parameter changed).

Inference66136447 uses checkout `5ba66e30e1b217a90aa37513891ca87bcfa83d10`, identical evaluator code/settings to baseline0015; only config name/model path differ. Runtime: torch2.11.0+cu129, vLLM0.24.0+cu129, transformers5.12.1, Pillow12.3.0. Plugin resolves inside the selected evaluator checkout. Output is the OUTPUT_DIR above; logs are `logs/elliot-native0018-66136447.out` and `.err`, predictions `predictions.jsonl`, scores `scores/scores.json`. No quality result yet.

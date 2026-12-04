# 0018 — Full-mixture pilot step100: matched routine850

Status: COMPLETED0:0, inference**66136447**, four GPUs,8m53s;850/850queries,22groups,0runtime error rows. Export**66136277** completed0:0 in3m37s and verification passed. Supplemental quality check of completed full-mixture pilot66132923 (100 updates, COMPLETED0:0), while the independent fresh5000update production66130377 waits for priority. This does not replace run0016 or the5000update goal. Results below are supplemental100-step measurements, not the5000-step goal or a full benchmark.

- Training: original generalist25k initialization, all LLM/ViT/projector modules trainable, Muon, pilot job66132923, training revision `a23224d`.
- DCP source: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native-fullmixture-pilot-0007-v001/checkpoints/checkpoint-step-100`. Pilot completion, checkpoint metadata and32loader states are verified. Preserve the checkpoint unchanged.
- Export: private training revision `763a9791f096575790efc30de6be5fb278d041de`, `scripts/export_localization_native_leo.sh`. Set LOCALIZATION_CHECKPOINT to the DCP path above, LOCALIZATION_BASE to the original25k snapshot, and LOCALIZATION_EXPORT to the model path in the config. Export tensor shapes/finiteness and identical tokenizer/processor assets must pass before inference.
- Config: [0018-native-fullmixture-step100-routine850.json](inputs/0018-native-fullmixture-step100-routine850.json).
- Manifest: `manifests/benchmark_850_v4.jsonl`, 850 queries, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Protocol: same as original25k baseline0015 and final0016: `native_xyxy_grouped_all_instances_v1`, all instances grouped by label, ordinary integer 0–1000 xyxy boxes / xy points converted to original image pixels. FindIt-native outputs are not routed through this decoder.
- Generation: greedy, 4096 new tokens, repetition penalty1.05, TP1, 4MP image cap,16K context, four GPU replicas. Original unextended248077-token vocabulary.
- Preparation:104-view capped source reservoirs, family-balanced regular80% + verified historical FindIt36 20%, no synthetic examples. Dataset build and media proof passed; not an exact replay of historical best-localizer training.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; actual launcher checkout revision `5ba66e30e1b217a90aa37513891ca87bcfa83d10`.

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

Inference completed and scored automatically through the existing launcher; no manual scorer invocation or duplicate inference was needed.

Export66136277 completed0:0:761 tensors,4.30GiB, all shapes match the original base, all tensors finite, tokenizer and processor assets byte-identical. Proof: `hf_export-step100/DCP_EXPORT_VERIFIED.json` under the pilot root. Representative LLM, ViT and projector matrices all changed versus original25k (`WEIGHT_UPDATES_VERIFIED.json`, one matrix per component; does not assert every parameter changed).

Inference66136447 uses checkout `5ba66e30e1b217a90aa37513891ca87bcfa83d10`, identical evaluator code/settings to baseline0015; only config name/model path differ. Runtime: torch2.11.0+cu129, vLLM0.24.0+cu129, transformers5.12.1, Pillow12.3.0. Plugin resolves inside the selected evaluator checkout. Output is the OUTPUT_DIR above; logs are `logs/elliot-native0018-66136447.out` and `.err`, predictions `predictions.jsonl`, scores `scores/scores.json`. Coverage and results are verified below.

## Matched results

Both models have850queries in the identical manifest order and the same22groups. All status rows are ok; scorer runtime errors are0. The pilot has795nonempty answers versus56for original25k. It hit the4096-token cap45times (baseline34); no cap retries. Preserve this limitation when interpreting the scores. Sampled raw JSON and pixel conversions were checked; label drift such as “person in the image” remains a model error, without post-hoc relabeling.

Primary family scores ×100; this small fixed850-query suite is not the full localization benchmark or a comparison to historical best-localizer checkpoints.

| Family | Original25k | Pilot100 | Change (points) |
|---|---:|---:|---:|
| common_detection | 0.00 | 38.79 | +38.79 |
| dense_detection | 0.08 | 0.53 | +0.45 |
| document_layout | 0.37 | 5.03 | +4.66 |
| gui_grounding | 0.00 | 35.00 | +35.00 |
| ocr_localization | 0.18 | 2.63 | +2.45 |
| pointing | 0.00 | 38.49 | +38.49 |
| referring | 0.67 | 58.24 | +57.57 |

| Group | Original25k | Pilot100 | Nonempty / queries |
|---|---:|---:|---:|
| box/COCO | 0.00 | 35.52 | 47 / 50 |
| box/Dense200 | 0.16 | 0.90 | 42 / 50 |
| box/DocLayNet | 0.31 | 5.61 | 44 / 50 |
| box/HierText | 0.10 | 1.90 | 48 / 50 |
| box/HumanRef | 0.00 | 28.72 | 50 / 50 |
| box/IC15 | 0.60 | 2.55 | 50 / 50 |
| box/LVIS | 0.00 | 42.06 | 47 / 50 |
| box/M6Doc | 0.42 | 4.44 | 43 / 50 |
| box/RefCOCOg_test | 2.00 | 78.00 | 50 / 50 |
| box/RefCOCOg_val | 0.00 | 68.00 | 50 / 50 |
| box/SROIE | 0.00 | 2.08 | 49 / 50 |
| box/TotalText | 0.00 | 3.99 | 49 / 50 |
| box/VisDrone | 0.00 | 0.16 | 29 / 50 |
| gui/screenspot_v2 | 0.00 | 68.00 | 50 / 50 |
| gui/sspro | 0.00 | 2.00 | 50 / 50 |
| point/COCO | 0.00 | 56.64 | 15 / 15 |
| point/Dense200 | 0.00 | 21.40 | 14 / 15 |
| point/HumanRef | 0.00 | 33.66 | 15 / 15 |
| point/LVIS | 0.00 | 34.92 | 15 / 15 |
| point/RefCOCOg_test | 0.00 | 57.39 | 10 / 10 |
| point/RefCOCOg_val | 0.00 | 58.29 | 15 / 15 |
| point/VisDrone | 0.00 | 7.15 | 13 / 15 |

Token-cap hits by dataset: COCO=2, LVIS=3, Dense200=8, VisDrone=20, DocLayNet=4, M6Doc=7, HierText=1.

Inference allocated GPU time:4×8m53s≈0.592GPU-hours including startup; export1×3m37s≈0.060GPU-hours. The independent32GPU5000update training66130377 is still pending priority; its existing export/evaluation chain is unchanged.

Targeted follow-up: all805uncapped output token sequences ended in token248046 (`<|im_end|>`, the original tokenizer EOS). The training encoder at a23224d includes that message-end token in assistant labels. All5356prepared COCO rows were inspected;3578JSON-format targets contained80distinct labels and zero “in the image” suffix labels. These checks cover observed stopping, the encoder code and the JSON subset of one source view; they do not prove whole-corpus labeling or runtime masking correctness. No pipeline/scorer patch is justified by these targeted observations; retain the45cap cases and recheck later checkpoints.

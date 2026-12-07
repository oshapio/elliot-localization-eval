# 0016 — native80-findit20-step5000-routine850

Status: SUBMITTED replacement evaluation**66138081**, pending export66138041 after running training66137968. New higher-priority training**66137968** → verified export**66138041** → this evaluation. Old chain66130377/66130427/66130453/66130465 was cancelled before any execution (all0:0, zero elapsed, no checkpoint/log). The prepared data, model settings and evaluator are unchanged.

- Model: `/leonardo_scratch/large/userexternal/auselis0/jupiter-based-vlm-training-runs/native80-findit20-0006-v002/hf_export-step5000`. New original25k-initialized, all-module Muon localization campaign after 5000 updates; export validation required.
- Tokenizer: original25k unextended 248077 vocabulary; processor assets from the same base.
- Config: [0016-native80-findit20-step5000-routine850.json](inputs/0016-native80-findit20-step5000-routine850.json).
- Manifest: `manifests/benchmark_850_v4.jsonl`, 850 queries, SHA256 `76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1`.
- Prompt/decoder: explicit `native_xyxy_grouped_all_instances_v1`; ordinary integer 0–1000 xyxy boxes / xy points, all instances grouped by label; converted to original image pixels. Historical FindIt-native outputs are not passed through this decoder.
- Generation: greedy, 4096 new tokens, repetition penalty 1.05, TP1, 4MP image cap, 16K context; four GPU replicas.
- Evaluator protocol code: `830b40bb3b6755e087dbd6fd18ddeb34191eb148`; actual launcher checkout revision captured with submission. Same code and query manifest for both models.
- Output: `/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0016-native80-findit20-step5000-routine850`; predictions, validation and scores use existing evaluator orchestration.
- This comparison measures a new native-number protocol and bounded 104-view/FindIt recipe, not an exact replay of historical atomic-coordinate checkpoints.

```bash
cd /leonardo_work/EUHPC_E07_125/nas/elliot-localization-eval-native-comparison
export EVAL_REPO="$PWD"
export EVAL_PYTHON=/leonardo_work/EUHPC_E07_125/nas/envs/elliot-vllm-eval/bin/python
export EVAL_DATA=/leonardo_scratch/large/userexternal/auselis0/elliot-locate-eval/EvalData
export CONFIG="$PWD/runs/inputs/0016-native80-findit20-step5000-routine850.json"
export MANIFEST="$PWD/manifests/benchmark_850_v4.jsonl"
export OUTPUT_DIR=/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/0016-native80-findit20-step5000-routine850
export PROMPT_FAMILY=elliot-loc BATCH_SIZE=64 MAX_NEW_TOKENS=4096
export EXPECTED_MANIFEST_SHA256=76d50a246b1e463af3ed258aa723d2ed5a249bafb10b3d402bf52b33df519bc1
unset PYTHONPATH
mkdir -p "$OUTPUT_DIR/logs"
sbatch --parsable --dependency=afterok:66138041 --job-name=elliot-native0016 --time=02:00:00 \
 --output="$OUTPUT_DIR/logs/%x-%j.out" --error="$OUTPUT_DIR/logs/%x-%j.err" \
 orchestration/vllm_benchmark.sbatch
```

Job 66128203 was cancelled by its failed dependency; zero inference was executed. Replacement submission waits for media repair job 66129600. Coverage, runtime and scores remain pending. Check jobs and existing output before submission.

Execution chain: CPU preparation 66127740 → all-module 32-GPU training 66128191 → DCP/HF validation 66128200 → this evaluation. Export uses private training revision `763a9791f096575790efc30de6be5fb278d041de`. A failed dependency prevents downstream GPU execution.

Retry: media proof passed for all 1,775,937 regular records / 5,406 TARs and 5,000 selected GQA member/header/dimension checks. CPU wrapping/indexing job 66129600 → fresh training 66129825 → verified export 66129826. Reuses all 104 prepared views and original images through a read-only media overlay. Baseline 66128074 is already complete and will not be rerun. Evaluator runtime/config are unchanged.

Retry 2: preparation/media proof passed, but the campaign builder reused its family count when checking the final 100k FindIt dataset. That variable is corrected and regression-tested; jobs 66129825/66129826/66129829/66129835 cancelled before GPU execution. Next GPU submission waits for complete BUILD_VERIFIED.json from CPU66130178.

Completed dataset build: CPU66130178, 0:0, 1,875,937 examples over eight indexed datasets, manifest SHA256 `a5193205d0d2f91b544f2c8033a1160222fbf85f3b96361a80c0c841c6eb4f84`. New training66130377 and export66130427 now follow this completed gate. No source views were dropped.

## Queue replacement — no training/inference duplicated

The in-place QoS update returned a permission error and retained the old effective priority despite changing the displayed name. Test-only fresh submissions estimated the higher-priority route this morning versus Dec11 for the low-priority route; these are not guaranteed reservations. The main was held and verified unstarted, all four old jobs were cancelled and verified terminal with zero elapsed, then exactly one unchanged training66137968 was submitted using qos_llm_prod. Its squeue/sprio priorities agree near268k. New export66138041 follows that job. Original25k initialization,32GPUs,allmodules,Muon,5000updates,1000saveinterval,12h limit and prepared manifest remain unchanged. Baseline0015 and supplemental pilot0018 are completed and will not be rerun.

Replacement evaluation submission66138081 uses the exact command above and evaluator checkout `5ba66e30e1b217a90aa37513891ca87bcfa83d10` (runtime code unchanged). Training66137968 started2026-12-04T05:09:17Z on8nodes/32GPUs, original25k fresh initialization, all LLM/ViT/projector flags true and expected Muon groups. Final quality and850coverage remain pending. CPU comparison report66138177 follows this evaluation.

## Verified completion — inspected2026-12-07

Completed0:0;850 unique predictions/22 groups/zero runtime or scorer errors. 20 capped responses retained. Score SHA256 `52e0c25637bb2c8093ee20712474c8d3f7933385fbfba37d945e4a66f662cea8`.

| Family | Primary metric ×100 |
|---|---:|
| common_detection | 58.64 |
| dense_detection | 13.64 |
| document_layout | 40.72 |
| gui_grounding | 63.00 |
| ocr_localization | 49.89 |
| pointing | 57.38 |
| referring | 84.09 |

## New campaign checkpoint curve

Same850 queries/22 groups. Family metrics differ; values ×100. All evaluations completed with zero runtime/scorer errors. These are new fresh-original25k checkpoints, not the historical refinement curve.

| Family | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---:|---:|---:|---:|---:|
| common_detection | 53.37 | 55.50 | 57.24 | 59.61 | 58.64 |
| dense_detection | 4.38 | 9.06 | 9.68 | 13.37 | 13.64 |
| document_layout | 23.97 | 32.35 | 35.88 | 41.05 | 40.72 |
| gui_grounding | 51.00 | 57.00 | 60.00 | 57.00 | 63.00 |
| ocr_localization | 29.23 | 34.18 | 43.18 | 43.29 | 49.89 |
| pointing | 50.25 | 50.88 | 53.13 | 61.52 | 57.38 |
| referring | 74.79 | 81.02 | 83.77 | 82.06 | 84.09 |

Training66137968 completed5000 updates in8h13m49s on32 GPUs. Final100-update mean5.77901s,2821.57 useful sequence tokens/s/GPU, estimated85.85TFLOPS/GPU and27.52% MFU, fill99.53%. Analytic estimates include vision, not hardware counters. Export66138041 PASS:761 finite tensors, all shapes/assets match, DCP metadata SHA bd6c166b29df1a36694c45c7e01518524207af571289eb683815cafe4ab38dde. Comparison report at main run root/comparison.json is COMPLETE.

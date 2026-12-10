# evals_localization

Localization/grounding evals (Rex-Omni protocol) for Elliot and baseline models.

## Layout

- `vendor/rex_omni/` — verbatim copies from https://github.com/IDEA-Research/Rex-Omni
  (`evaluation/`, fetched 2026-07-30, master). DO NOT EDIT — this is the reference
  scorer that produced the published Rex-Omni / LocateAnything tables.
  - `metrics/other_metric.py` — scorer for everything except COCO/LVIS box
    (per-task matching keyed off `task_name` in each answer.jsonl line).
  - `metrics/coco_lvis_metric.py` + `utils/convert_coco_lvis_to_standard_format.py`
    — COCO/LVIS box F1 via fastevaluate against the official GT jsons.
  - `inference_text_prompt.py` / `inference_visual_prompt.py` — Rex-Omni's own
    inference (vLLM + Qwen2.5-VL recipe). Reference only; our runner replaces it.
- `vendor/fastevaluate/` — C++ scorer package (copied from eagle/Embodied, which
  svn-exported it from Rex-Omni). Install once: `pip install -e vendor/fastevaluate`.
- `EvalData` — symlink to the downloaded data (../../elliot-locate-eval/EvalData,
  25 GB: Rex-Omni-EvalData + ScreenSpot-Pro + generated converted_box.jsonl).
- `scripts/` — ours: data download (`download_evaldata.sh`,
  `make_sspro_converted_box.py`) and (to come) the model-agnostic inference runner.
- `notebooks/`, `outputs/` — working area (outputs gitignored).

## Where each part lives

Three questions, three folders:

| Question | Folder | Example |
|---|---|---|
| How does this kind of question work: how it is asked, how the answer is read, how it is scored? | `kinds/` | `kinds/referring.py` |
| How is this model asked, and in what coordinates? | `prompts/` | `prompts/qwen.py` |
| What is this benchmark: which kind of question and which scorer for its boxes, points or clicks, and what does it do differently? | `benchmarks/` | `benchmarks/humanref.py` |

```
kinds/               one file per kind of question: question(), parse(), and its scorer
  detection.py       every instance of the categories · all labelled boxes · Rex F1
  referring.py       one expression · first box · Rex F1 + Acc@IoU0.5 (accuracy())
  referring_people.py   one description, every matching person · every box · Rex F1
  pointing.py        one category per question · points · Rex pointing F1
  ocr.py             supplied text items · boxes labelled by text · Rex F1
  gui.py             one screen element · point or box centre · hit rate (accuracy())
  keypoint.py, visual_prompting.py   (not in the fixed suite)
prompts/             one file per prompt family: wording per task type, coordinates
  rex_omni.py        Rex-Omni's own wording (verbatim) and 0-999 tokens
  qwen.py            Qwen's wording and 0-1000 integers
  elliot.py          Elliot models asked like a general VLM, 0-1 decimals
  elliot_loc.py      localization-trained Elliot checkpoints: neutral wording, output
                     formats, and its spatial-token answers
benchmarks/          one file per benchmark
  base.py            Benchmark and Protocol; prompt(), parse(), score() default to
                     what the Protocol names
  coco.py            box = Protocol(detection, official_ap("coco/instances_val2017.json"))
                     point = Protocol(pointing, rex_f1)
  humanref.py        box = Protocol(referring_people, rex_f1)
  ...
scorers.py           rex_f1, official_ap(gt), accuracy_at_iou05, gui_hit_rate
task_types.py        the task types (detection, referring, pointing, ...)
tasks.py             puts kind, prompt family, benchmark and output format together
output_formats.py    composable output formats (box=..., coords=..., layout=..., tokens=...)
localization_parsing.py   reading numbers, boxes and points out of answer text
../evaluator/score.py     runs the scorers a benchmark names; rows with their own
                          evaluation metric use it
```

The wording comes from the prompt family, for each task type; a benchmark only
fills in what is asked (categories, an expression, text items). There are about
twenty templates in total, not one per benchmark and model. Most benchmark files
are short because most benchmarks are ordinary members of their kind.

**A new model**: add `prompts/<name>.py` with its coordinate convention and its
wording for each task type, and list it in `prompts/__init__.py`. Or use
`elliot-loc` with an output format such as `box=xywh,coords=unit,layout=json`,
which needs no new wording.

**A new kind of question** (for example several images per question): add
`kinds/<name>.py` with `question()` and `parse()`, a task type in
`task_types.py`, and the wording in each family that supports it.

**A new benchmark**: add `benchmarks/<name>.py` with a `Benchmark` class giving
its dataset names and, for its boxes, points or GUI clicks, a
`Protocol(kind, scorer, ...)`. Where it does something of its own, it overrides
`prompt()`, `parse()` or `score()` in the same file; each receives `standard`,
what its Protocol gives, to call or replace.

## Provenance check (2026-07-30)

The Embodied fork's scorers (`eagle/Embodied/evaluation/metrics/`) were diffed
against these Rex-Omni originals at the AST level. Differences are cosmetic or
defensive only; identical numbers on well-formed data:
- comments translated zh -> en, default paths changed;
- Embodied `calculate_pointing_metrics` additionally accepts bbox-format GT
  (point-in-box) besides RLE masks — mask path unchanged;
- Embodied adds isinstance guards + warnings in `calculate_metrics_for_sample`;
- makedirs guard in `main`.

## Protocol notes (established from both repos)

- Interface: inference writes answer.jsonl lines
  `{image_path, extracted_predictions: {label: [[x1,y1,x2,y2]|[x,y],...]}, gt, dataset_name, task_name}`
  in ABSOLUTE pixels; scorers read only that file. For point_eval, `gt` is replaced
  by the RLE `gt_mask`.
- COCO/LVIS box positive_only protocol: model is queried only with GT-positive categories.
- Pointing on COCO/LVIS/VisDrone: one query per category; parsed points force-assigned
  to the queried category.
- Rex-Omni decodes greedy (temperature=0, top_k=1); the Embodied fork samples at
  temperature=0.7 — decoding regime differs between the two papers' tables.
- Per-model prompt/coordinate recipes differ by design (Rex/Qwen2.5: [x0,y0,x1,y1]
  in resized-input pixel space; Qwen3.5: 0-1000 integers; Elliot: 0-1 decimals;
  LocateAnything: <ref>/<box> tokens 0-1000). Fairness = same data + same scorer +
  same task contract; recipes are per-model best-effort, with parse rate reported.

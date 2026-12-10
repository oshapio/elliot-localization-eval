#!/usr/bin/env python3
"""Score the cross-domain benchmark without mixing incompatible protocols."""

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

from scoring import rex as common

EVAL_ROOT = Path(__file__).resolve().parents[1] / "evals_localization"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from benchmarks import benchmark_for  # noqa: E402  (needs EVAL_ROOT on the path)
from kinds import gui, referring  # noqa: E402

# Scorers that belong to one kind of question live with it (kinds/).
gui_point = gui.click
gui_accuracy = gui.accuracy
referring_accuracy = referring.accuracy


def parse_args():
    """Parse predictions, EvalData, and output paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def write_jsonl(path, rows):
    """Write scorer-compatible JSONL records."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _benchmark(dataset):
    """The dataset's benchmark definition (evals_localization/benchmarks/)."""
    return benchmark_for(dataset)


def official_gt(eval_data, dataset):
    """Resolve official COCO/LVIS ground truth for FastEvaluate."""
    relative = _benchmark(dataset).official_gt
    return eval_data / relative if relative else None


def primary_metric(protocol, metrics):
    """Choose the headline metric appropriate to one protocol."""
    if 'mAP' in metrics:
        return metrics['mAP']
    if 'accuracy' in metrics:
        return metrics['accuracy']
    if "Acc@IoU0.5" in metrics:
        return metrics["Acc@IoU0.5"]
    if protocol == "gui":
        return metrics["accuracy"]
    if protocol == "point":
        return metrics["F1@0.5"]
    return metrics["F1@mean"]


def diagnostics(rows):
    """Summarize output coverage and spatial target counts."""
    return {
        "samples": len(rows),
        "invalid_target_dimensions": sum(
            len(target) not in ({2, 4} if row["benchmark_protocol"] == "gui"
                                else {2} if row["benchmark_protocol"] == "point" else {4})
            for row in rows for targets in row["predictions"].values() for target in targets
        ),
        "errors": sum(row["status"] == "error" for row in rows),
        "nonempty_predictions": sum(bool(row["predictions"]) for row in rows),
        "predicted_targets": sum(len(values) for row in rows for values in row["predictions"].values()),
        "ground_truth_targets": sum(len(values) for row in rows for values in row["gt"].values()),
    }


def score_group(rows, eval_data, output_dir, scorer):
    """Score one dataset under one output protocol. The dataset's benchmark
    (evals_localization/benchmarks/) may score its own way; the shared scorer is
    _standard_score."""
    benchmark = _benchmark(rows[0]["benchmark_dataset"])
    return benchmark.score(rows, lambda: _standard_score(
        rows, eval_data, output_dir, scorer, benchmark))


def _standard_score(rows, eval_data, output_dir, scorer, benchmark):
    """GUI rows by the GUI kind's accuracy; box and point rows by the vendored
    Rex-Omni scorer (or official COCO/LVIS AP), plus the referring kind's accuracy
    where the benchmark asks for it; rows built with their own evaluation metric
    by that metric."""
    protocol = rows[0]["benchmark_protocol"]
    dataset = rows[0]["benchmark_dataset"]
    spec = rows[0].get('evaluation') or {}
    if spec.get('metric') == 'referring_accuracy':
        return {'Acc@IoU0.5': referring_accuracy(rows)}
    if spec.get('metric') in ('refspatial_accuracy', 'coco_ap'):
        from scoring.protocol_metrics import odinw_metrics, refspatial_accuracy
        if any((r.get('evaluation') or {}).get('metric') != spec['metric'] for r in rows):
            raise ValueError('Mixed metric definitions within one dataset')
        return (refspatial_accuracy(rows) if spec['metric'] == 'refspatial_accuracy'
                else odinw_metrics(rows))
    if protocol == "gui":
        return gui_accuracy(rows)
    path = output_dir / f"{protocol}__{dataset}.answer.jsonl"
    write_jsonl(path, rows)
    gt_path = official_gt(eval_data, dataset) if protocol == "box" else None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        metrics = scorer.score(path, coco_gt=gt_path)
    if protocol == 'box' and "Acc@IoU0.5" in benchmark.extra_metrics:
        metrics['Acc@IoU0.5'] = referring_accuracy(rows)
    return metrics


def main():
    """Score every benchmark and write dataset and family summaries."""
    args = parse_args()
    rows = common.read_jsonl(args.predictions)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark_protocol"], row["benchmark_dataset"])].append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scorer = common.load_scorer()
    datasets = {}
    family_values = defaultdict(list)
    for protocol, dataset in sorted(grouped):
        dataset_rows = grouped[(protocol, dataset)]
        metrics = score_group(dataset_rows, args.eval_data, args.output_dir, scorer)
        key = f"{protocol}/{dataset}"
        value = primary_metric(protocol, metrics)
        family = dataset_rows[0]["benchmark_family"]
        family_values[family].append(value)
        datasets[key] = {
            "family": family,
            "primary_metric": value,
            "metrics": metrics,
            "diagnostics": diagnostics(dataset_rows),
        }
        partial = {
            "samples_scored": sum(item["diagnostics"]["samples"] for item in datasets.values()),
            "datasets": datasets,
        }
        (args.output_dir / "scores.partial.json").write_text(
            json.dumps(partial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"{key}: {value:.4f}", flush=True)
    summary = {
        "samples": len(rows),
        "family_macro": {
            family: sum(values) / len(values) for family, values in sorted(family_values.items())
        },
        "datasets": datasets,
    }
    output = args.output_dir / "scores.json"
    from scoring.protocol_metrics import suite_summary
    extra = suite_summary(datasets)
    if extra:
        summary['benchmark_summary'] = extra
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

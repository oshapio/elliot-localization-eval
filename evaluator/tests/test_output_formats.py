"""Spec output formats: every combination round-trips, prompts compose, run.py decodes."""

import itertools
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest


EVALUATOR = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path(__file__).resolve().parents[2] / "evals_localization"
for path in (EVALUATOR, EVAL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import output_formats as F
import run
import tasks


WIDTH, HEIGHT = 640, 480
BOXES = {"car": [[10.0, 20.0, 200.0, 300.0], [300.0, 40.0, 630.0, 470.0]],
         "person": [[50.0, 60.0, 90.0, 400.0]]}
POINTS = {"car": [[100.0, 200.0], [600.0, 50.0]], "person": [[320.0, 240.0]]}

COORDS = ("int1000", "int999", "unit", "pixels")
ALL_SPECS = [
    f"box={box},coords={coords},layout={layout},tokens={token}"
    for box, coords, layout, token in itertools.product(F.BOXES, COORDS, F.LAYOUTS, F.TOKENS)
    if token == "plain" or coords.startswith("int")
]


def close(actual, expected, tolerance):
    assert set(actual) == set(expected)
    for label in expected:
        assert len(actual[label]) == len(expected[label]), label
        for a, e in zip(actual[label], expected[label]):
            assert max(abs(x - y) for x, y in zip(a, e)) <= tolerance, (a, e)


@pytest.mark.parametrize("spec", ALL_SPECS)
@pytest.mark.parametrize("point", [False, True])
def test_every_format_round_trips(spec, point):
    targets = POINTS if point else BOXES
    fmt = F.parse_format(spec)
    raw = F.encode(targets, fmt, WIDTH, HEIGHT, point)
    # Integer coordinates lose up to half a unit of the coordinate range.
    tolerance = 1e-3 if fmt.coords == "unit" else 1.0
    close(F.decode(raw, fmt, WIDTH, HEIGHT, point, "fallback"), targets, tolerance)


def test_defaults_and_canonical_spec():
    assert F.parse_format("box=xywh").spec == "box=xywh,coords=int1000,layout=lines,tokens=plain"
    assert F.parse_format(" coords=unit , layout=json ").coords == "unit"


@pytest.mark.parametrize("spec", [
    "box=xyxyz", "coords=int", "coords=float", "layout=yaml", "tokens=maybe",
    "colour=red", "box", "coords=unit,tokens=special",
])
def test_bad_specs_are_refused(spec):
    with pytest.raises(ValueError):
        F.parse_format(spec)


def test_answers_in_common_wrappers():
    fmt = F.parse_format("layout=json")
    raw = ('<think>looking</think>```json\n[{"bbox_2d": [0, 0, 500, 500], '
           '"label": "car"}]\n```<|im_end|>')
    assert F.decode(raw, fmt, 200, 100, False, "x") == {"car": [[0.0, 0.0, 100.0, 50.0]]}
    # A bare array is one target, labelled with the query's category.
    assert F.decode("[0, 0, 500, 500]", fmt, 200, 100, False, "x") == {"x": [[0.0, 0.0, 100.0, 50.0]]}
    # Unfinished thinking and unparseable text give no prediction.
    assert F.decode("<think>still going", fmt, 200, 100, False, "x") == {}
    assert F.decode("I cannot find it.", fmt, 200, 100, False, "x") == {}


def test_boxes_are_sorted_and_clamped():
    fmt = F.parse_format("coords=int1000")
    assert F.decode("car: [800, 900, 100, -50]", fmt, 100, 100, False, "x") == {
        "car": [[10.0, 0.0, 80.0, 90.0]]}
    assert F.decode("car: [1200, 50]", fmt, 100, 100, True, "x") == {"car": [[100.0, 5.0]]}


def test_wrong_size_groups_are_ignored():
    fmt = F.parse_format("box=quad")
    assert F.decode("car: [1, 2, 3, 4]", fmt, 100, 100, False, "x") == {}


def record(protocol="box", dataset="COCO", category="car", family="common_detection",
           task_name=None):
    return {"dataset_name": dataset, "categories": [category], "task_name": task_name,
            "benchmark_protocol": protocol, "benchmark_family": family,
            "benchmark_dataset": dataset}


@pytest.mark.parametrize("protocol", ["box", "point"])
def test_prompt_is_base_wording_plus_instructions(protocol):
    entry = record(protocol)
    spec = "box=cxcywh,coords=unit,layout=grouped"
    base = tasks.build_prompt_for_entry(entry, "elliot-loc")
    prompt = tasks.build_prompt_for_entry(entry, "elliot-loc", spec)
    assert prompt == base + "\n" + F.instructions(F.parse_format(spec), protocol == "point")
    assert ("[x, y]" in prompt) == (protocol == "point")


def test_format_fixing_families_refuse_spec_formats():
    for family in ("qwen", "elliot", "rex-omni"):
        with pytest.raises(ValueError, match="format-neutral"):
            tasks.build_prompt_for_entry(record(), family, "box=xywh")


def test_named_formats_are_unchanged():
    entry = record()
    assert (tasks.build_prompt_for_entry(entry, "qwen", None)
            == tasks.build_prompt_for_entry(entry, "qwen", "ref_box"))
    with pytest.raises(ValueError, match="Unknown output format"):
        tasks.build_prompt_for_entry(entry, "elliot-loc", "no_such_format")


def test_run_decodes_answers_with_the_requested_format(tmp_path, monkeypatch):
    from PIL import Image

    image = tmp_path / "a.png"
    Image.new("RGB", (WIDTH, HEIGHT)).save(image)
    spec = "box=xywh,coords=unit,layout=grouped,tokens=plain"
    rows = [dict(record(), sample_id="s0", image_path="a.png", image_file=str(image),
                 gt=BOXES),
            dict(record("point"), sample_id="s1", image_path="a.png", image_file=str(image),
                 gt=POINTS)]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))

    seen = []

    class Module:
        @staticmethod
        def create_adapter(config):
            def predict_batch(records, prompts, max_new_tokens):
                seen.extend(prompts)
                return [{"raw_response": F.encode(r["gt"], spec, WIDTH, HEIGHT,
                                                  r["benchmark_protocol"] == "point"),
                         "predictions": {}} for r in records]
            return {"name": "fake", "predict_batch": predict_batch}

    monkeypatch.setitem(sys.modules, "fake_format_adapter", Module)
    monkeypatch.setitem(run.ADAPTER_MODULES, "fakefmt", "fake_format_adapter")
    output = tmp_path / "pred.jsonl"
    args = Namespace(manifest=manifest, output=output, adapter="fakefmt", adapter_config=None,
                     prompt_family="elliot-loc", output_format=spec, batch_size=8,
                     max_new_tokens=64, retry_max_new_tokens=0, shard_index=0, num_shards=1,
                     limit=0, fail_fast=True, expected_manifest_sha256=None,
                     expected_group_count=None)
    run.run(args)
    out = [json.loads(line) for line in output.read_text().splitlines()]
    close(out[0]["predictions"], BOXES, 1e-3)
    close(out[1]["predictions"], POINTS, 1e-3)
    assert all(o["output_format"] == spec for o in out)
    assert all(F.instructions(F.parse_format(spec), False).splitlines()[0] in p or
               F.instructions(F.parse_format(spec), True).splitlines()[0] in p for p in seen)
    meta = json.loads(Path(str(output) + ".meta.json").read_text())
    assert meta["output_format"] == spec


def test_output_format_conflicting_with_the_adapter_is_refused():
    args = Namespace(output_format="box=xywh")
    with pytest.raises(ValueError, match="conflicts"):
        run.resolve_output_format(args, {"output_format": "mixed_special_xyxy_grouped_all_instances_v2"})
    assert run.resolve_output_format(Namespace(output_format=None),
                                     {"output_format": "ref_box"}) == "ref_box"

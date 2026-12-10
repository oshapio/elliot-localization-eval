"""Kinds of question, prompt families and benchmark files: registries, defaults, overrides."""

import sys
from pathlib import Path

import pytest

EVALUATOR = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path(__file__).resolve().parents[2] / "evals_localization"
for path in (EVALUATOR, EVAL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import kinds
import localization_parsing as P
import tasks
from benchmarks import BENCHMARKS, Benchmark, benchmark_for
from prompts import FAMILIES
from task_types import TaskType


def row(dataset, categories, protocol="box", task_name=None):
    entry = {"dataset_name": dataset, "benchmark_dataset": dataset,
             "benchmark_protocol": protocol, "categories": categories}
    if task_name:
        entry["task_name"] = task_name
    return entry


def test_every_task_type_has_one_kind():
    assert set(kinds.KINDS) == set(TaskType)
    for kind in set(kinds.KINDS.values()):
        assert callable(kind.question) and callable(kind.parse)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_family_files_are_complete(name):
    family = FAMILIES[name]
    assert family.NAME == name
    assert {"style", "scale", "range_text"} <= set(family.COORD)
    assert set(family.TEMPLATES) <= set(TaskType)
    assert set(family.EVAL_TEMPLATES) <= set(family.TEMPLATES)
    assert callable(family.ocr_items) and callable(family.refspatial)
    assert isinstance(family.FORMAT_NEUTRAL, bool)
    assert family.parse_answer is None or callable(family.parse_answer)


def test_every_suite_benchmark_has_a_file():
    suite = {"COCO", "LVIS", "LVIS_fullval", "Dense200", "VisDrone", "DocLayNet", "M6Doc",
             "TotalText", "SROIE", "IC15", "HierText", "HumanRef", "RefCOCOg",
             "RefCOCOg_val", "RefCOCOg_test", "sspro", "screenspot_v2"}
    assert suite <= set(BENCHMARKS)


def test_unknown_dataset_gets_shared_behaviour():
    benchmark = benchmark_for("NoSuchBenchmark")
    assert type(benchmark) is Benchmark
    assert benchmark.prompt(None, "qwen", lambda: "standard") == "standard"


def test_benchmark_without_own_wording_uses_family_wording():
    entry = row("COCO", ["cat", "dog"])
    for name, family in FAMILIES.items():
        expected = family.TEMPLATES[TaskType.DETECTION].format(
            categories="cat, dog", range_text=family.COORD["range_text"])
        assert tasks.build_prompt_for_entry(entry, name) == expected


def test_humanref_wording_lives_in_its_file():
    entry = row("HumanRef", ["the man in red"])
    assert tasks.build_prompt_for_entry(entry, "rex-omni") == (
        'Detect all people matching "the man in red". Output a separate '
        'bounding box in [x0, y0, x1, y1] format for each person.')
    # Families without HumanRef wording, and its point questions, use the family's.
    assert tasks.build_prompt_for_entry(entry, "elliot") == (
        'Locate "the man in red". Return only [x1, y1, x2, y2] with coordinates in '
        'decimal values from 0 to 1.')
    point = row("HumanRef", ["the man in red"], protocol="point")
    assert tasks.build_prompt_for_entry(point, "qwen").startswith("Point to each the man in red.")


def test_humanref_keeps_every_box_other_referring_keeps_one():
    raw = "[0, 0, 500, 500] [500, 500, 1000, 1000]"
    many = P._parse(raw, row("HumanRef", ["a"]), "qwen", 100, 100)
    one = P._parse(raw, row("RefCOCOg_val", ["a"]), "qwen", 100, 100)
    assert len(many["a"]) == 2 and len(one["a"]) == 1


def test_a_benchmark_file_can_override_prompt_and_parse(monkeypatch):
    class Custom(Benchmark):
        names = ("Custom",)
        task = TaskType.DETECTION

        def prompt(self, entry, family, standard):
            return "custom: " + standard()

        def parse(self, raw, entry, family, standard):
            return {"custom": standard()}

    monkeypatch.setitem(BENCHMARKS, "Custom", Custom())
    monkeypatch.setitem(tasks.DATASET_TASKS, "Custom", TaskType.DETECTION)
    entry = row("Custom", ["cat"])
    assert tasks.build_prompt_for_entry(entry, "qwen").startswith("custom: Locate every instance")
    assert P._parse("cat: [0, 0, 1000, 1000]", entry, "elliot", 10, 10) == {
        "custom": {"cat": [[0.0, 0.0, 10.0, 10.0]]}}


def test_parsing_follows_the_kind_of_question():
    raw = "a: [0, 0, 500, 500]\nb: [500, 500, 1000, 1000]"
    detection = P._parse(raw, row("Dense200", ["a"]), "qwen", 100, 100)
    referring = P._parse(raw, row("RefCOCOg_val", ["a"]), "qwen", 100, 100)
    pointing = P._parse("[10, 20] [30, 40]", row("COCO", ["a"], protocol="point"), "qwen", 100, 100)
    assert detection == {"a": [[0.0, 0.0, 50.0, 50.0]], "b": [[50.0, 50.0, 100.0, 100.0]]}
    assert referring == {"a": [[0.0, 0.0, 50.0, 50.0]]}
    assert pointing == {"a": [[1.0, 2.0], [3.0, 4.0]]}


def test_a_family_with_its_own_notation_parses_every_kind():
    raw = "<ref>a</ref><box><0><0><500><500></box>"
    for entry in (row("Dense200", ["a"]), row("RefCOCOg_val", ["a"])):
        assert P._parse(raw, entry, "elliot-loc", 100, 100) == {"a": [[0.0, 0.0, 50.0, 50.0]]}

"""Builds the prompt for one question.

Three things decide it, each in its own place:

    task_types.py   the kind of question (detection, referring, pointing, ...)
    families/       how a model is asked each kind of question: one file per
                    prompt family, with its wording and coordinate convention
    benchmarks/     one file per benchmark: its task type, scoring, and any
                    wording of its own

This module only puts them together and appends the output format.
"""
import output_formats
from benchmarks import BENCHMARKS, benchmark_for
from families import FAMILIES
from families.elliot_loc import MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED
from task_types import ANSWER, EXPRESSION_TASKS, TaskType

COORD = {name: family.COORD for name, family in FAMILIES.items()}
MODEL_FAMILIES = tuple(FAMILIES)
# Families whose wording says nothing about the answer's format, so a spec
# output format (output_formats.py) can be appended without contradicting it.
FORMAT_NEUTRAL_FAMILIES = tuple(name for name, family in FAMILIES.items()
                                if family.FORMAT_NEUTRAL)
LOCALIZATION_PROTOCOL_ID = "localization-v5-cardinality-neutral-trained-contract"

# dataset -> task, from benchmarks/: unknown names raise, no silent detection fallback
DATASET_TASKS = {name: benchmark.task for name, benchmark in BENCHMARKS.items()
                 if benchmark.task}


def task_for_entry(entry):
    if entry.get('task_name') == 'referring':
        return TaskType.REFERRING
    if entry.get('task_name') == 'detection':
        return TaskType.DETECTION
    # point/keypoint/visual-prompt jsonls reuse the same dataset names -> sniff the entry
    if entry.get("task_name") in ("pointing", "pointing_referring"):
        return TaskType.POINTING
    if "keypoint_names" in entry:
        return TaskType.KEYPOINT
    if "visual_prompt" in entry:
        return TaskType.VISUAL_PROMPTING
    return DATASET_TASKS[entry["dataset_name"]]


def task_for_model_entry(entry, model):
    """Resolve task semantics for one model without consulting annotations."""
    protocol = entry.get("benchmark_protocol")
    task = (TaskType.POINTING if protocol == "point" else
            TaskType.GUI_POINTING if protocol == "gui" else task_for_entry(entry))
    # Rex was trained to point at GUI elements. The other reference families use
    # a box, whose centre is legal under the GUI scorer.
    if task is TaskType.GUI_POINTING and model != "rex-omni":
        task = TaskType.GUI_DETECTION
    return task


def answer_shape(task):
    """"boxes", "points", ... for a task type (task_types.ANSWER)."""
    return ANSWER[task]


def build_prompt(task, model, categories=None, expression=None, keypoints=None,
                 visual_prompt=None, eval_protocol=False):
    """A family's wording for one task type, filled in."""
    family = FAMILIES[model]
    if task not in family.TEMPLATES:
        raise KeyError(model)
    template = family.TEMPLATES[task]
    if eval_protocol:
        template = family.EVAL_TEMPLATES.get(task, template)
    cats = ", ".join(categories) if isinstance(categories, (list, tuple)) else categories
    values = {
        "categories": cats,
        "expression": expression if expression is not None else cats,
        "range_text": family.COORD["range_text"],
        "keypoints": ", ".join(keypoints) if keypoints else None,
        "visual_prompt": visual_prompt,
    }
    needed = {k: v for k, v in values.items() if "{" + k + "}" in template}
    missing = [k for k, v in needed.items() if v is None]
    if missing:
        raise ValueError(f"{task.value}/{model}: missing template values {missing}")
    return template.format(**needed)


def _family_prompt(entry, model, categories):
    """The family's wording for the row's kind of question."""
    family = FAMILIES[model]
    # These are supplied-transcription localization queries, not generic OCR
    # spotting prompts; each family words them itself.
    if entry.get("benchmark_family") == "ocr_localization":
        return family.ocr_items(categories)
    task = task_for_model_entry(entry, model)
    kwargs = ({"expression": categories[0]} if task in EXPRESSION_TASKS
              else {"categories": categories})
    if task is TaskType.KEYPOINT:
        kwargs["keypoints"] = entry.get("keypoint_names")
    if task is TaskType.VISUAL_PROMPTING:
        kwargs["visual_prompt"] = entry.get("visual_prompt")
    return build_prompt(task, model, eval_protocol=True, **kwargs)


def _base_prompt_for_entry(entry, model):
    """Build task/model wording from prompt-safe record fields only."""
    spec = entry.get("evaluation") or {}
    categories = entry["categories"]
    categories = [categories] if isinstance(categories, str) else list(categories)

    # RefSpatial supplies the benchmark question itself; the family adds its
    # answer instruction.
    if spec.get("metric") == "refspatial_accuracy":
        return FAMILIES[model].refspatial(spec["question"].strip())

    benchmark = benchmark_for(entry.get("dataset_name"))
    return benchmark.prompt(entry, model, lambda: _family_prompt(entry, model, categories))


def build_prompt_for_entry(entry, model, output_format=None):
    """Compile one complete prompt; annotations are intentionally unnecessary."""
    if model not in MODEL_FAMILIES:
        raise ValueError(f"Unknown prompt model family: {model}")
    prompt = _base_prompt_for_entry(entry, model)
    if output_format in (None, "ref_box"):
        return prompt
    if output_format in (MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED):
        if model != "elliot-loc":
            raise ValueError(f"{output_format} is only defined for elliot-loc")
        return FAMILIES[model].with_output_format(entry, prompt, output_format)
    if output_formats.is_spec(output_format):
        if model not in FORMAT_NEUTRAL_FAMILIES:
            raise ValueError(
                f"Spec output formats need a format-neutral prompt family "
                f"{FORMAT_NEUTRAL_FAMILIES}; {model!r} already fixes its answer format")
        fmt = output_formats.parse_format(output_format)
        point = entry.get("benchmark_protocol") == "point"
        return prompt + "\n" + output_formats.instructions(fmt, point)
    raise ValueError(f"Unknown output format: {output_format}")

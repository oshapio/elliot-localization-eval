"""Referring to all matches: one description, several targets (HumanRef).

Asked:   the family's referring-all wording, with the row's expression.
Answer:  every box the model lists.
Scored:  Rex-Omni F1 over IoU 0.50:0.95 (scorers.rex_f1).
"""
import localization_parsing as P
import prompts
from task_types import TaskType

TASKS = (TaskType.REFERRING_ALL,)


def question(entry, family, categories, task):
    return prompts.fill(TaskType.REFERRING_ALL, family, expression=categories[0],
                        eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)

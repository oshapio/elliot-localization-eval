"""LVIS v1 val (Rex-Omni box_eval and point_eval). Boxes are scored with the
official LVIS AP."""
from task_types import TaskType

from .base import Benchmark


class LVIS(Benchmark):
    names = ("LVIS",)
    task = TaskType.DETECTION
    box_scorer = "fasteval"
    official_gt = "missing_annotaitons/lvis_v1_val_with_filename2.json"


class LVISFullVal(Benchmark):
    """The name LVIS point rows carry."""
    names = ("LVIS_fullval",)
    task = TaskType.DETECTION
    box_scorer = "fasteval"

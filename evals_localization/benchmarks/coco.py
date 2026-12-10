"""COCO val2017 (Rex-Omni box_eval and point_eval). Boxes are scored with the
official COCO AP."""
from task_types import TaskType

from .base import Benchmark


class COCO(Benchmark):
    names = ("COCO",)
    task = TaskType.DETECTION
    box_scorer = "fasteval"
    official_gt = "coco/instances_val2017.json"

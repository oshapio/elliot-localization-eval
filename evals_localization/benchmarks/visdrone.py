"""VisDrone drone imagery, dense small objects (Rex-Omni box_eval and point_eval)."""
from task_types import TaskType

from .base import Benchmark


class VisDrone(Benchmark):
    names = ("VisDrone",)
    task = TaskType.DETECTION

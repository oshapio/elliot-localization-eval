"""Dense-object detection, 200 categories (Rex-Omni box_eval and point_eval)."""
from task_types import TaskType

from .base import Benchmark


class Dense200(Benchmark):
    names = ("Dense200",)
    task = TaskType.DETECTION

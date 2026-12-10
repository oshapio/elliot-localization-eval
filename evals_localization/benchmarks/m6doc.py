"""M6Doc document layout regions (Rex-Omni box_eval). Its rows' task_name,
referring_object_detection, makes the Rex-Omni scorer match boxes label-agnostic;
the question is plain detection."""
from task_types import TaskType

from .base import Benchmark


class M6Doc(Benchmark):
    names = ("M6Doc",)
    task = TaskType.DETECTION

"""DocLayNet document layout regions (Rex-Omni box_eval)."""
from task_types import TaskType

from .base import Benchmark


class DocLayNet(Benchmark):
    names = ("DocLayNet",)
    task = TaskType.DETECTION

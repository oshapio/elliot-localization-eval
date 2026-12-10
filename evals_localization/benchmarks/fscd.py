"""FSCD test (visual prompting: find objects like the reference boxes). Not in the
fixed suite."""
from task_types import TaskType

from .base import Benchmark


class FSCD(Benchmark):
    names = ("FSCD_test",)
    task = TaskType.VISUAL_PROMPTING

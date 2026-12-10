"""RefCOCOg (umd splits): one expression, one target box. Also scored by the
accuracy of the first box at IoU 0.5."""
from task_types import TaskType

from .base import Benchmark


class RefCOCOg(Benchmark):
    names = ("RefCOCOg", "RefCOCOg_val", "RefCOCOg_test")
    task = TaskType.REFERRING
    extra_metrics = ("Acc@IoU0.5",)

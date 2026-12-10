"""IC15 text localization (Rex-Omni box_eval): boxes for supplied transcriptions,
asked in chunks of at most ten (ocr_items() in families/)."""
from task_types import TaskType

from .base import Benchmark


class IC15(Benchmark):
    names = ("IC15",)
    task = TaskType.OCR_BOX

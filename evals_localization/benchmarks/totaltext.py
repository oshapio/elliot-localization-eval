"""TotalText text localization (Rex-Omni box_eval): boxes for supplied transcriptions,
asked in chunks of at most ten (kinds/ocr.py)."""
from task_types import TaskType

from .base import Benchmark


class TotalText(Benchmark):
    names = ("TotalText",)
    task = TaskType.OCR_BOX

"""AP-10K animal keypoints. Not in the fixed suite."""
from task_types import TaskType

from .base import Benchmark


class AP10K(Benchmark):
    names = ("ap10k",)
    task = TaskType.KEYPOINT

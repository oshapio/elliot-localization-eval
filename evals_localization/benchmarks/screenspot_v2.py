"""ScreenSpot-v2 GUI grounding: a click on the described element counts when it
lands inside the element's box."""
from task_types import TaskType

from .base import Benchmark


class ScreenSpotV2(Benchmark):
    names = ("screenspot_v2",)
    task = TaskType.GUI_POINTING

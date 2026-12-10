"""ScreenSpot-Pro GUI grounding: a click on the described element counts when it
lands inside the element's box. The legacy runner scores it with ScreenSpot-Pro's
own scorer (vendored sspro_metric)."""
from task_types import TaskType

from .base import Benchmark


class ScreenSpotPro(Benchmark):
    names = ("sspro",)
    task = TaskType.GUI_POINTING
    box_scorer = "sspro"

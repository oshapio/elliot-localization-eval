"""RefCOCO and RefCOCO+ (unc splits): one expression, one target box. The rows
say their task themselves; listed for the accuracy of the first box at IoU 0.5."""
from .base import Benchmark


class RefCOCO(Benchmark):
    names = ("RefCOCO_val", "RefCOCO_testA", "RefCOCO_testB")
    extra_metrics = ("Acc@IoU0.5",)


class RefCOCOPlus(Benchmark):
    names = ("RefCOCO+_val", "RefCOCO+_testA", "RefCOCO+_testB")
    extra_metrics = ("Acc@IoU0.5",)

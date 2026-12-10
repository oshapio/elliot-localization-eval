"""The kinds of question a localization benchmark asks, and the answer each expects.

Every prompt family (families/) words each task type its own way; every benchmark
(benchmarks/) says which task type its questions are.
"""
from enum import Enum


class TaskType(Enum):
    DETECTION = "detection"
    REFERRING = "referring"
    POINTING = "pointing"
    VISUAL_PROMPTING = "visual_prompting"
    KEYPOINT = "keypoint"
    OCR_BOX = "ocr_box"
    OCR_POLYGON = "ocr_polygon"
    GUI_DETECTION = "gui_grounding"
    GUI_POINTING = "gui_pointing"


# The shape of an answer to each task type.
ANSWER = {
    TaskType.DETECTION: "boxes",
    TaskType.REFERRING: "boxes",
    # protocol: COCO/LVIS/VisDrone pointing queries ONE category at a time
    TaskType.POINTING: "points",
    TaskType.VISUAL_PROMPTING: "boxes",
    TaskType.KEYPOINT: "keypoints",
    # scoring matches predicted TRANSCRIPTIONS as labels (joint spotting+recognition)
    TaskType.OCR_BOX: "boxes_with_text",
    TaskType.OCR_POLYGON: "polygons_with_text",
    TaskType.GUI_DETECTION: "boxes",
    TaskType.GUI_POINTING: "points",
}

# Task types whose question is one expression rather than a list of categories.
EXPRESSION_TASKS = (TaskType.REFERRING, TaskType.GUI_DETECTION, TaskType.GUI_POINTING)

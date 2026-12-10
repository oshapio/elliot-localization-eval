"""What every benchmark has, with the shared behaviour as the default."""


class Benchmark:
    # dataset_name values of this benchmark's rows (one benchmark may have splits)
    names = ()
    # Task type (task_types.TaskType) of its box and GUI questions, or None when its
    # rows always say it themselves. Rows whose task_name says referring/detection/
    # pointing, and keypoint or visual-prompt rows, are typed by the row in any case.
    task = None
    # Referring answers keep their first box only, unless the benchmark has several
    # targets per question.
    keep_all_boxes = False
    # Metrics added to the Rex-Omni box scores ("Acc@IoU0.5").
    extra_metrics = ()
    # "rex" (Rex-Omni F1 sweep), "fasteval" (official COCO/LVIS AP via FastEvaluate)
    # or "sspro" (ScreenSpot-Pro scorer).
    box_scorer = "rex"
    # FastEvaluate ground truth, relative to the EvalData root.
    official_gt = None

    def prompt(self, entry, family, standard):
        """The question sent for one row. standard() builds it the shared way: by the
        row's kind of question (kinds/), in the family's wording (prompts/)."""
        return standard()

    def parse(self, raw, entry, family, standard):
        """The model's answer as {label: [box or point, ...]} in pixels. standard()
        parses it the shared way, by the row's kind of question (kinds/)."""
        return standard()

    def score(self, rows, standard):
        """Metrics for all rows of one protocol. standard() is the shared scorer for
        the protocol (evaluator/score.py)."""
        return standard()

"""HumanRef (Rex-Omni box_eval and point_eval): one expression can match several
people, so every box counts, and Rex-Omni and Qwen are asked for all matching
people in the wording of the completed baseline evaluations."""
from kinds import pointing, referring
from scorers import rex_f1

from .base import Benchmark, Protocol


WORDING = {
    "rex-omni": ('Detect all people matching "{expression}". Output a separate '
                 'bounding box in [x0, y0, x1, y1] format for each person.'),
    "qwen": ('Locate all people matching "{expression}". Return a JSON list '
             'with bbox_2d and label for every matching person. Use coordinates '
             'from 0 to 1000 and the description as label.'),
}


class HumanRef(Benchmark):
    names = ("HumanRef",)
    box = Protocol(referring, rex_f1)
    point = Protocol(pointing, rex_f1)
    keep_all_boxes = True

    def prompt(self, entry, family, standard):
        if family in WORDING and entry.get("benchmark_protocol") != "point":
            categories = entry["categories"]
            expression = categories if isinstance(categories, str) else list(categories)[0]
            return WORDING[family].format(expression=expression)
        return standard()

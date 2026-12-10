"""Prompt families: how each model is asked, one file per family.

A family file holds everything particular to how one kind of model is prompted:

    NAME            the family's name, as configs and recipes give it
    COORD           its coordinate convention (style, scale, wording of the range)
    TEMPLATES       its wording for each task type it supports (task_types.py);
                    {categories}, {expression}, {range_text}, {keypoints} and
                    {visual_prompt} are filled in from the question
    EVAL_TEMPLATES  wording that replaces TEMPLATES where the family's own
                    published evaluation used different text
    ocr_items()     wording for "locate these supplied text items" (OCR benchmarks)
    refspatial()    the RefSpatial benchmark question, with any answer instruction
    FORMAT_NEUTRAL  True when the wording says nothing about the answer's format,
                    so an output format (output_formats.py) can be appended

Benchmarks do not carry wording; one that needs its own says so in its file
(benchmarks/humanref.py). A new model needs one new file here, listed below.
"""
from . import elliot, elliot_loc, qwen, rex_omni

FAMILIES = {family.NAME: family for family in (rex_omni, qwen, elliot, elliot_loc)}

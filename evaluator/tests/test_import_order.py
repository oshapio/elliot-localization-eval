"""Every evaluator module imports on its own, whichever is imported first."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULES = ["scorers", "kinds", "benchmarks", "prompts", "tasks", "localization_parsing",
           "task_types", "output_formats"]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_first(module):
    code = (f"import sys; sys.path[:0] = [{str(ROOT / 'evals_localization')!r}]; "
            f"import {module}")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_score_cli_starts():
    result = subprocess.run([sys.executable, str(ROOT / "evaluator/score.py"), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

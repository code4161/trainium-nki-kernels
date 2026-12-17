"""Runs inside the simulator container (tools/test.sh).

Every kernel must pass the strict-v2 checker, and every planted bug in
tests/mutants must FAIL it. A checker that cannot fail proves nothing, so the
mutants are the evidence that a pass means something.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from grade import grade  # noqa: E402
from tasks import TASKS  # noqa: E402

MUTANTS = sorted((ROOT / "tests" / "mutants").glob("*.py"))


@pytest.mark.parametrize("name", sorted(TASKS))
def test_kernel_passes_strict_v2(name):
    verdict = grade(name, str(ROOT / "kernels" / f"{name}.py"), "strict-v2")
    assert verdict["passed"], verdict["error"]


@pytest.mark.parametrize("path", MUTANTS, ids=[p.stem for p in MUTANTS])
def test_planted_bug_is_rejected(path):
    task = path.stem.split("__")[0]
    # A mutant must run: one that crashes the simulator tests the compiler, not the checker.
    verdict = grade(task, str(path), "strict-v2")
    assert not verdict["passed"], f"checker accepted a planted bug: {path.stem}"
    assert verdict.get("kind") != "simulator error", verdict["error"]


def test_every_task_has_a_kernel():
    assert sorted(p.stem for p in (ROOT / "kernels").glob("*.py")) == sorted(TASKS)

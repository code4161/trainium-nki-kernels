"""Runs in the container: for each planted bug, name the first check that rejects it."""
import sys, glob, os
sys.path.insert(0, "/work/bench")
import numpy as np, probes
from check import checkers, run, stress
import importlib.util
for path in sorted(glob.glob("/work/tests/mutants/*.py")):
    stem = os.path.basename(path)[:-3]; task = stem.split("__")[0]
    spec = importlib.util.spec_from_file_location("m", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    first = None
    try:
        for case in checkers(task)["strict"]:
            if not run(mod.kernel, task, **case):
                first = f"strict: shapes {case['shapes']} profile {case['profile']}"; break
        if first is None:
            for prof, shapes in probes.cases(task):
                d = stress(mod.kernel, task, shapes, prof)
                if d: first = f"probe {prof}: {d[:90]}"; break
    except Exception as e:
        first = "ERROR " + str(e).splitlines()[0][:100]
    print(f"{stem:<34} {first or 'ACCEPTED (checker missed it)'}")

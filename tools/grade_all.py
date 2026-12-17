"""Grade every kernel in kernels/ with the strict-v2 checker, inside the simulator container.

Run from the repo root:  python3 tools/grade_all.py [task ...]
The container has no network, a read-only filesystem and no capabilities.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "nki-kernels-sim"

INNER = r"""
import json, sys, time
sys.path.insert(0, "/work/bench")
from grade import grade
from tasks import TASKS
names = sys.argv[1:] or sorted(TASKS)
for name in names:
    t = time.time()
    v = grade(name, f"/work/kernels/{name}.py", "strict-v2")
    v["task"] = name
    v["seconds"] = round(time.time() - t, 1)
    print("VERDICT " + json.dumps(v), flush=True)
"""


def main(names):
    cmd = ["docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none", "--read-only",
           "--tmpfs", "/tmp", "--cap-drop", "ALL", "--memory", "4g",
           "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONWARNINGS=ignore",
           "-v", f"{ROOT}:/work:ro", IMAGE, "python", "-c", INNER, *names]
    done = subprocess.run(cmd, capture_output=True, text=True)
    verdicts = [json.loads(line[8:]) for line in done.stdout.splitlines() if line.startswith("VERDICT ")]
    if not verdicts:
        sys.exit("grader produced no verdict:\n" + done.stderr[-2000:])
    for v in verdicts:
        mark = "PASS" if v["passed"] else "FAIL"
        print(f"{mark}  {v['task']:<15} {v['seconds']:>6}s  {v['error'][-600:] if not v['passed'] else ''}")
    passed = sum(v["passed"] for v in verdicts)
    print(f"\n{passed}/{len(verdicts)} passed (strict-v2)")
    (ROOT / "results.json").write_text(json.dumps(verdicts, indent=1) + "\n") if not names else None
    sys.exit(0 if passed == len(verdicts) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])

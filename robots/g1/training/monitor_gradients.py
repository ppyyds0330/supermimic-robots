"""Track persistent actor gradient anomalies in the active run's numeric log."""

import argparse
import json
import math
import mmap
import re
import statistics
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--arm", action="store_true")
args = parser.parse_args()
run = args.run
log_path = run / "train.log"
state_path = run / "gradient_monitor.json"
event_path = run / "gradient_stop_trigger.json"
metric = re.compile(rb"Learning iteration\s+(\d+)/\d+|Policy/grad_norm:[ \t]+([^ \t\r\n\x1b]+)")
nonfinite_error = re.compile(rb"FloatingPointError: policy update \d+: Policy/grad_norm is nonfinite")


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def observations(buffer, start, end, iteration=0):
    for match in metric.finditer(buffer, start, end):
        if match.group(1) is not None:
            iteration = int(match.group(1)) * 10
        else:
            yield (iteration, float(match.group(2)))


with log_path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as log:
    end = log.rfind(b"\n") + 1
    if args.arm:
        baseline = list(observations(log, max(0, end - 120 * 2**20), end))[-1000:]
        assert len(baseline) >= 200 and all(math.isfinite(value) and value > 0 for _, value in baseline)
        values = sorted(value for _, value in baseline)
        median = statistics.median(values)
        armed = {
            "offset": end, "iteration": baseline[-1][0], "norm": baseline[-1][1],
            "baseline_samples": len(values), "median": median, "min": min(values),
            "max": max(values), "high_threshold": max(100 * median, 5 * max(values)),
            "low_threshold": median * 0.001, "high_windows": 5, "low_windows": 30,
            "high_streak": [], "low_streak": [], "time": time.time(),
        }
        save(state_path, armed)
        print(f"GRAD_ARMED median={median:.4f} min={min(values):.4f} max={max(values):.4f}")
        print(f"GRAD_LIMITS {armed['high_threshold']:.5g} {armed['low_threshold']:.5g}")
        sys.exit(0)

    state = json.loads(state_path.read_text())
    evidence = None
    for iteration, norm in observations(log, state["offset"], end, state["iteration"]):
        record = {"iteration": iteration, "norm": norm if math.isfinite(norm) else str(norm)}
        state["iteration"], state["norm"], state["time"] = iteration, record["norm"], time.time()
        if not math.isfinite(norm):
            evidence = ("nonfinite", [record])
            break
        if norm >= state["high_threshold"]:
            state["high_streak"].append(record)
            state["low_streak"].clear()
        elif norm <= state["low_threshold"]:
            state["low_streak"].append(record)
            state["high_streak"].clear()
        else:
            state["high_streak"].clear()
            state["low_streak"].clear()
        if len(state["high_streak"]) >= state["high_windows"]:
            evidence = ("exploding", state["high_streak"])
            break
        if len(state["low_streak"]) >= state["low_windows"]:
            evidence = ("vanishing", state["low_streak"])
            break

    if evidence is None and nonfinite_error.search(log, max(state["offset"], end - 2**20), end):
        evidence = ("nonfinite", [{"iteration": state["iteration"], "norm": "nonfinite",
                                   "source": "training loss guard traceback"}])
    state["offset"] = end
    save(state_path, state)
    if evidence is not None:
        kind, samples = evidence
        save(event_path, {"kind": kind, "samples": samples, "run": str(run),
                          "high_threshold": state["high_threshold"],
                          "low_threshold": state["low_threshold"],
                          "observed_at_unix": time.time()})
        print(f"GRAD_STOP {kind} {samples[-1]['iteration']} {samples[-1]['norm']}")
    else:
        print(f"GRAD_OK {state['iteration']} {state['norm']} {time.time() - state['time']:.1f}")

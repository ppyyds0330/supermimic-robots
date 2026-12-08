"""Recover numeric training metrics from the original console log."""

import argparse
import csv
import json
import math
import mmap
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
run = parser.parse_args().run
labels = ("Loss/state", "Policy/reward", "Policy/grad_norm", "Policy/value_function")
pattern = re.compile(rb"Learning iteration\s+(\d+)/\d+|(Loss/state|Policy/reward|Policy/grad_norm|Policy/value_function):[ \t]+(\S+)")
rows = {}
index = 0
with (run / "train.log").open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as log:
    for match in pattern.finditer(log):
        if match[1] is not None:
            index = int(match[1]) * 10
        else:
            rows.setdefault(index, {})[match[2].decode()] = float(match[3])
assert len(rows) > 31_000 and max(rows) >= 319_980
with (run / "training_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["vector_step", *labels])
    writer.writeheader()
    for step, values in rows.items():
        writer.writerow(dict(vector_step=step, **values))

colors = ["#196783", "#12664A", "#7C3B65", "#BE621F"]
titles = ["World-model state loss", "Imagined policy reward", "Actor gradient norm before clipping", "Critic value loss"]
figure, axes = plt.subplots(2, 2, figsize=(11.2, 6.6), sharex=True, constrained_layout=True)
figure.suptitle("Unitree G1 SuperMimic — BONES-SEED, 320k vector iterations", fontsize=13)
health = {"gradient_stop_triggered": (run / "gradient_stop_trigger.json").exists()}
for index, (ax, metric, title, color) in enumerate(zip(axes.flat, labels, titles, colors, strict=True)):
    paired = [(step, d[metric]) for step, d in rows.items() if metric in d]
    finite = [(step, value) for step, value in paired if math.isfinite(value)]
    x = np.asarray([step for step, _ in finite]) / 1000
    y = np.asarray([value for _, value in finite])
    summary = {"samples": len(paired), "nonfinite": len(paired) - len(finite),
               "min": float(y.min()), "median": float(statistics.median(y)),
               "max": float(y.max()), "last": float(y[-1])}
    health[metric] = summary
    window = 151
    ax.plot(x, y, color=color, alpha=.24, linewidth=.65)
    kernel = np.ones(window) / window
    smoothed = np.convolve(y, kernel, mode="valid")
    ax.plot(x[window//2:-(window//2)], smoothed, color=color, linewidth=1.25)
    if index != 1 and np.all(y > 0):
        ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(alpha=.20, linewidth=.55)
    ax.set_xlim(0, 320)
for ax in axes[1]:
    ax.set_xlabel("Vector iterations (thousands)")
figure.savefig(run / "training_metrics.png", dpi=165)
plt.close(figure)
(run / "training_health.json").write_text(json.dumps(health, indent=2, allow_nan=False) + "\n")
print("TRAINING_METRICS", len(rows), health["Policy/grad_norm"], flush=True)

"""Track one complete Appendix D single-GPU run and verify its final weights."""

import functools
import hashlib
import json
import os
import random
import runpy
import statistics
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from supermimic.runners import supermimic_runner as recipe

ROOT = Path(__file__).resolve().parents[1]
TARGET = 320_000
out = Path(os.environ["G1_FULL_RUN"]).resolve()
out.mkdir(parents=True, exist_ok=True)
if (out / "final").exists() or (out / ".final.incomplete").exists():
    raise SystemExit("Choose a fresh G1_FULL_RUN directory.")
data_dir = Path(os.environ.get("G1_PAPER_DATA_DIR", ROOT / "data/packed/bones-seed-g1-paper")).resolve()
manifest = json.loads((data_dir / "manifest_summary.json").read_text())
smoke_record = Path(os.environ.get("G1_SMOKE_COMPARISON", ROOT / "results/training/smoke_comparison.json"))
reference = json.loads(smoke_record.read_text(encoding="utf-8"))["paper"]
source = Path(recipe.__file__).resolve().parents[1] / "scripts/train.py"
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.reset_peak_memory_stats()

started = time.monotonic()
progress_clock = None
last_completed = 0
rates = deque(maxlen=8)
counts = {"world_model": 0, "policy": 0}
config = {}
original_run = recipe.SuperMimicRunner.run
original_step = recipe.SuperMimicRunner.step
original_cleanup = recipe.SuperMimicRunner._cleanup


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def progress(phase, step, error=None):
    global progress_clock, last_completed
    now = time.monotonic()
    last_completed = step
    if phase == "rolling":
        if progress_clock is not None and step >= 1000:
            prior_step, prior_clock = progress_clock
            rates.append((step - prior_step) / (now - prior_clock))
        progress_clock = (step, now)
    speed = statistics.median(rates) if rates else None
    projected = speed or reference["median_iterations_per_s"]
    receipt = {
        "phase": phase, "completed_vector_iterations": step, "target": TARGET,
        "updates": counts, "elapsed_s": now - started,
        "recent_iterations_per_s": speed,
        "estimated_remaining_seconds": (TARGET - step) / projected,
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "error": error,
    }
    write_json(out / "progress.json", receipt)
    with (out / "progress.jsonl").open("a") as f:
        f.write(json.dumps(receipt) + "\n")


def inspect_update(update, kind):
    @functools.wraps(update)
    def measured(*args, **kwargs):
        values = update(*args, **kwargs)
        counts[kind] += 1
        if counts[kind] == 1 or counts[kind] % 100 == 0:
            for name, value in values.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    if not torch.isfinite(value).all().item():
                        raise FloatingPointError(f"{kind} update {counts[kind]}: {name} is nonfinite")
        return values
    return measured


def monitored_run(self):
    wm = self.world_model_learner
    policy = self.policy_learner
    assert self.cfg.max_iterations == TARGET
    assert (self.env.num_envs, self.cfg.buffer_size, self.cfg.actor_obs, self.cfg.history_length) == (
        4096, 1000, "proprio", 10,
    )
    assert (self.cfg.wm.horizon, self.cfg.wm.batch_size, self.cfg.wm.num_batches) == (8, 2048, 10)
    assert (self.cfg.policy.horizon, self.cfg.policy.batch_size, self.cfg.policy.gamma, self.cfg.policy.lam) == (
        32, 4096, 0.99, 0.95,
    )
    assert (self.cfg.wm.lr, self.cfg.policy.lr, self.cfg.policy.beta2) == (2e-4, 2e-4, 0.95)
    assert self.cfg.replay_ratio == 16
    assert (self.cfg.cosine_decay_iterations, self.cfg.cosine_min_ratio,
            self.cfg.collection_action_noise) == (250_000, 0.03, 0.1)
    assert self.motion.time_step_total == manifest["total_frames"]
    assert len(self.motion.motion_names) == manifest["clips"]
    assert self.motion_cmd.frames_per_bin == 50
    assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    opts = wm.optimizers + policy.actor_optimizers + policy.critic_optimizers
    assert all(type(opt) is torch.optim.Adam for opt in opts)
    config.update(reference["config"])
    config.update(target_iterations=TARGET, seed=0, dataset=str(data_dir),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  archive_sha256=manifest["archive_sha256"])
    write_json(out / "run_config.json", config)
    wm.update = inspect_update(wm.update, "world_model")
    policy.update = inspect_update(policy.update, "policy")
    return original_run(self)


def monitored_step(self):
    step = self._paper_iteration
    if step % 250 == 0:
        progress("rolling", step)
    return original_step(self)


def final_checkpoints(self):
    assert self._paper_iteration + 1 == TARGET
    assert counts["world_model"] == counts["policy"] and counts["policy"] > 0
    progress("validating", TARGET)
    staging = out / ".final.incomplete"
    final = out / "final"
    staging.mkdir()
    states = {
        "world_model.pt": self._wm.bundle(),
        "actor.pt": self.policy_learner.actor.state_dict(),
        "critic.pt": self.policy_learner.critic.state_dict(),
    }
    checkpoints = {}
    for name, state in states.items():
        path = staging / name
        torch.save(state, path)
        assert path.stat().st_size > 1000
        pending = [torch.load(path, map_location="cpu", weights_only=True)]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
            elif torch.is_tensor(value) and value.is_floating_point():
                assert torch.isfinite(value).all().item(), f"Nonfinite tensor in {name}"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checkpoints[name] = {"path": str(final / name), "bytes": path.stat().st_size, "sha256": digest}
    staging.rename(final)
    write_json(out / "final_checkpoints.json", checkpoints)
    original_cleanup(self)


def local_checkpoint(files):
    print(f"Saved {len(files)} periodic checkpoint files", flush=True)


recipe.SuperMimicRunner.run = monitored_run
recipe.SuperMimicRunner.step = monitored_step
recipe.SuperMimicRunner._cleanup = final_checkpoints
recipe.log_model_artifact = local_checkpoint
sys.argv = [str(source), *sys.argv[1:]]
progress("initializing", 0)
try:
    runpy.run_path(str(source), run_name="__main__")
    assert last_completed == TARGET and (out / "final_checkpoints.json").is_file()
    receipt = {
        "status": "complete", "completed_vector_iterations": TARGET,
        "updates": counts, "wall_seconds_excluding_imports": time.monotonic() - started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "steady_iterations_per_s_final_window": statistics.median(rates) if rates else None,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "dataset_clips": manifest["clips"], "dataset_hours": manifest["hours"],
        "archive_sha256": manifest["archive_sha256"], "config": config,
        "checkpoints": json.loads((out / "final_checkpoints.json").read_text()),
        "iteration_log": str(out / "progress.jsonl"),
        "smoke_comparison": str(smoke_record),
    }
    write_json(out / "full_result.json", receipt)
    progress("complete", TARGET)
    print(f"FULL_RESULT complete {TARGET=} {counts=}", flush=True)
except BaseException as error:
    progress("failed", last_completed, type(error).__name__)
    raise

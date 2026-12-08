"""Run the fixed G1 paper checkpoint in deterministic closed-loop simulation."""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS

import supermimic.tasks  # noqa: F401 - registers the G1 task
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td


ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "local_artifacts"
BASELINE_CLIPS = ("walk_turn", "jog_stop_turn", "dance")
DATASET = ROOT / "data" / "packed" / "bones-seed-g1-paper"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class PackedReferences:
    """Work on one batch of packed references at a time."""

    def __init__(self, dataset):
        self.ends = np.load(dataset / "motion_ends.npy")
        self.starts = np.r_[0, self.ends[:-1]]
        self.lengths = self.ends - self.starts
        self.names = read_json(dataset / "motion_names.json")
        self.joint_names = read_json(dataset / "joint_names.json")
        self.fps = np.load(dataset / "fps.npy")
        self.fields = {name: np.load(dataset / f"{name}.npy", mmap_mode="r")
                       for name in MOTION_FIELDS}
        baseline = read_json(ROOT / "results" / "training" / "dataset_summary.json")
        if len(self.ends) != baseline["clips"] or self.ends[-1] != baseline["total_frames"]:
            raise ValueError("Packed counts differ from the training records.")
        if len(set(self.names)) != len(self.ends) or float(self.fps.item()) != 50.0:
            raise ValueError("Unexpected packed motion names or rate.")

    def write(self, indices, dest):
        lengths = self.lengths[indices]
        ends = np.cumsum(lengths)
        starts = np.r_[0, ends[:-1]]
        names = [self.names[index] for index in indices]
        for name, field in self.fields.items():
            target = np.lib.format.open_memmap(
                dest / f"{name}.npy", mode="w+", dtype=field.dtype,
                shape=(int(ends[-1]), *field.shape[1:]),
            )
            for offset, end, index in zip(starts, ends, indices, strict=True):
                target[offset:end] = field[self.starts[index]:self.ends[index]]
            del target
        np.save(dest / "motion_ends.npy", ends)
        np.save(dest / "fps.npy", self.fps)
        write_json(dest / "joint_names.json", self.joint_names)
        write_json(dest / "motion_names.json", names)
        return names


@torch.inference_mode()
def evaluate_batch(source, labels, device, run_config, checkpoints):
    cfg = load_env_cfg(run_config["task"], play=True)
    cfg.auto_reset = True
    motion = cfg.commands["motion"]
    motion.motion_file = source
    motion.joint_position_range = (0.0, 0.0)
    motion.pose_range = {}
    motion.velocity_range = {}
    cfg.observations["actor"].enable_corruption = False
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    cfg.events["base_com"].params["ranges"] = {axis: (0.0, 0.0) for axis in range(3)}
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)

    count = len(labels)
    env = create_env(cfg, count, device)
    try:
        raw = env.unwrapped
        command = raw.command_manager.get_term("motion")
        robot = raw.scene["robot"]
        if abs(raw.step_dt - 0.02) > 1e-8 or command.motion.fps != 50.0:
            raise ValueError("Expected 50 Hz control and 50 Hz motion.")

        runner = SuperMimicRunnerCfg(
            actor_obs=run_config["actor_observation"], history_length=run_config["history"],
        )
        world_model = build_world_model(runner, env, device)
        world_model.load_bundle(checkpoints["world_model"])
        actor = build_actor(runner, world_model, device)
        actor.load_state_dict(checkpoints["actor"], strict=True)
        actor.eval()

        env.reset()
        ids = torch.arange(count, device=device)
        ends = command.motion.motion_ends
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        lengths = ends - starts
        if len(ends) != count or int(lengths.min()) < 2:
            raise ValueError("Expected one complete reference clip in each environment.")
        # The pinned reset_to_frame applies a scalar. Apply the same reset to
        # all environments at once with each clip's own first frame.
        command.set_time_steps(ids, starts)
        command._write_reference_state_to_sim(
            ids, command.body_pos_w[:, 0], command.body_quat_w[:, 0],
            command.body_lin_vel_w[:, 0], command.body_ang_vel_w[:, 0],
            command.joint_pos, command.joint_vel,
        )
        raw.scene.write_data_to_sim()
        raw.sim.forward()
        raw.sim.sense()
        command.update_relative_body_poses()
        raw.obs_buf = raw.observation_manager.compute(update_history=True)
        obs = env.get_observations()
        history = obs["actor"].unsqueeze(1).repeat(1, runner.history_length, 1)

        alive = torch.ones(count, dtype=torch.bool, device=device)
        errors = {name: torch.zeros(count, device=device)
                  for name in ("pelvis_xy", "joint_squared", "reward")}
        recorded = torch.zeros_like(lengths)
        term_manager = raw.termination_manager
        term_names = tuple(term_manager.active_terms)
        term_flags = torch.zeros((count, len(term_names)), dtype=torch.bool, device=device)
        invalid = torch.zeros_like(alive)
        for frame in range(int(lengths.max())):
            active = alive & (frame < lengths)
            invalid |= active & (command.time_steps != starts + frame)
            recorded += active
            position_error = command.robot_anchor_pos_w - command.anchor_pos_w
            joint_error = robot.data.joint_pos - command.joint_pos
            errors["pelvis_xy"] += torch.where(
                active, torch.linalg.vector_norm(position_error[:, :2], dim=1), 0.0)
            errors["joint_squared"] += torch.where(active, joint_error.square().mean(dim=1), 0.0)
            stepping = alive & (frame + 1 < lengths)
            if not stepping.any():
                break

            goal = extract_actor_goal(obs["goal"])
            action = actor(build_actor_obs_td({"motion": goal}, history))
            if action.shape != (count, 29):
                raise ValueError(f"Unexpected actor output shape {tuple(action.shape)}")
            valid_action = torch.isfinite(action).all(dim=1)
            invalid |= stepping & ~valid_action
            action = torch.where((stepping & valid_action)[:, None], action, 0.0)
            obs, reward, done, _ = env.step(action)
            errors["reward"] += torch.where(stepping, reward.view(count), 0.0)
            failed_now = stepping & done.view(count).bool()
            term_flags |= failed_now[:, None] & torch.stack(
                [term_manager.get_term(name) for name in term_names], dim=1)
            alive &= ~failed_now
            history = torch.cat((history[:, 1:], obs["actor"].unsqueeze(1)), dim=1)

        if invalid.any() or not all(torch.isfinite(value).all() for value in errors.values()):
            raise ValueError("A reference timeline drifted or the policy produced nonfinite values.")
        per_step_max = raw.step_dt * sum(term.weight for term in cfg.rewards.values() if term.weight > 0)
        normalized = (errors["reward"] / ((lengths - 1) * per_step_max)).clamp(max=1.0)
        payload = zip(
            labels, lengths.cpu().tolist(), recorded.cpu().tolist(), term_flags.cpu().tolist(),
            (errors["pelvis_xy"] / recorded).cpu().tolist(),
            (errors["joint_squared"] / recorded).sqrt().cpu().tolist(),
            normalized.cpu().tolist(), strict=True,
        )
        return [
            {
                "clip": label,
                "reference_frames": length,
                "recorded_frames": reached,
                "completed": reached == length,
                "termination_terms": [name for name, flag in zip(term_names, flags, strict=True) if flag],
                "mean_pelvis_xy_m": pelvis,
                "joint_rmse_rad": joint,
                "normalized_return": norm,
            }
            for label, length, reached, flags, pelvis, joint, norm in payload
        ]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("baseline", "lafan1", "bones"))
    parser.add_argument("--max-envs", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_envs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Env and clip limits must be positive.")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    config = read_json(ROOT / "training" / "paper_config.json")
    config_device = setup_device("cuda:0")
    torch.manual_seed(config["seed"])
    torch.set_num_threads(6)
    manifest = read_json(LOCAL / "checkpoints" / "manifest.json")
    weights = {}
    digests = {}
    for name in ("actor", "world_model"):
        path = LOCAL / "checkpoints" / f"{name}.pt"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest[path.name]["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        digests[name] = digest
        weights[name] = torch.load(path, map_location=config_device, weights_only=True)
    if args.dataset == "bones":
        packed = PackedReferences(DATASET)
        entries = np.argsort(packed.lengths, kind="stable")[:args.limit]
    elif args.dataset == "baseline":
        directory = LOCAL / "nominal"
        entries = [directory / f"{label}.npz" for label in BASELINE_CLIPS][:args.limit]
    else:
        entries = sorted((ROOT / "data" / "lafan1_npz").glob("*.npz"))
        if len(entries) != 40:
            raise ValueError(f"Expected 40 LAFAN1 clips, found {len(entries)}.")
        entries = entries[:args.limit]

    started = time.monotonic()
    records = []
    elapsed_previous = 0.0
    if args.resume and args.report.is_file():
        previous = read_json(args.report)
        matches = (previous["dataset"] == args.dataset and
                   previous["checkpoint_sha256"] == digests and
                   previous["requested_clips"] == len(entries))
        records = previous["results"]
        if args.dataset == "bones":
            expected = [packed.names[index] for index in entries[:len(records)]]
        else:
            expected = [path.stem for path in entries[:len(records)]]
        if not matches or [row["clip"] for row in records] != expected:
            raise ValueError("Saved results use a different dataset or checkpoint.")
        elapsed_previous = previous["elapsed_s"]
    scratch = ROOT / "runs" / "coverage_cache"
    scratch.mkdir(parents=True, exist_ok=True)
    for low in range(len(records), len(entries), args.max_envs):
        batch = entries[low:low + args.max_envs]
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            if args.dataset == "bones":
                targets = temporary
                labels = packed.write(batch, Path(temporary))
            else:
                targets = [str(path) for path in batch]
                labels = [path.stem for path in batch]
            records.extend(evaluate_batch(targets, labels, config_device, config, weights))
        completed = sum(item["completed"] for item in records)
        frames = sum(item["reference_frames"] for item in records)
        result = {
            "dataset": args.dataset,
            "checkpoint_iteration": config["target_iterations"],
            "checkpoint_sha256": digests,
            "complete": len(records) == len(entries),
            "requested_clips": len(entries),
            "evaluated_clips": len(records),
            "completed_clips": completed,
            "terminated_clips": len(records) - completed,
            "completion_rate": completed / len(records),
            "reference_frames": frames,
            "recorded_frames": sum(item["recorded_frames"] for item in records),
            "normalized_return_mean": sum(item["normalized_return"] for item in records) / len(records),
            "normalized_return_frame_weighted": sum(item["normalized_return"] * item["reference_frames"]
                                                    for item in records) / frames,
            "control_hz": 50,
            "friction": 1.0,
            "observation_noise": False,
            "device": torch.cuda.get_device_name(),
            "elapsed_s": elapsed_previous + time.monotonic() - started,
            "results": records,
        }
        write_json(args.report, result)
        print(f"{args.dataset}: {len(records)}/{len(entries)} evaluated, {completed} completed", flush=True)


if __name__ == "__main__":
    main()

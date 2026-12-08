"""Run the pinned NJU G1 bridge with the trained paper-policy arm-opening clip."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
from pathlib import Path
import sys
import types

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "artifacts" / "g1_320000"
CLIP_NAME = "double_arm_open_20261208"
NJU_REVISION = "f8f60d7bbdba68468c050ef100af02d752ca238e"
NJU_SHA256 = {
    "scripts/deploy/bridge/g1_runner_bridge.py": "b937dd908b83b14590358ba5e8d17516729f679febfd39c11a1f8a747e4c2f79",
    "src/supermimic/deploy/core.py": "62a508bf13aa6c6c64abfafe0010623230cf28a23cee0303844970e124b66435",
}
CANDIDATE_SHA256 = {
    "policy.onnx": "6d0be18b8cf702dbc7bff8db373c9df43c8cb642b26877c2a3e086859ba3f244",
    "arm_opening_reference.npz": "e3d9ef22ca8b20e3651a7889f8f6bdcf0b9d23d1a1b0f6bfa71f1fd5a9bcc3c1",
    "deploy_config.json": "88a059873c770ba0fdc29f460ea5a677812a3308dd8793ee9c3c19e9cf7a8908",
}
FUTURE_OFFSETS = 5 * np.arange(10)


def verify_files(directory, hashes):
    for name, expected in hashes.items():
        path = directory / name
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def clip_arrays(path, cfg):
    with np.load(path, allow_pickle=False) as data:
        if list(data["joint_names"]) != cfg.joint_names or float(data["fps"]) != 50.0:
            raise ValueError("Clip and deployed joint order or frame rate differ")
        fields = dict(data)
    q, dq = fields["joint_pos"], fields["joint_vel"]
    frame_count = 326
    if q.shape != (frame_count, 29) or dq.shape != q.shape:
        raise ValueError("Expected the 326-frame, 29-joint arm-opening reference")
    root_quat = fields["root_quat_w"]
    upright = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]]), frame_count, axis=0)
    if not np.array_equal(root_quat, upright):
        raise ValueError("This adapter expects the arm-opening clip's fixed, upright reference heading")
    gravity = np.repeat(np.array([[0.0, 0.0, -1.0]]), frame_count, axis=0)
    goal = np.column_stack((q - cfg.default_joint_pos, dq, gravity, fields["root_ang_vel_w"],
                            fields["root_lin_vel_w"], fields["root_pos_w"][:, 2])).astype(np.float32)
    if goal.shape != (frame_count, 68) or not np.isfinite(goal).all():
        raise ValueError("Invalid reference samples")
    return {"name": np.asarray(CLIP_NAME), "goal": goal, "joint_pos": q, "proj_grav": gravity}


def check_clip(path, arrays, prepare):
    if prepare and not path.exists():
        np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as data:
        for key, value in arrays.items():
            if not np.array_equal(data[key], value):
                raise ValueError(f"Packed motion differs from the verified input: {key}")


def frame0_idle_arrays(core, arrays):
    clip = core.Clip(str(arrays["name"]), arrays["goal"], arrays["joint_pos"], arrays["proj_grav"])
    stand = core.static_clip(clip, 0)
    return {
        "name": np.asarray(f"{clip.name}_frame0_idle"),
        "goal": np.repeat(stand.goal[:1], clip.num_frames, axis=0),
        "joint_pos": np.repeat(stand.joint_pos[:1], clip.num_frames, axis=0),
        "proj_grav": np.repeat(stand.proj_grav[:1], clip.num_frames, axis=0),
    }


def paper_runtime(core, align_heading=False):
    class PaperPolicy(core.OnnxPolicy):
        def __init__(self, path, threads=1):
            super().__init__(path, threads)
            signature = {item.name: item.shape for item in self.sess.get_inputs()}
            if signature != {"obs": [1, 1570], "time_step": [1, 1]}:
                raise ValueError(f"Unexpected paper-policy inputs: {signature}")
            self.clock = np.zeros((1, 1), dtype=np.float32)

        def __call__(self, obs, goal):
            if obs.shape != (930,) or goal.shape != (640,):
                raise ValueError(f"Unexpected policy observation/goal shapes: {obs.shape}, {goal.shape}")
            packet = np.concatenate((obs, goal)).astype(np.float32)[None]
            output, = self.sess.run(["actions"], {"obs": packet, "time_step": self.clock})
            if output.shape != (1, 29):
                raise ValueError(f"Unexpected policy output: {output.shape}")
            return output[0].astype(np.float64)

    class PaperCore(core.DeployCore):
        def observation(self, q, dq, gyro, quat_wxyz):
            w, x, y, z = quat_wxyz
            world_to_pelvis = np.array([
                [w*w + x*x - y*y - z*z, 2*(x*y + w*z)],
                [2*(x*y - w*z), w*w - x*x + y*y - z*z],
                [2*(x*z + w*y), 2*(y*z - w*x)],
            ])
            # The clip has a constant reference heading. Use the measured heading at policy takeover.
            if align_heading:
                if self.hist is None:
                    yaw = np.arctan2(world_to_pelvis[0, 1], world_to_pelvis[0, 0])
                    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
                    self.reference_heading = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
                world_to_pelvis = world_to_pelvis @ self.reference_heading
            self.relative_rotation = world_to_pelvis
            stock = super().observation(q, dq, gyro, quat_wxyz)
            q_history, dq_history, gyro_history, gravity_history, action_history = np.split(stock, (290, 580, 610, 640))
            return np.concatenate((gravity_history, gyro_history, q_history, dq_history, action_history))

        def goal(self):
            frames = np.minimum(self.frame + FUTURE_OFFSETS, self.clip.num_frames - 1)
            joints = np.concatenate((self.clip.joint_pos[frames], self.clip.goal[frames, 29:58]), axis=1)
            return np.concatenate((joints.ravel(), np.tile(self.relative_rotation.ravel(), 10)))

    return PaperPolicy, PaperCore


def load_core(repo):
    verify_files(repo, NJU_SHA256)
    sys.path.insert(0, str(repo / "src"))
    return importlib.import_module("supermimic.deploy.core")


def load_runner(repo, policy_class, core_class):
    path = repo / "scripts" / "deploy" / "bridge" / "g1_runner_bridge.py"
    source = path.read_text(encoding="utf-8")
    upstream_warmup = "self.policy_fn(np.zeros(930), np.zeros(680))"
    if source.count(upstream_warmup) != 1:
        raise RuntimeError("Pinned NJU warm-up call not found")
    source = source.replace(upstream_warmup, "self.policy_fn(np.zeros(930), np.zeros(640))")
    runner = types.ModuleType("nju_paper_bridge")
    runner.__file__ = str(path)
    sys.modules[runner.__name__] = runner
    exec(compile(source, str(path), "exec"), runner.__dict__)
    runner.OnnxPolicy = policy_class
    runner.DeployCore = core_class
    return runner


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nju-root", type=Path, default=os.environ.get("G1_PAPER_NJU_ROOT"))
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--clip", type=Path, nargs="+")
    parser.add_argument("--frame0-idle", action="store_true", help="Use the motion's stationary first pose for the feet stage")
    parser.add_argument("--align-heading", action="store_true", help="Align the reference yaw at policy takeover")
    parser.add_argument("--prepare-only", action="store_true")
    args, runner_args = parser.parse_known_args()
    if args.nju_root is None:
        parser.error("--nju-root or G1_PAPER_NJU_ROOT must point to the pinned NJU checkout")

    repo, bundle = args.nju_root.resolve(), args.artifacts.resolve()
    clip = bundle / ("arm_opening_idle_packed.npz" if args.frame0_idle else "arm_opening_packed.npz")
    if args.clip is not None and [p.resolve() for p in args.clip] != [clip]:
        parser.error(f"Use the verified packed clip ({clip.name})")
    verify_files(bundle, CANDIDATE_SHA256)
    stock = load_core(repo)
    cfg = stock.DeployConfig.load(bundle / "deploy_config.json")
    arrays = clip_arrays(bundle / "arm_opening_reference.npz", cfg)
    if args.frame0_idle:
        arrays = frame0_idle_arrays(stock, arrays)
    check_clip(clip, arrays, args.prepare_only)

    policy_class, core_class = paper_runtime(stock, align_heading=args.align_heading)
    print(f"Paper checkpoint 320000, {arrays['name']}, NJU {NJU_REVISION[:12]}, align_heading={args.align_heading}", flush=True)
    if args.prepare_only:
        policy = policy_class(bundle / "policy.onnx")
        print("Local dry inference:", policy(np.zeros(930), np.zeros(640)).shape, flush=True)
        return
    runner = load_runner(repo, policy_class, core_class)
    sys.argv = [runner.__file__, "--artifacts", str(bundle), "--clip", str(clip), *runner_args]
    runner.main()


if __name__ == "__main__":
    main()

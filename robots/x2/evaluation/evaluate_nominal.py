"""Deterministic closed-loop evaluation and ONNX parity on three preselected X2 training-library clips."""

import argparse
import copy
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from x2_env import env_cfg as x2_env_cfg, TASK_ID
from train_paper import build_cfg

import supermimic.tasks
from supermimic.representations import extract_actor_goal
from supermimic.runners.exporter import _export_motion
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "local_artifacts" / "runs" / os.environ.get("X2_EVAL_RUN","paper_full_320k")
FINAL = RUN / os.environ.get("X2_EVAL_CHECKPOINT","final")
SOURCE = ROOT / "data/packed/x2_bones_paper_50hz"
SELECTION = (("walk_turn", 150), ("jog_stop_turn", 366), ("dance", 224))
FIELDS = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_sample(out):
    names = json.loads((SOURCE / "motion_names.json").read_text())
    joint_names = json.loads((SOURCE / "joint_names.json").read_text())
    ends = np.load(SOURCE / "motion_ends.npy")
    packed = {field: np.load(SOURCE / f"{field}.npy", mmap_mode="r") for field in FIELDS}
    clips = []
    start = 0
    for label, index in SELECTION:
        low = 0 if index == 0 else int(ends[index - 1])
        high = int(ends[index])
        arrays = {field: packed[field][low:high].copy() for field in FIELDS}
        path = out / f"{label}.npz"
        np.savez_compressed(path, **arrays, fps=50.0, joint_names=np.asarray(joint_names))
        clips.append({"label": label, "source": names[index], "index": index,
                      "start": start, "length": high-low, "reference": path})
        start += high - low
    return clips, joint_names


def array(tensor):
    return tensor[0].detach().cpu().numpy().copy()


def yaw(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def errors(states):
    reference = states["reference_pelvis_pos"]
    position = states["pelvis_pos"]
    xy = np.linalg.norm(position[:, :2] - reference[:, :2], axis=-1)
    angle = yaw(states["pelvis_quat"]) - yaw(states["reference_pelvis_quat"])
    joint_error = states["joint_pos"] - states["reference_joint_pos"]
    actual_distance = np.linalg.norm(np.diff(position[:, :2], axis=0), axis=-1).sum()
    reference_distance = np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=-1).sum()
    return {
        "mean_pelvis_xy_m": float(np.mean(xy)),
        "max_pelvis_xy_m": float(np.max(xy)),
        "joint_rmse_rad": float(np.sqrt(np.mean(joint_error**2))),
        "mean_heading_error_deg": float(np.mean(np.degrees(np.abs(np.arctan2(np.sin(angle), np.cos(angle)))))),
        "path_length_ratio": float(actual_distance / reference_distance) if reference_distance > 1e-6 else None,
        "minimum_pelvis_height_m": float(np.min(position[:, 2])),
    }


def input_tensor(history, goal, widths):
    return torch.cat([block.flatten(1) for block in torch.split(history, widths, dim=-1)] + [goal], dim=-1)


def evaluate():
    out = RUN / os.environ.get("X2_EVAL_OUTPUT","evaluation_nominal")
    out.mkdir(exist_ok=True)
    clips, joint_names = make_sample(out)
    task = TASK_ID
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(6)
    device = setup_device("cuda:0")
    environment = x2_env_cfg(play=True, num_envs=1, seed=0)
    environment.episode_length_s = 10000.
    environment.auto_reset = False
    environment.commands["motion"].motion_file = [str(clip["reference"]) for clip in clips]
    environment.commands["motion"].joint_position_range = (0., 0.)
    environment.events["foot_friction"].params["ranges"] = (1., 1.)
    environment.events["base_com"].params["ranges"] = {axis: (0., 0.) for axis in range(3)}
    environment.events["encoder_bias"].params["bias_range"] = (0., 0.)
    env = create_env(environment, 1, device)
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("motion")
    robot = raw.scene["robot"]
    assert list(robot.joint_names) == joint_names
    assert abs(raw.step_dt - .02) < 1e-8
    cfg = build_cfg(json.loads((ROOT/"training/paper_config.json").read_text()),320000,"paper_full_320k")
    wm = build_world_model(cfg, env, device)
    wm.load_bundle(torch.load(FINAL / "world_model.pt", map_location=device, weights_only=True))
    actor = build_actor(cfg, wm, device)
    actor.load_state_dict(torch.load(FINAL / "actor.pt", map_location=device, weights_only=True))
    actor.eval()
    widths = wm.representation.proprio_term_widths(wm.num_actions)
    _export_motion(actor, raw, str(FINAL), "x2_paper_bones_" + os.environ.get("X2_EVAL_CHECKPOINT","step320000").replace("/","_"), "policy_motion.onnx", widths)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(FINAL / "policy_motion.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    cpu_actor = copy.deepcopy(actor).cpu().eval()

    model = copy.deepcopy(raw.sim.mj_model)
    frictions = raw.sim.model.geom_friction.detach().cpu().numpy()
    model.geom_friction[:] = frictions[0] if frictions.ndim == 3 else frictions
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 640)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 640)
    mujoco.mj_saveModel(model, str(out / "x2_nominal_scene.mjb"))
    from mjlab.rl.exporter_utils import get_base_metadata
    metadata = get_base_metadata(raw, "x2_paper_bones_" + os.environ.get("X2_EVAL_CHECKPOINT","step320000").replace("/","_"))
    def json_ready(value):
        if isinstance(value, dict):
            return {key: json_ready(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_ready(item) for item in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value

    write(out / "robot_contract.json", json_ready(metadata))

    report = {"task": task, "control_hz": 50, "friction": 1.0, "observation_noise": False,
              "sampling_scope": "Three preset complete training-library clips",
              "results": [], "onnx_checks": 0, "onnx_cpu_max_abs_error": 0.0,
              "gpu_cpu_actor_max_abs_error": 0.0}
    try:
        with torch.inference_mode():
            for clip in clips:
                run_clip(env, actor, cpu_actor, session, widths, out, clip, report)
        write(out / "result.json", report)
        print(json.dumps(report), flush=True)
    finally:
        env.close()


def run_clip(env, actor, cpu_actor, session, widths, out, clip, report):
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("motion")
    robot = raw.scene["robot"]
    env.reset()
    ids = torch.tensor([0], device=raw.device)
    cmd.reset_to_frame(ids, clip["start"])
    raw.scene.write_data_to_sim()
    raw.sim.forward()
    raw.sim.sense()
    cmd.update_relative_body_poses()
    raw.obs_buf = raw.observation_manager.compute(update_history=True)
    obs = env.get_observations()
    history = obs["actor"].unsqueeze(1).repeat(1, 10, 1)
    basename = clip["label"]
    np.savez(out / f"{basename}_initial.npz", qpos=array(raw.sim.data.qpos),
             qvel=array(raw.sim.data.qvel), sensor=array(obs["actor"]),
             goal=array(extract_actor_goal(obs["goal"])))
    frames = []
    failure = {}
    stop = "clip_completed"
    for frame in range(clip["length"]):
        index = clip["start"] + frame
        if int(cmd.time_steps[0]) != index:
            stop = "reference_timeline_changed"
            break
        goal = extract_actor_goal(obs["goal"])
        action = actor(build_actor_obs_td({"motion": goal}, history))
        assert action.shape == (1, 29) and torch.isfinite(action).all().item()
        frames.append({
            "frame": frame, "qpos": array(raw.sim.data.qpos),
            "pelvis_pos": array(cmd.robot_anchor_pos_w - raw.scene.env_origins),
            "pelvis_quat": array(cmd.robot_anchor_quat_w),
            "reference_pelvis_pos": array(cmd.anchor_pos_w - raw.scene.env_origins),
            "reference_pelvis_quat": array(cmd.anchor_quat_w),
            "joint_pos": array(robot.data.joint_pos), "reference_joint_pos": array(cmd.joint_pos),
            "action": array(action),
        })
        if frame % 25 == 0 or frame == clip["length"] - 1:
            hist_cpu, goal_cpu = history.cpu(), goal.cpu()
            cpu = cpu_actor(build_actor_obs_td({"motion": goal_cpu}, hist_cpu)).numpy()
            predicted, = session.run(["actions"], {
                "obs": input_tensor(hist_cpu, goal_cpu, widths).numpy(),
                "time_step": np.asarray([[index]], dtype=np.float32),
            })
            np.testing.assert_allclose(predicted, cpu, atol=2e-4, rtol=2e-4)
            report["onnx_checks"] += 1
            report["onnx_cpu_max_abs_error"] = max(report["onnx_cpu_max_abs_error"],
                                                    float(np.max(np.abs(predicted-cpu))))
            report["gpu_cpu_actor_max_abs_error"] = max(report["gpu_cpu_actor_max_abs_error"],
                                                       float(np.max(np.abs(action.cpu().numpy()-cpu))))
        if frame == clip["length"] - 1:
            break
        obs, _, done, _ = env.step(action)
        if bool(done[0]):
            failure = {term: bool(raw.termination_manager.get_term(term)[0])
                       for term in raw.termination_manager.active_terms}
            stop = "terminated"
            break
        history = torch.cat([history[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
    states = {key: np.asarray([frame[key] for frame in frames]) for key in frames[0]}
    np.savez_compressed(out / f"{basename}_rollout.npz", **states)
    result = {"label": basename, "source": clip["source"], "index": clip["index"],
              "recorded_frames": len(frames), "reference_frames": clip["length"], "stop_reason": stop,
              "termination_terms": failure, **errors(states)}
    report["results"].append(result)
    write(out / f"{basename}_result.json", result)
    print("EVALUATED", basename, len(frames), clip["length"], stop, flush=True)


if __name__ == "__main__":
    evaluate()

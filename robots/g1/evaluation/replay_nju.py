"""Run NJU's G1/G2/G3/standby simulations with this project's 1570-D ONNX policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort


WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT = WORKSPACE / "runs" / "nju_sim2sim"
BUNDLE = WORKSPACE / "artifacts" / "g1_320000"
ONNX = BUNDLE / "policy.onnx"
TRAIN_SCENE = WORKSPACE / "local_artifacts" / "nominal" / "g1_nominal_scene.mjb"
CONTRACT = BUNDLE / "robot_contract.json"
REFERENCE = BUNDLE / "arm_opening_reference.npz"
BASELINE = WORKSPACE / "results" / "evaluation" / "arm_opening_trace.npz"
CHECKPOINT = "paper_320000"
CLIP_NAME = "double_arm_open_20261208"
HOLD = (2.60, 4.02)
SOURCES = {
    "nju": ["NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real", "f8f60d7bbdba68468c050ef100af02d752ca238e"],
    "unitree": ["unitreerobotics/unitree_mujoco", "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"],
}


@dataclass
class ReferenceClip:
    name: str
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_rotation: np.ndarray

    @property
    def num_frames(self):
        return len(self.joint_pos)

    @property
    def proj_grav(self):
        return -self.root_rotation[:, 2, :]


def static_clip(clip, frame):
    pose = clip.joint_pos[frame][None].repeat(2, axis=0)
    rotation = clip.root_rotation[frame][None].repeat(2, axis=0)
    return ReferenceClip(f"{clip.name}@{frame}_static", pose, np.zeros_like(pose), rotation)


class Policy:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(ONNX), sess_options=options, providers=["CPUExecutionProvider"])
        assert [(i.name, i.shape) for i in self.session.get_inputs()] == [("obs", [1, 1570]), ("time_step", [1, 1])]
        self.clock = np.zeros((1, 1), dtype=np.float32)

    def __call__(self, obs, goal):
        packet = np.concatenate((obs, goal)).astype(np.float32)[None]
        actions, = self.session.run(["actions"], {"obs": packet, "time_step": self.clock})
        return actions[0]


def as_json(path, data):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(json.dumps(clean(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


class Trace:
    """Sample kinematics and ground contact without writing to the simulation state."""

    def __init__(self, robot):
        self.robot = robot
        model = robot.m
        names = {model.body(i).name.split("/")[-1]: i for i in range(model.nbody)}
        self.torso = names["torso_link"]
        self.ankles = [names[f"{side}_ankle_roll_link"] for side in ("left", "right")]
        self.wrists = [names[f"{side}_wrist_yaw_link"] for side in ("left", "right")]
        self.floor_geoms = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
        self.kinematics = mujoco.MjData(model)
        self.force = np.zeros(6)
        self.samples = []

    def sample(self, t):
        rob = self.robot
        self.kinematics.qpos[:] = rob.d.qpos
        mujoco.mj_kinematics(rob.m, self.kinematics)
        data = self.kinematics
        rotations = data.xmat[[rob.pelvis, self.torso]].reshape(2, 3, 3)
        roll = np.degrees(np.arctan2(rotations[:, 2, 1], rotations[:, 2, 2]))
        contact_force = np.zeros(2)
        for index in range(rob.d.ncon):
            geom1, geom2 = rob.d.contact[index].geom
            if geom1 in self.floor_geoms:
                other = geom2
            elif geom2 in self.floor_geoms:
                other = geom1
            else:
                continue
            foot = rob.m.geom_bodyid[other]
            if foot in self.ankles:
                mujoco.mj_contactForce(rob.m, rob.d, index, self.force)
                contact_force[self.ankles.index(foot)] += self.force[0]
        self.samples.append({
            "time_s": t,
            "qpos": data.qpos.copy(),
            "joint_pos": rob.jq(),
            "roll_deg": roll,
            "height_m": float(data.xpos[rob.pelvis, 2]),
            "feet_xy_m": data.xpos[self.ankles, :2].copy(),
            "foot_contact_force_N": contact_force,
            "wrist_separation_m": np.linalg.norm(data.xpos[self.wrists[0]] - data.xpos[self.wrists[1]]),
        })

    def arrays(self):
        return {k: np.asarray([sample[k] for sample in self.samples]) for k in self.samples[0]}


def trace_summary(trace, start, end):
    elapsed = trace["time_s"] - start
    motion = (elapsed >= -1e-8) & (trace["time_s"] <= end + 1e-8)
    if not np.any(motion):
        return {}
    elapsed = elapsed[motion]
    roll = trace["roll_deg"][motion]
    xy_feet = trace["feet_xy_m"][motion]
    contact = trace["foot_contact_force_N"][motion] > 1e-3
    widths = trace["wrist_separation_m"][motion]
    hold = (elapsed >= HOLD[0] - 1e-8) & (elapsed <= HOLD[1] + 1e-8)
    moving = elapsed > 1e-8
    stance = (elapsed >= 1.3 - 1e-8) & (elapsed <= 5.45 + 1e-8)
    return {
        "samples": len(roll),
        "hold_samples": int(hold.sum()),
        "max_abs_pelvis_roll_deg": np.abs(roll[:, 0]).max(),
        "max_abs_torso_roll_deg": np.abs(roll[:, 1]).max(),
        "mean_hold_pelvis_roll_deg": roll[hold, 0].mean() if hold.any() else None,
        "mean_hold_torso_roll_deg": roll[hold, 1].mean() if hold.any() else None,
        "hold_torso_roll_range_deg": [roll[hold, 1].min(), roll[hold, 1].max()] if hold.any() else None,
        "mean_hold_waist_roll_deg": np.degrees(trace["joint_pos"][motion][hold, 13]).mean() if hold.any() else None,
        "both_feet_contact_ratio": contact[moving].all(axis=1).mean() if moving.any() else None,
        "both_feet_contact_ratio_hold": contact[hold].all(axis=1).mean() if hold.any() else None,
        "peak_ankle_displacement_mm": (1e3 * np.linalg.norm(xy_feet - xy_feet[0], axis=2).max(axis=0)).tolist(),
        "max_leg_excursion_during_gesture_deg": np.degrees(np.ptp(trace["joint_pos"][motion][stance, :12], axis=0)).max() if stance.any() else None,
        "wrist_separation_max_m": widths.max(),
        "wrist_separation_hold_m": widths[hold].mean() if hold.any() else None,
    }


class Bridge:
    """Feed the trained policy's observations and goals into the upstream gate runner."""

    def __init__(self, vendor):
        os.chdir(WORKSPACE)
        self.vendor = Path(vendor)
        os.environ["G1_UNITREE_XML"] = str(self.vendor / "unitree" / "unitree_robots" / "g1" / "scene_29dof.xml")
        sys.path.insert(0, str(self.vendor / "nju" / "scripts" / "deploy"))
        self.nju = nju = importlib.import_module("sim2sim")
        self.core = importlib.import_module("supermimic.deploy.core")
        self.training = mujoco.MjModel.from_binary_path(os.path.relpath(TRAIN_SCENE))
        self.contract = contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        rob = nju.Robot(self.training, contract["joint_names"])
        effort = self.training.actuator_forcerange[rob.act, 1].copy()
        # Motor speed values from the training G1 constants, keyed by the joint's effort group.
        velocity_by_effort = {5: 22, 25: 37, 50: 37, 88: 32, 139: 20}
        self.cfg = self.core.DeployConfig(
            joint_names=contract["joint_names"],
            default_joint_pos=np.array(contract["default_joint_pos"]),
            action_scale=np.array(contract["action_scale"]),
            kp=np.array(contract["joint_stiffness"]),
            kd=np.array(contract["joint_damping"]),
            effort_limit=effort,
            joint_lower=rob.range[:, 0],
            joint_upper=rob.range[:, 1],
            velocity_limit=np.array([velocity_by_effort[limit] for limit in effort]),
        )
        with np.load(REFERENCE, allow_pickle=False) as data:
            self.raw = dict(data)
        assert list(self.raw["joint_names"]) == self.cfg.joint_names and float(self.raw["fps"]) == 50
        self.raw["root_pos"] = self.raw["root_pos_w"]
        self.raw["root_quat_wxyz"] = self.raw["root_quat_w"]
        self.raw.update(
            segment_names=["settle", "open", "hold", "return", "rest"],
            segment_start=[0, 65, 130, 201, 273],
            segment_end=[65, 130, 201, 273, len(self.raw["joint_pos"])],
        )
        self.clip = ReferenceClip(CLIP_NAME, self.raw["joint_pos"], self.raw["joint_vel"],
                                  np.stack([nju.quat_to_mat(q) for q in self.raw["root_quat_wxyz"]]))
        self.policy = Policy()
        self.trace = None
        self.install()

    def install(self):
        nju = self.nju
        original_load_model = nju.load_model
        bridge = self

        class PaperCore(self.core.DeployCore):
            def observation(self, q, dq, gyro, quat_wxyz):
                self.measured_rotation = nju.quat_to_mat(quat_wxyz)
                stock = super().observation(q, dq, gyro, quat_wxyz)
                q_hist, dq_hist, gyro_hist, gravity_hist, action_hist = np.split(stock, (290, 580, 610, 640))
                return np.concatenate((gravity_hist, gyro_hist, q_hist, dq_hist, action_hist))

            def goal(self):
                indices = np.minimum(self.frame + 5 * np.arange(10), self.clip.num_frames - 1)
                joints = np.concatenate((self.clip.joint_pos[indices], self.clip.joint_vel[indices]), axis=1)
                rotation = self.measured_rotation.T @ self.clip.root_rotation[indices]
                return np.concatenate((joints.ravel(), rotation[:, :, :2].ravel()))

        class MeasuredPDSim(nju.PDSim):
            def __init__(self, robot, cfg, effort):
                super().__init__(robot, cfg, effort)
                self.trace = Trace(robot)
                self.trace.sample(0.0)
                bridge.trace = self.trace

            def step_ms(self, record=True):
                super().step_ms(record=record)
                if self.ms % 20 == 0:
                    self.trace.sample(self.ms / 1000)

        def load_model(path, lock=False, actuator_model=False):
            if path == nju.TRAIN_XML:
                assert not lock and not actuator_model
                return bridge.training
            return original_load_model(path, lock, actuator_model)

        nju.load_model = load_model
        nju.load_cfg = {CHECKPOINT: self.cfg}.__getitem__
        nju.load_clip = {CLIP_NAME: self.clip}.__getitem__
        nju.load_clip_raw = {CLIP_NAME: self.raw}.__getitem__
        nju.load_policy = {CHECKPOINT: self.policy}.__getitem__
        nju.DeployCore = PaperCore
        nju.PDSim = MeasuredPDSim
        self.core.static_clip = static_clip

    def parity(self):
        rob = self.nju.Robot(self.training, self.cfg.joint_names)
        d, m = rob.d, rob.m
        gyro_id = next(i for i in range(m.nsensor) if m.sensor(i).name.split("/")[-1] == "imu_ang_vel")
        gyro_slice = slice(m.sensor_adr[gyro_id], m.sensor_adr[gyro_id] + 3)
        checksum = {"max_qpos_abs_diff": 0.0, "max_action_abs_diff": 0.0, "max_target_abs_diff_rad": 0.0}
        core = self.nju.DeployCore(self.cfg, self.policy, self.clip, self.core.SafetyCfg(clamp_torque=False))
        with np.load(BASELINE, allow_pickle=False) as data:
            positions, actions = data["qpos"], data["action"]
        d.qpos[:] = positions[0]
        mujoco.mj_forward(m, d)
        for k, (position, action) in enumerate(zip(positions, actions)):
            q_target = self.cfg.default_joint_pos + self.cfg.action_scale * action
            result = core.step(rob.jq(), rob.jdq(), d.sensordata[gyro_slice], d.xquat[rob.pelvis])
            checksum["max_qpos_abs_diff"] = max(checksum["max_qpos_abs_diff"], np.abs(d.qpos - position).max())
            checksum["max_action_abs_diff"] = max(checksum["max_action_abs_diff"], np.abs(result.action - action).max())
            checksum["max_target_abs_diff_rad"] = max(checksum["max_target_abs_diff_rad"], np.abs(result.q_target - q_target).max())
            rob.set_ctrl(q_target)
            for _ in range(4):
                mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
        assert checksum["max_qpos_abs_diff"] < 1e-8 and checksum["max_action_abs_diff"] < 1e-4, checksum

        reference_trace = Trace(rob)
        for k, position in enumerate(positions):
            d.qpos[:] = position
            mujoco.mj_forward(m, d)
            reference_trace.sample(k / 50)
        trace = reference_trace.arrays()
        return {"samples": len(positions), **checksum, "baseline_roll": trace_summary(trace, 0, (len(positions) - 1) / 50)}

    def run(self, job):
        gate, profile, delay, kp, mass, friction, keep = job
        options = {"ckpt": CHECKPOINT, "clip": CLIP_NAME, "lat": delay,
                   **self.nju.PROFILES[profile]}
        self.trace = None
        t0 = time.perf_counter()
        if gate == "g1":
            result = self.nju.g1_run(CHECKPOINT, CLIP_NAME, options)
            result = {"tag": profile, **{k: v for k, v in result.items() if not k.startswith("_")}}
        elif gate == "g2":
            result = self.nju.g2_run({**options, "key": profile, "kps": kp, "mass": mass, "fric": friction})
        elif gate == "g3":
            result = self.nju.g3_run({**options, "tag": profile, "support": "band", "end": "blend", "blend_lat": 2})
        else:
            result = self.nju.standby_run({**options, "tag": profile, "kps": kp, "mass": mass, "fric": friction,
                                           "pre_s": 60.0, "post_s": 30.0})
        if self.trace is not None:
            arrays = self.trace.arrays()
            start = 0.0 if gate == "g2" else 5.0
            steps = result.get("steps", result.get("policy_steps", 0))
            if gate == "standby":
                start += result["phases"]["standby_pre"]["steps"] / 50
                steps = result["phases"].get("policy", {}).get("steps", 0)
            result["motion_start_s"] = start
            result["motion_end_s"] = start + steps / 50
            result["telemetry"] = trace_summary(arrays, start, result["motion_end_s"]) if steps else {}
            if gate == "standby":
                result["standby_pre_telemetry"] = trace_summary(arrays, 5.0, start)
            if keep:
                name = f"{gate}_{profile}_{delay}ms"
                np.savez_compressed(OUTPUT / f"{name}.npz", **arrays)
                result["trace"] = f"{name}.npz"
        result["wall_s"] = time.perf_counter() - t0
        return gate, result


_worker = None


def setup_worker(vendor):
    global _worker
    _worker = Bridge(vendor)


def run_worker(job):
    return _worker.run(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=WORKSPACE / ".deps", help="directory with pinned nju/ and unitree/ source trees")
    parser.add_argument("--matrix", action="store_true", help="run the complete per-clip G2/G3 grid")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    vendor = args.vendor.resolve()
    for name, expected in SOURCES.items():
        checkout = vendor / name
        revision_file = checkout / "SOURCE_REVISION.txt"
        if revision_file.is_file():
            if revision_file.read_text(encoding="utf-8").splitlines() != expected:
                raise ValueError(f"Unexpected source snapshot in {checkout}")
        elif subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() != expected[1]:
            raise ValueError(f"Unexpected revision in {checkout}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bridge = Bridge(vendor)
    if not args.matrix:
        parity = bridge.parity()
        print("Parity", json.dumps(parity, default=float), flush=True)
        jobs = [(gate, profile, 0, 1.0, 0.0, 1.0, True)
                for gate in ("g1", "g2", "g3") for profile in bridge.nju.PROFILES]
        jobs.append(("standby", "slack", 0, 1.0, 0.0, 1.0, True))
    else:
        parity = None
        jobs = [("g2", profile, delay, kp, mass, friction, False)
                for profile in bridge.nju.PROFILES for delay in bridge.nju.CLIPSET_LAT
                for kp, mass in bridge.nju.CLIPSET_ROBUST for friction in bridge.nju.G2_FRICTION]
        jobs += [("g3", profile, delay, 1.0, 0.0, 1.0, False)
                 for profile in bridge.nju.PROFILES for delay in bridge.nju.CLIPSET_LAT]
    report = {
        "policy_sha256": hashlib.sha256(ONNX.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "sources": SOURCES,
        "profiles": bridge.nju.PROFILES,
        "joint_names": bridge.cfg.joint_names,
        "parity_to_saved_training_scene_on_identical_states": parity,
    }
    destination = OUTPUT / ("matrix_report.json" if args.matrix else "smoke_report.json")
    t0 = time.perf_counter()

    def consume(results):
        for index, (gate, row) in enumerate(results, 1):
            report.setdefault(gate, []).append(row)
            print(f"{index}/{len(jobs)} {gate} {row.get('tag', row.get('key'))} "
                  f"lat={row.get('lat')} kp={row.get('kps')} mass={row.get('mass')} mu={row.get('fric')} "
                  f"fall={row.get('fall', row.get('fall_phase'))} aborts={row.get('n_abort_steps', row.get('aborts'))} "
                  f"completed={row.get('completed')} hold-roll={row.get('telemetry', {}).get('mean_hold_torso_roll_deg')} "
                  f"elapsed={time.perf_counter() - t0:.1f}s", flush=True)
            as_json(destination, report)

    if args.workers == 1:
        consume(map(bridge.run, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker, initargs=(vendor,)) as pool:
            consume(pool.map(run_worker, jobs, chunksize=1))
    report["nju_clip_summary"] = bridge.nju.clip_summary(report, CLIP_NAME)
    report["elapsed_wall_s"] = time.perf_counter() - t0
    as_json(destination, report)


if __name__ == "__main__":
    main()

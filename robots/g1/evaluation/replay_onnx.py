"""Independent CPU MuJoCo and ONNX closed loop on the full walk-turn reference."""

import argparse
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
bundle = root / "artifacts" / "g1_320000"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=root / "local_artifacts" / "nominal")
parser.add_argument("--output", type=Path, default=root / "runs" / "cpu_replay")
args = parser.parse_args()
source, out = args.source, args.output
out.mkdir(parents=True, exist_ok=True)
label = "walk_turn"
reference = dict(np.load(source / f"{label}.npz"))
initial = dict(np.load(source / f"{label}_initial.npz"))
contract = json.loads((bundle / "robot_contract.json").read_text())
model = mujoco.MjModel.from_binary_path(os.path.relpath(source / "g1_nominal_scene.mjb"))
data = mujoco.MjData(model)


def identifier(kind, count, name):
    matches = [index for index in range(count)
               if (mujoco.mj_id2name(model, kind, index) or "").split("/")[-1] == name]
    assert len(matches) == 1, (name, matches)
    return matches[0]


def rotation(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()


joints = [identifier(mujoco.mjtObj.mjOBJ_JOINT, model.njnt, name)
          for name in contract["joint_names"]]
qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
actuators = [int(np.flatnonzero(model.actuator_trnid[:, 0] == joint).item()) for joint in joints]
pelvis = identifier(mujoco.mjtObj.mjOBJ_BODY, model.nbody, "pelvis")
imu = identifier(mujoco.mjtObj.mjOBJ_SENSOR, model.nsensor, "imu_ang_vel")
gyro = model.sensor_adr[imu]
default = np.asarray(contract["default_joint_pos"])
scales = np.asarray(contract["action_scale"])
assert model.nu == 29 and abs(model.opt.timestep - .005) < 1e-9
data.qpos[:] = initial["qpos"]
data.qvel[:] = initial["qvel"]
mujoco.mj_forward(model, data)
previous = np.zeros(29)
total = len(reference["joint_pos"])
target_rotations = Rotation.from_quat(np.roll(reference["root_quat_w"], -1, axis=1)).as_matrix()


def sensor():
    gravity = -rotation(data.xquat[pelvis])[2]
    return np.concatenate((gravity, data.sensordata[gyro:gyro+3], data.qpos[qadr] - default,
                           data.qvel[vadr], previous)).astype(np.float32)


def goal(frame):
    ids = np.minimum(frame + np.arange(10)*5, total-1)
    joints = np.concatenate((reference["joint_pos"][ids], reference["joint_vel"][ids]), axis=-1)
    orientations = rotation(data.xquat[pelvis]).T @ target_rotations[ids]
    return np.concatenate((joints.ravel(), orientations[:, :, :2].ravel())).astype(np.float32)


sensor_error = float(np.max(np.abs(sensor() - initial["sensor"])))
goal_error = float(np.max(np.abs(goal(0) - initial["goal"])))
np.testing.assert_allclose(sensor(), initial["sensor"], atol=2e-5, rtol=2e-5)
np.testing.assert_allclose(goal(0), initial["goal"], atol=2e-5, rtol=2e-5)
history = np.repeat(sensor()[None], 10, axis=0)
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession(str(bundle / "policy.onnx"), sess_options=options,
                               providers=["CPUExecutionProvider"])
assert [(term.name, term.shape) for term in session.get_inputs()] == [
    ("obs", [1, 1570]), ("time_step", [1, 1]),
]
stop = "clip_completed"
states = []
started = time.monotonic()
for frame in range(total):
    term_major = np.concatenate([block.ravel() for block in
                                 np.split(history, [3, 6, 35, 64], axis=-1)])
    packet = np.concatenate((term_major, goal(frame)))[None]
    actions, = session.run(["actions"], {"obs": packet,
                                          "time_step": np.asarray([[frame]], dtype=np.float32)})
    action = actions[0]
    assert np.isfinite(action).all() and np.isfinite(data.qpos).all()
    pose, orientation = data.xpos[pelvis].copy(), data.xquat[pelvis].copy()
    states.append(dict(qpos=data.qpos.copy(), pelvis_pos=pose, pelvis_quat=orientation,
                       joint_pos=data.qpos[qadr].copy(), action=action.copy()))
    height_error = abs(pose[2] - reference["root_pos_w"][frame, 2])
    tilt_error = abs(rotation(orientation)[2, 2] - target_rotations[frame, 2, 2])
    if height_error > .25 or tilt_error > .8:
        stop = "training_equivalent_height_or_tilt_failure"
        break
    if frame + 1 == total:
        break
    data.ctrl[actuators] = default + scales * action
    for _ in range(4):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    previous = action
    history = np.concatenate((history[1:], sensor()[None]), axis=0)
arrays = {key: np.asarray([state[key] for state in states]) for key in states[0]}
np.savez_compressed(out / "rollout.npz", **arrays)
observed = len(states)
xy = np.linalg.norm(arrays["pelvis_pos"][:, :2] - reference["root_pos_w"][:observed, :2], axis=-1)
joints_error = arrays["joint_pos"] - reference["joint_pos"][:observed]
result = {
    "runtime": "Independent CPU MuJoCo + ONNX Runtime", "clip": label,
    "frames": observed, "reference_frames": total, "stop_reason": stop,
    "sensor_input_max_abs_error": sensor_error, "goal_input_max_abs_error": goal_error,
    "mean_pelvis_xy_m": float(xy.mean()), "joint_rmse_rad": float(np.sqrt(np.mean(joints_error**2))),
    "elapsed_s": time.monotonic()-started,
}
(out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)

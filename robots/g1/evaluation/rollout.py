"""Shared CPU MuJoCo rollout for the G1 arm-opening reference."""

import json
import hashlib
import os
from pathlib import Path
import mujoco

if mujoco.__version__ != "4.0.1":
    raise RuntimeError(
        f"Expected the locked MuJoCo version, found {mujoco.__version__} at {mujoco.__file__}"
    )
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
BUNDLE = PROJECT / "artifacts" / "g1_320000"
NOMINAL = PROJECT / "local_artifacts" / "nominal"
MOTION_HZ = 50
DT = 1 / MOTION_HZ
TIME = np.arange(326) * DT
ARM_START, ARM_END = 1.30, 5.45


def ramp(t, start, end):
    x = np.clip((t - start) / (end - start), 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1)).as_matrix()


def id_matching(model, kind, count, name):
    ids = [
        item
        for item in range(count)
        if (mujoco.mj_id2name(model, kind, item) or "").split("/")[-1] == name
    ]
    if len(ids) != 1:
        raise ValueError((kind, name, ids))
    return ids[0]


class G1Rollout:
    def __init__(self):
        self.model = mujoco.MjModel.from_binary_path(
            os.path.relpath(NOMINAL / "g1_nominal_scene.mjb")
        )
        self.contract = json.loads(
            (BUNDLE / "robot_contract.json").read_text(encoding="utf-8")
        )
        m = self.model
        joint_ids = [
            id_matching(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt, j)
            for j in self.contract["joint_names"]
        ]
        self.q_id = m.jnt_qposadr[joint_ids]
        self.dq_id = m.jnt_dofadr[joint_ids]
        self.ctrl_id = [
            int(np.flatnonzero(m.actuator_trnid[:, 0] == j).item()) for j in joint_ids
        ]
        self.q0 = np.asarray(self.contract["default_joint_pos"])
        self.scale = np.asarray(self.contract["action_scale"])
        self.pelvis = id_matching(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody, "pelvis")
        gyro = id_matching(m, mujoco.mjtObj.mjOBJ_SENSOR, m.nsensor, "imu_ang_vel")
        self.gyro_address = int(m.sensor_adr[gyro])
        self.wrist = id_matching(
            m, mujoco.mjtObj.mjOBJ_BODY, m.nbody, "right_wrist_yaw_link"
        )
        self.floors = set(
            i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
        )
        if not self.floors:
            raise ValueError("Expected a ground plane")
        self.feet = [
            [
                id_matching(
                    m, mujoco.mjtObj.mjOBJ_GEOM, m.ngeom, f"{side}_foot{i}_collision"
                )
                for i in range(1, 8)
            ]
            for side in ("left", "right")
        ]
        self.ankles = [
            id_matching(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody, f"{side}_ankle_roll_link")
            for side in ("left", "right")
        ]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(BUNDLE / "policy.onnx"), so, providers=["CPUExecutionProvider"]
        )
        self.clock = np.zeros((1, 1), dtype=np.float32)

    def feet_lowest(self, data):
        return np.array(
            [
                np.min(
                    data.geom_xpos[ids, 2]
                    - self.model.geom_size[ids, 0]
                    - self.model.geom_size[ids, 1] * abs(data.geom_xmat[ids, 8])
                )
                for ids in self.feet
            ]
        )

    def floor_contact(self, data):
        support = [False, False]
        for c in data.contact:
            pair = {int(c.geom[0]), int(c.geom[1])}
            if not pair & self.floors:
                continue
            for i, ids in enumerate(self.feet):
                if pair.intersection(ids):
                    support[i] = True
        return support

    def standing(self, stance):
        stance = np.asarray(stance).copy()
        d = mujoco.MjData(self.model)
        d.qpos[:3] = [0.0, 0.0, 0.82]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.q_id] = stance
        mujoco.mj_forward(self.model, d)
        z_floor = max(d.geom_xpos[i, 2] for i in self.floors)
        d.qpos[2] += z_floor - min(self.feet_lowest(d)) - 0.0015
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.model, d)
        return d, stance

    def reference(self, stance, amplitude):
        raise NotImplementedError

    def rollout(self, stance, amplitude, hold_legs=False):
        data, stance = self.standing(stance)
        qref, dqref = self.reference(stance, amplitude)
        base0 = data.qpos[:3].copy()
        sensors = []
        last_action = np.zeros(29)
        result = []
        for frame, t in enumerate(TIME):
            pelvis_rot = rot(data.xquat[self.pelvis])
            gyro = data.sensordata[self.gyro_address : self.gyro_address + 3]
            q = data.qpos[self.q_id].copy()
            dq = data.qvel[self.dq_id]
            proprio = np.concatenate(
                (-pelvis_rot[2], gyro, q - self.q0, dq, last_action)
            )
            if not sensors:
                sensors = [proprio] * 10
            else:
                sensors = sensors[1:] + [proprio]
            parts = np.split(np.asarray(sensors), [3, 6, 35, 64], axis=1)
            used = np.minimum(frame + 5 * np.arange(10), len(qref) - 1)
            goals = np.concatenate((qref[used], dqref[used]), axis=1).ravel()
            relative = np.tile(pelvis_rot.T[:, :2].ravel(), 10)
            obs = np.concatenate(
                [part.ravel() for part in parts] + [goals, relative]
            ).astype(np.float32)[None]
            (action,) = self.session.run(
                ["actions"], {"obs": obs, "time_step": self.clock}
            )
            action = action[0]
            if not np.isfinite(q).all() or not np.isfinite(action).all():
                break
            foot_xy = data.xpos[self.ankles, :2].copy()
            feet_lowest = self.feet_lowest(data)
            tilt = float(np.rad2deg(np.arccos(np.clip(pelvis_rot[2, 2], -1.0, 1.0))))
            result.append(
                dict(
                    qpos=data.qpos.copy(),
                    joint_pos=q,
                    action=action.copy(),
                    feet_xy=foot_xy,
                    feet_lowest=feet_lowest,
                    support=self.floor_contact(data),
                    tilt=tilt,
                    wrist=data.xpos[self.wrist].copy(),
                    foot_q_target=(
                        stance[:12].copy()
                        if hold_legs
                        else (self.q0 + self.scale * action)[:12]
                    ),
                )
            )
            if abs(data.qpos[2] - base0[2]) > 0.25 or tilt > 40:
                break
            if frame + 1 == len(TIME):
                break
            targets = self.q0 + self.scale * action
            if hold_legs:
                targets[:12] = stance[:12]
            data.ctrl[self.ctrl_id] = targets
            for _ in range(4):
                mujoco.mj_step(self.model, data)
            mujoco.mj_forward(self.model, data)
            last_action = (targets - self.q0) / self.scale
        trace = {k: np.asarray([v[k] for v in result]) for k in result[0]}
        return base0, qref, dqref, trace


def measures(trace, qref):
    q = trace["joint_pos"]
    n = len(q)
    a = min(round(ARM_START / DT), n - 1)
    b = min(round(ARM_END / DT) + 1, n)
    feet = trace["feet_xy"]
    sole = trace["feet_lowest"]
    indices = slice(a, b)
    wrist = trace["wrist"][indices]
    return {
        "frames": n,
        "both_feet_contact_ratio": round(
            float(np.all(trace["support"][indices], axis=1).mean()), 4
        ),
        "feet_max_xy_mm": np.round(
            1000 * np.linalg.norm(feet[indices] - feet[a], axis=-1).max(axis=0), 2
        ).tolist(),
        "feet_max_clearance_mm": np.round(
            1000 * np.maximum(sole[indices], 0).max(axis=0), 2
        ).tolist(),
        "legs_ref_range_deg": float(np.degrees(np.ptp(qref[:, :12], axis=0)).max()),
        "legs_actual_range_deg": round(
            float(np.degrees(np.ptp(q[indices, :12], axis=0)).max()), 2
        ),
        "legs_all_frames_range_deg": round(
            float(np.degrees(np.ptp(q[:, :12], axis=0)).max()), 2
        ),
        "max_tilt_deg": round(float(trace["tilt"].max()), 2),
        "arm_actual_range_deg": np.round(
            np.degrees(np.ptp(q[indices, 22:], axis=0)), 1
        ).tolist(),
        "hand_range_mm": np.round(np.ptp(wrist, axis=0) * 1000, 1).tolist(),
    }


def chosen_stance(sim, posture):
    knee, spread, shift, yaw = posture
    q = sim.q0.copy()
    q[:6] = [-0.5 * knee + shift, spread, yaw, knee, -0.5 * knee - shift, -spread]
    q[6:12] = [-0.5 * knee + shift, -spread, -yaw, knee, -0.5 * knee - shift, spread]
    return q


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

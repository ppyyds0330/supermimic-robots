"""X2 model/task adapter around unmodified official SuperMimic algorithms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from supermimic.tasks.env_cfgs import gencoord_env_cfg

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/x2_ultra"
TASK_ID = "SuperMimic-GenCoord-X2-Paper-NoPos"
FOOT_REGEX = r"^(left|right)_foot_[0-9]+_collision$"
TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
)


def profile():
    meta = json.loads((ASSET / "robot.json").read_text())
    assert meta["robot_name"] == "x2_ultra" and len(meta["joint_names"]) == 29
    xml = (ASSET / "x2_29dof.xml").read_bytes()
    assert hashlib.sha256(xml).hexdigest() == meta["model_sha256"]
    return meta


def get_spec():
    profile()
    tree = ET.fromstring((ASSET / "x2_29dof.xml").read_text())
    # mjlab adds the same X2 position actuators from the asset profile below.
    for node in (tree.find("actuator"), tree.find("sensor")):
        if node is not None:
            tree.remove(node)
    pelvis = tree.find("./worldbody/body[@name='pelvis']")
    assert pelvis is not None
    ET.SubElement(pelvis, "site", name="policy_imu", pos="0 0 0", size="0.001", group="5")
    sensor = ET.SubElement(tree, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="policy_imu")
    ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="policy_imu")
    ET.SubElement(sensor, "framequat", name="imu_quat", objtype="site", objname="policy_imu")
    assets = {p.name: p.read_bytes() for p in (ASSET / "meshes").iterdir() if p.is_file()}
    return mujoco.MjSpec.from_string(ET.tostring(tree, encoding="unicode"), assets=assets)


def get_robot_cfg():
    meta = profile()
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,), stiffness=meta["kp"][i], damping=meta["kd"][i],
            effort_limit=meta["effort"][i], armature=meta["armature"][i],
        ) for i, name in enumerate(meta["joint_names"])
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(meta["initial_root_pos"]),
            joint_pos=dict(zip(meta["joint_names"], meta["q0"], strict=True)),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
            condim={FOOT_REGEX: 3, ".*_collision": 1},
            priority={FOOT_REGEX: 1, ".*": 0}, friction={FOOT_REGEX: (0.6,)},
        ),),
    )


def env_cfg(*, play=False, num_envs=4096, seed=0):
    # Preserve official observation/reward/termination/reset definitions.
    cfg = gencoord_env_cfg(play=play)
    meta = profile()
    cfg.scene.entities = {"robot": get_robot_cfg()}
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.sim.nconmax = 64  # X2 has 24 spherical foot contacts, versus G1's 14.
    cfg.sim.njmax = 512
    cfg.commands["motion"].motion_file = str(ROOT / "data/packed/x2_bones_paper_50hz")
    cfg.commands["motion"].anchor_body_name = "pelvis"
    cfg.commands["motion"].body_names = TRACKED_BODIES
    cfg.commands["motion"].sampling_mode = "start" if play else "external"
    cfg.actions["joint_pos"].scale = dict(zip(meta["joint_names"], meta["scale"], strict=True))
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_REGEX
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
    cfg.viewer.body_name = "pelvis"
    if play:
        # Keep the same three context fields, fixed at nominal values.
        cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
        cfg.events["base_com"].params["ranges"] = {0: (0., 0.), 1: (0., 0.), 2: (0., 0.)}
        cfg.events["encoder_bias"].params["bias_range"] = (0., 0.)
        cfg.commands["motion"].joint_position_range = (0., 0.)
    return cfg


def register_task():
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task
    if TASK_ID not in list_tasks():
        register_mjlab_task(
            task_id=TASK_ID, env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True),
            rl_cfg=load_rl_cfg("Mjlab-Tracking-Flat-Unitree-G1"),
        )

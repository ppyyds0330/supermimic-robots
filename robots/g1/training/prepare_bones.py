"""Stream the official G1 tar, filter at 50 Hz, and write mjlab's packed format."""

import csv
import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from collections import Counter, deque
from pathlib import Path, PurePosixPath

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
REPRODUCED = Path(os.environ.get("G1_REPRODUCED_ROOT", ROOT / ".deps" / "SuperMimic-Reproduced"))
SOURCE_FPS = 120.0
TRAIN_FPS = 50.0
FIELDS = {
    "root_pos_w": 3,
    "root_quat_w": 4,
    "root_lin_vel_w": 3,
    "root_ang_vel_w": 3,
    "joint_pos": 29,
    "joint_vel": 29,
}


def import_file(name, path):
    expected = {
        "bones_motion_convert": "032047915b7dde7b348e72e5dca1529cee15d7259800d5d81144a5c9a82f5bc1",
        "bones_filter_rules": "862636774444ca2331c3b3e054e45398f7c74854172242111fdb4bc128c9d463",
    }[name]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} must match the pinned SuperMimic-Reproduced sources.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


converter = import_file(
    "bones_motion_convert",
    REPRODUCED / "src/supermimic/data/motion_convert.py",
)
rules = import_file("bones_filter_rules", REPRODUCED / "scripts/data/filter_bones_seed.py")
kinematics = {}


def init_worker():
    model = converter.load_g1_model()
    foot_names = tuple(
        f"{side}_foot{index}_collision" for side in ("left", "right") for index in range(1, 8)
    )
    feet = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                     for name in foot_names])
    assert (feet >= 0).all()
    assert (model.geom_type[feet] == mujoco.mjtGeom.mjGEOM_CAPSULE).all()
    kinematics.update(model=model, state=mujoco.MjData(model), feet=feet,
                      radius=model.geom_size[feet, 0], half=model.geom_size[feet, 1])


def parse_clip(name, body):
    f = io.BytesIO(body)
    header = next(csv.reader([f.readline().decode("utf-8-sig").strip()]))
    joint_cols = [f"{joint}_dof" for joint in converter.G1_JOINT_NAMES]
    if [col for col in header if col.endswith("_joint_dof")] != joint_cols:
        raise ValueError(f"{name}: BONES-SEED joint order mismatch")
    fields = ["Frame", "root_translateX", "root_translateY", "root_translateZ",
              "root_rotateX", "root_rotateY", "root_rotateZ", *joint_cols]
    data = np.loadtxt(f, delimiter=",", dtype=np.float64, ndmin=2,
                     usecols=[header.index(col) for col in fields])
    if len(data) < 2 or not np.isfinite(data).all() or not (np.diff(data[:, 0]) == 1).all():
        raise ValueError(f"{name}: invalid or nonconsecutive CSV frames")
    quat = Rotation.from_euler("xyz", data[:, 4:7], degrees=True).as_quat()
    raw = np.column_stack((data[:, 1:4] / 100.0, quat, np.deg2rad(data[:, 7:])))
    return converter.resample_motion(raw, SOURCE_FPS, TRAIN_FPS)


def feasibility(motion):
    model, state, feet = (kinematics[key] for key in ("model", "state", "feet"))
    q = motion.root_quat
    upright = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2) > rules.UPRIGHT_GZ
    z = motion.root_pos[:, 2]
    standing = (z > rules.STAND_Z[0]) & (z < rules.STAND_Z[1])
    slow = ((np.linalg.norm(motion.root_lin_vel_w, axis=1) < rules.STILL_V)
            & (np.sqrt((motion.joint_vel ** 2).mean(axis=1)) < rules.STILL_QD))
    gate = upright & standing & slow
    if rules._longest_run(gate) < rules.FLOAT_S * TRAIN_FPS:
        gate[:] = False
    zmin = np.empty(motion.num_frames)
    floating = np.zeros(motion.num_frames, dtype=bool)
    qpos = np.column_stack((motion.root_pos, motion.root_quat, motion.joint_pos))
    for i, pose in enumerate(qpos):
        state.qpos[:] = pose
        mujoco.mj_kinematics(model, state)
        zmin[i] = state.xpos[1:, 2].min()
        if gate[i]:
            lowest = (state.geom_xpos[feet, 2] - kinematics["radius"]
                      - kinematics["half"] * np.abs(state.geom_xmat[feet, 8]))
            floating[i] = lowest.min() > rules.FLOAT_Z
    if rules._longest_run(zmin > rules.ELEVATED_Z) >= rules.ELEVATED_S * TRAIN_FPS:
        return "elevated_support"
    if (zmin < rules.PENETRATE_Z_HARD).any() or (zmin < rules.PENETRATE_Z_SOFT).mean() > rules.PENETRATE_FRAC:
        return "ground_penetration"
    if rules._longest_run(floating) >= rules.FLOAT_S * TRAIN_FPS:
        return "floating_feet"
    return ""


def members(archive):
    with tarfile.open(archive, mode="r|gz", bufsize=256 * 1024) as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".csv":
                continue
            reason = rules.name_filter(path.stem)
            yield (path.with_suffix("").as_posix(), reason, None if reason else tar.extractfile(member).read())


def prepare_batch(batch):
    result = []
    for name, reason, body in batch:
        if reason:
            result.append((name, 0, reason, None))
            continue
        motion = parse_clip(name, body)
        reason = "too_short" if motion.num_frames < 2 else feasibility(motion)
        arrays = None if reason else (
            motion.root_pos, motion.root_quat, motion.root_lin_vel_w,
            motion.root_ang_vel_w, motion.joint_pos, motion.joint_vel,
        )
        result.append((name, motion.num_frames, reason, arrays))
    return result


def prepare(pool, work, queue_size):
    queue = deque()
    batch = []
    for item in work:
        batch.append(item)
        if len(batch) == 8:
            queue.append(pool.apply_async(prepare_batch, (batch,)))
            batch = []
            if len(queue) == queue_size:
                yield from queue.popleft().get()
    if batch:
        queue.append(pool.apply_async(prepare_batch, (batch,)))
    while queue:
        yield from queue.popleft().get()


def pack():
    started = time.monotonic()
    receipt = json.loads((ROOT / "data" / "bones_download.json").read_text(encoding="utf-8"))
    archive = Path(receipt["archive"])
    if archive.stat().st_size != receipt["bytes"]:
        raise ValueError("BONES-SEED archive size differs from the verified download.")
    out = ROOT / "data/packed/bones-seed-g1-paper"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        report = json.loads((out / "manifest_summary.json").read_text())
        assert report["archive_sha256"] == receipt["sha256"]
        print(json.dumps(report), flush=True)
        return

    staging = out.parent / (out.name + ".staging")
    staging.mkdir(exist_ok=True)
    ends, names, unique = [], [], set()
    counts = Counter()
    frames = 0
    paths = {field: staging / (field + ".bin") for field in FIELDS}
    binaries = [path.open("wb") for path in paths.values()]
    try:
        with (staging / "filter_manifest.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "frames_50hz", "keep", "reason"])
            workers = 18
            with mp.get_context("fork").Pool(workers, initializer=init_worker) as pool:
                for i, (name, length, reason, arrays) in enumerate(
                        prepare(pool, members(archive), workers * 3), 1):
                    if name in unique:
                        raise ValueError(f"Duplicate G1 source path: {name}")
                    unique.add(name)
                    writer.writerow((name, length, int(arrays is not None), reason))
                    counts[reason or "kept"] += 1
                    if arrays is not None:
                        for stream, array in zip(binaries, arrays, strict=True):
                            arr = np.asarray(array, dtype=np.float32, order="C")
                            if not np.isfinite(arr).all():
                                raise ValueError(f"Nonfinite motion {name}")
                            arr.tofile(stream)
                        names.append(name)
                        frames += length
                        ends.append(frames)
                    if i % 2000 == 0:
                        print(f"{i:,} CSVs read; {len(names):,} kept; "
                              f"{time.monotonic() - started:.0f}s", flush=True)
    finally:
        for stream in binaries:
            stream.close()

    raw_count = sum(counts.values())
    if raw_count != 142_220 or not ends:
        raise ValueError(f"Unexpected raw G1 clip count: {raw_count}")
    for field, width in FIELDS.items():
        path = paths[field]
        assert path.stat().st_size == frames * width * 4
        data = np.memmap(path, dtype=np.float32, mode="r", shape=(frames, width))
        np.save(staging / f"{field}.npy", data)
        del data
        path.unlink()
    np.save(staging / "motion_ends.npy", np.asarray(ends, dtype=np.int64))
    np.save(staging / "fps.npy", np.asarray([TRAIN_FPS], dtype=np.float64))
    (staging / "joint_names.json").write_text(json.dumps(converter.G1_JOINT_NAMES))
    (staging / "motion_names.json").write_text(json.dumps(names))
    report = {
        "archive": str(archive), "revision": receipt["revision"],
        "archive_sha256": receipt["sha256"], "raw_clips": raw_count,
        "after_name_filter": raw_count - sum(v for k, v in counts.items() if k.startswith("name:")),
        "clips": len(names), "total_frames": frames, "fps": TRAIN_FPS,
        "hours": frames / TRAIN_FPS / 3600, "filter_counts": dict(counts),
        "output": str(out), "wall_seconds": time.monotonic() - started,
    }
    (staging / "manifest_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    staging.rename(out)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    pack()

"""Generate and evaluate the two-arm opening gesture with the verified G1 ONNX."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import rollout as g1

MIRROR = np.array([1., -1., -1., 1., -1., 1., -1.])


class ArmOpeningSimulation(g1.G1Rollout):
    def __init__(self, pitch, roll, elbow):
        super().__init__()
        self.opening_delta = np.array([pitch, -roll, .06, elbow, .10, .08, -.10])
        self.wrists = [g1.id_matching(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.nbody,
                                     f"{side}_wrist_yaw_link") for side in ("left", "right")]

    def reference(self, stance, amplitude):
        q = np.repeat(stance[None], len(g1.TIME), axis=0)
        opening = g1.ramp(g1.TIME, 1.30, 2.60) * (1.0 - g1.ramp(g1.TIME, 4.02, 5.45))
        right = opening[:, None] * amplitude * self.opening_delta
        q[:, 22:29] += right
        q[:, 15:22] += right * MIRROR
        return q, np.gradient(q, g1.DT, axis=0)

    def arm_widths(self, qpos):
        data = mujoco.MjData(self.model)
        widths = []
        wrists = []
        for pose in qpos:
            data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, data)
            orientation = g1.rot(data.xquat[self.pelvis])
            local_arms = (data.xpos[self.wrists] - data.xpos[self.pelvis]) @ orientation
            widths.append(float(local_arms[0, 1] - local_arms[1, 1]))
            wrists.append(local_arms)
        return np.asarray(widths), np.asarray(wrists)


def starting_pose(sim, parameters, stance_arms):
    q = g1.chosen_stance(sim, parameters)
    q[22:29] = stance_arms
    q[15:22] = q[22:29] * MIRROR
    return q


def evaluate(sim, stance):
    base, qref, dqref, trace = sim.rollout(stance, 1.0)
    metrics = g1.measures(trace, qref)
    width, hands = sim.arm_widths(trace["qpos"])
    # Width at rest and at the held pose, averaged over several control ticks.
    rest = slice(45, 64)
    held = slice(146, 194)
    rest_width = float(np.median(width[rest])) if len(width) >= 64 else float(width[0])
    held_width = float(np.median(width[held])) if len(width) >= 194 else float(width[-1])
    metrics.update({
        "both_feet_contact_all_frames": bool(np.all(trace["support"])),
        "feet_xy_mm_full": np.round(1000 * np.linalg.norm(
            trace["feet_xy"] - trace["feet_xy"][0], axis=-1).max(axis=0), 2).tolist(),
        "rest_width_m": round(rest_width, 4),
        "held_width_m": round(held_width, 4),
        "arm_opening_m": round(held_width - rest_width, 4),
        "held_wrist_heights_relative_pelvis_m": (
            np.round(np.median(hands[held, :, 2], axis=0), 4).tolist()
            if len(hands) >= 194 else []),
    })
    return base, qref, dqref, trace, metrics, width

STANCE = (0.84, 0.09, 0.09, 0.08)
OPENING = (0.02, 0.78, 0.30)
STARTING_ARMS = np.array([.20, -.20, 0., .60, 0., 0., 0.])
PREVIEW_FPS = 25


def render_preview(sim, trace, widths, output):
    import shutil
    import tempfile

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    model = sim.model
    data = mujoco.MjData(model)
    width, height, banner = 960, 544, 48
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)

    camera = mujoco.MjvCamera()
    camera.azimuth = 180
    camera.elevation = -6
    camera.distance = 2.35
    camera.lookat[:] = [0.02, 0., 0.73]
    title_font = ImageFont.load_default(size=23)
    value_font = ImageFont.load_default(size=17)
    stride = g1.MOTION_HZ // PREVIEW_FPS
    assert stride * PREVIEW_FPS == g1.MOTION_HZ
    sizes = range(0, len(trace["qpos"]), stride)

    with tempfile.TemporaryDirectory(prefix="g1_opening_video_") as directory:
        movie = Path(directory) / "preview.mp4"
        with mujoco.Renderer(model, height=height, width=width) as renderer, \
                imageio.get_writer(movie, fps=PREVIEW_FPS, codec="libx264", quality=8,
                                   pixelformat="yuv420p", macro_block_size=2) as writer:
            for index in sizes:
                data.qpos[:] = trace["qpos"][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frame = Image.new("RGB", (width, height + banner), (16, 23, 36))
                frame.paste(Image.fromarray(renderer.render()), (0, banner))
                draw = ImageDraw.Draw(frame)
                draw.text((20, 11), "G1 | Dual-arm opening", font=title_font, fill=(239, 242, 248))
                caption = f"{g1.TIME[index]:.2f} s   |   Wrist gap {widths[index] * 100:.0f} cm"
                draw.text((width - 20, 15), caption, font=value_font,
                          fill=(200, 215, 230), anchor="ra")
                writer.append_data(np.asarray(frame))
        with imageio.get_reader(movie) as reader:
            media_fps = reader.get_meta_data()["fps"]
            decoded = sum(1 for _ in reader)
        if decoded != len(sizes) or abs(media_fps - PREVIEW_FPS) > 1e-4:
            raise ValueError(f"Preview differs from the expected timeline: {decoded} frames at {media_fps} Hz")
        shutil.copyfile(movie, output)
    return {"frames_decoded": decoded, "fps": media_fps, "seconds": decoded / media_fps,
            "width": width, "height": height + banner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=g1.PROJECT / "runs" / "arm_opening")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    sim = ArmOpeningSimulation(*OPENING)
    stance = starting_pose(sim, STANCE, STARTING_ARMS)
    base, qref, dqref, trace, metrics, widths = evaluate(sim, stance)
    assert metrics["frames"] == len(g1.TIME)
    assert metrics["both_feet_contact_all_frames"]
    assert metrics["arm_opening_m"] > .45
    assert np.all(qref[:, :15] == qref[0, :15]) and not np.any(dqref[:, :15])
    assert all(np.isfinite(trace[name]).all() for name in ("qpos", "action", "joint_pos"))
    n = len(g1.TIME)
    names = sim.contract["joint_names"]
    nq = np.asarray(qref, dtype=np.float32)
    np.savez_compressed(
        output / "arm_opening_reference.npz",
        fps=np.float32(g1.MOTION_HZ), joint_names=np.asarray(names),
        root_pos_w=np.tile(base[None], (n, 1)).astype(np.float32),
        root_quat_w=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        root_lin_vel_w=np.zeros((n, 3), dtype=np.float32),
        root_ang_vel_w=np.zeros((n, 3), dtype=np.float32),
        joint_pos=nq, joint_vel=dqref.astype(np.float32),
    )
    np.savez_compressed(output / "arm_opening_trace.npz", time=g1.TIME, wrist_width_m=widths, **trace)
    video = None if args.no_video else render_preview(sim, trace, widths, output / "arm_opening_simulation.mp4")
    leg_ranges = np.rad2deg(np.ptp(trace["joint_pos"][:, :12], axis=0))
    metrics["largest_leg_joint_all_frames"] = names[int(leg_ranges.argmax())]
    payload = {
        "motion": "symmetric outward arm opening, hold, and return",
        "reference_source": "locally generated arm trajectory with fixed leg and waist references",
        "policy_checkpoint_iteration": 320000,
        "policy_sha256": g1.digest(g1.BUNDLE / "policy.onnx"),
        "scene_sha256": g1.digest(g1.NOMINAL / "g1_nominal_scene.mjb"),
        "stage": "training-scene closed-loop simulation",
        "mujoco_version": mujoco.__version__,
        "control_hz": g1.MOTION_HZ,
        "reference_phase_times_s": {"open": [1.3, 2.6], "hold": [2.6, 4.02], "return": [4.02, 5.45]},
        "stance_parameters_rad": STANCE,
        "opening_parameters_rad": OPENING,
        "closed_loop": metrics,
        "video": video,
    }
    files = ["arm_opening_reference.npz", "arm_opening_trace.npz"]
    if video is not None:
        files.append("arm_opening_simulation.mp4")
    payload["file_sha256"] = {item: g1.digest(output / item) for item in files}
    (output / "arm_opening_report.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()

"""Render the saved simulation states and their references at 50 Hz."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=root / "local_artifacts" / "nominal")
parser.add_argument("--output", type=Path, default=root / "runs" / "nominal_videos")
args = parser.parse_args()
source, out = args.source, args.output
out.mkdir(parents=True, exist_ok=True)
evaluation = json.loads((source / "result.json").read_text())
model = mujoco.MjModel.from_binary_path(os.path.relpath(source / "g1_nominal_scene.mjb"))
data = mujoco.MjData(model)
assert model.nq == 36
model.vis.global_.offwidth = max(model.vis.global_.offwidth, 640)
model.vis.global_.offheight = max(model.vis.global_.offheight, 640)
model.vis.quality.shadowsize = 1024
model.vis.quality.offsamples = 2
option = mujoco.MjvOption()
option.geomgroup[:] = 0
option.geomgroup[:3] = 1
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.distance = 2.7
camera.azimuth = 135
camera.elevation = -17
renderer = mujoco.Renderer(model, height=606, width=640)
font_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
title_font = ImageFont.truetype(font_file, 23)
label_font = ImageFont.truetype(font_file, 19)
fps, width, height = 50, 1280, 720
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
temporary = out / "g1_final_rollouts.partial.mp4"
video = out / "g1_final_rollouts.mp4"


def draw_pose(pose, look):
    data.qpos[:] = pose
    data.qvel[:] = 0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    camera.lookat[:] = look
    renderer.update_scene(data, camera=camera, scene_option=option)
    assert renderer.scene.ngeom > 20
    return renderer.render().copy()


def frame_panel(rollout, reference, clip, index):
    actual = rollout["qpos"][index]
    target = np.concatenate([reference["root_pos_w"][index],
                             reference["root_quat_w"][index],
                             reference["joint_pos"][index]])
    look = .5 * (actual[:3] + target[:3])
    look[2] = .62
    comparison = Image.new("RGB", (width, height), "#131C24")
    comparison.paste(Image.fromarray(draw_pose(target, look)), (0, 52))
    comparison.paste(Image.fromarray(draw_pose(actual, look)), (640, 52))
    draw = ImageDraw.Draw(comparison)
    name = clip["label"].replace("_", " ").title()
    draw.text((18, 12), f"Unitree G1  |  {name}  |  MuJoCo", font=title_font, fill="#F2F5F8")
    draw.text((18, 668), "Reference", font=label_font, fill="#DCEBF0")
    draw.text((658, 668), "Final policy in closed loop", font=label_font, fill="#DCEBF0")
    status = "complete" if clip["stop_reason"] == "clip_completed" else clip["stop_reason"]
    draw.text((18, 692), f"{index / fps:05.2f}s  |  1x  |  {status}", font=label_font, fill="#DCEBF0")
    draw.line((640, 52, 640, 657), fill="#131C24", width=2)
    return comparison


command = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
total = 0
segments = []
with (out / "ffmpeg_encode.log").open("w") as log:
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
    try:
        for clip in evaluation["results"]:
            label = clip["label"]
            with np.load(source / f"{label}_rollout.npz") as raw, np.load(source / f"{label}.npz") as reference:
                rollout = dict(raw)
                frames = len(rollout["frame"])
                assert np.array_equal(rollout["frame"], np.arange(frames))
                segments.append({"label": label, "start_frame": total, "frames": frames})
                for index in range(frames):
                    panel = frame_panel(rollout, reference, clip, index)
                    if index == 0:
                        scene = np.asarray(panel)[52:658]
                        assert scene.std() > 5
                        panel.save(out / f"{label}_preview.png")
                    process.stdin.write(panel.tobytes())
                total += frames
                print("RENDERED", label, frames, flush=True)
        process.stdin.close()
        assert process.wait() == 0
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        renderer.close()
temporary.replace(video)
decode = subprocess.run([ffmpeg, "-v", "error", "-i", str(video), "-map", "0:v:0",
                         "-progress", "pipe:1", "-f", "null", "-"],
                        capture_output=True, text=True, check=True)
progress = dict(line.split("=", 1) for line in decode.stdout.splitlines() if "=" in line)
assert int(progress["frame"]) == total
duration = int(progress["out_time_us"]) / 1e6
assert abs(duration - total / fps) < .05
with video.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
manifest = {"file": video.name, "frames": total, "fps": fps, "width": width, "height": height,
            "duration_seconds": duration, "full_stream_decode_passed": True,
            "sha256": digest, "segments": segments, "playback_speed": 1.0}
(out / "video_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("VIDEO_COMPLETE", total, duration, digest, flush=True)

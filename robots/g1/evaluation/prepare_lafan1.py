"""Convert the pinned LAFAN1 G1 CSVs into the training reference format."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPRODUCED = Path(os.environ.get("G1_REPRODUCED_ROOT", ROOT / ".deps" / "SuperMimic-Reproduced"))
sys.path.insert(0, str(REPRODUCED / "src/supermimic/data"))
from motion_convert import G1_JOINT_NAMES, load_csv, resample_motion  # noqa: E402

FIELDS = {
    "root_pos_w": "root_pos",
    "root_quat_w": "root_quat",
    "root_lin_vel_w": "root_lin_vel_w",
    "root_ang_vel_w": "root_ang_vel_w",
    "joint_pos": "joint_pos",
    "joint_vel": "joint_vel",
}
data = ROOT / "data" / "lafan1_g1"
receipt = json.loads((ROOT / "training/data_sources.json").read_text(encoding="utf-8"))["lafan1_g1"]
out = ROOT / "data" / "lafan1_npz"
out.mkdir(parents=True, exist_ok=True)

with (ROOT / "data/packed/bones-seed-g1-paper/filter_manifest.csv").open(newline="", encoding="utf-8") as stream:
    training_names = {Path(row["source"]).stem.casefold() for row in csv.DictReader(stream) if row["keep"] == "1"}
names = sorted(path.relative_to(data / "g1") for path in (data / "g1").rglob("*.csv"))
intersection = sorted(p.stem for p in names if p.stem.casefold() in training_names)
if len(names) != 40 or intersection:
    raise ValueError(f"Unexpected LAFAN1 set or shared clip names: {intersection}")

frames = 0
for name in names:
    motion = resample_motion(load_csv(data / "g1" / name), 30.0, 50.0)
    arrays = {key: np.asarray(getattr(motion, attribute), dtype=np.float32)
              for key, attribute in FIELDS.items()}
    if motion.num_frames < 2 or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError(f"Invalid reference motion in {name}")
    target = out / f"{name.stem}.npz"
    temporary = target.with_suffix(f".{os.getpid()}.npz")
    np.savez(temporary, **arrays, fps=50.0, joint_names=np.asarray(G1_JOINT_NAMES))
    temporary.replace(target)
    frames += motion.num_frames

metadata = {"dataset": receipt["repo"], "revision": receipt["revision"], "clips": len(names),
            "reference_frames": frames, "fps": 50, "training_filename_intersection": intersection}
(out / "conversion.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata))

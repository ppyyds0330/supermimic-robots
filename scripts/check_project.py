"""Verify the local SuperMimic X2 and G1 projects without running a controller."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
X2 = ROOT / "robots" / "x2"
G1 = ROOT / "robots" / "g1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_file(base, name, expected, required=True):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside the artifact directory: {name}")
    if not path.is_file() and not required:
        return False
    if path.stat().st_size != expected.get("bytes", path.stat().st_size):
        raise ValueError(f"File size differs from manifest: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"SHA-256 differs from manifest: {path}")
    return True


def check_g1(full):
    bundle = G1 / "artifacts" / "g1_320000"
    manifest = read_json(bundle / "manifest.json")
    checked = sum(verify_file(bundle, name, row) for name, row in manifest["files"].items())
    checkpoints = G1 / "local_artifacts" / "checkpoints"
    local_checked = 0
    if full and (checkpoints / "manifest.json").is_file():
        local_checked = sum(
            verify_file(checkpoints, name, row)
            for name, row in read_json(checkpoints / "manifest.json").items()
        )
    return {"bundle_files_verified": checked, "local_checkpoints_verified": local_checked}


def check_x2(full, require_data):
    bundle = X2 / "artifacts" / "x2_320000"
    manifest = read_json(bundle / "manifest.json")
    verified = sum(
        verify_file(X2, row["path"], row, required=False) for row in manifest["files"]
    )
    if (X2 / "local_artifacts" / "runs").is_dir() and verified != len(manifest["files"]):
        raise ValueError("The local X2 release has missing artifacts.")
    model = X2 / "assets" / "x2_ultra"
    verify_file(model, "x2_29dof.xml", {"sha256": read_json(model / "robot.json")["model_sha256"]})
    data = X2 / "data" / "packed" / "x2_bones_paper_50hz"
    arrays = read_json(data / "DATA_ARRAY_SHA256.json")
    missing_arrays = sorted(name for name in arrays if not (data / name).is_file())
    for name, item in arrays.items():
        path = data / name
        if name in missing_arrays:
            continue
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"Incorrect X2 dataset array size: {name}")
        if full:
            verify_file(data, name, item)
    names_file = data / "motion_names.json"
    if names_file.is_file() and len(read_json(names_file)) != read_json(data / "manifest_summary.json")["clips"]:
        raise ValueError("X2 motion-name count differs from the data contract.")
    if require_data and (missing_arrays or not names_file.is_file()):
        raise ValueError(f"X2 training dataset is incomplete: {missing_arrays}")
    archives_checked = 0
    source_counts = {}
    if full:
        sys.path.insert(0, str(X2 / "training"))
        from source_contract import SOURCE_ROOT, verify_source_tree

        if SOURCE_ROOT.is_dir():
            source_records = read_json(X2 / "training/configs/source_provenance.json")
            for name, record in source_records.items():
                source_counts[name] = verify_source_tree(name, record["commit"])
        archive_receipt = X2 / "local_artifacts" / "archives" / "manifest.json"
        if archive_receipt.is_file():
            archives_checked = sum(
                verify_file(archive_receipt.parent, name, row)
                for name, row in read_json(archive_receipt).items()
            )
    return {
        "artifacts_verified": verified,
        "source_snapshot_files": source_counts,
        "archives_verified": archives_checked,
        "missing_training_arrays": missing_arrays,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Verify local checkpoints, archives, source and array hashes.")
    parser.add_argument("--require-data", action="store_true", help="Require the complete X2 training dataset.")
    parser.add_argument("--output", type=Path, help="Write the verification receipt to a local path.")
    args = parser.parse_args()
    entrypoints = sorted(p for directory in (X2, G1) for component in ("training", "evaluation", "deployment")
                         if (directory / component).is_dir() for p in (directory / component).rglob("*.py"))
    for path in entrypoints:
        compile(path.read_bytes(), str(path), "exec")
    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_entrypoints_checked": len(entrypoints),
        "g1": check_g1(args.full),
        "x2": check_x2(args.full, args.require_data),
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
